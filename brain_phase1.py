"""
brain_phase1.py — Phase 1 对照组大脑（LIF + e-prop + k-WTA，无 Memory / 无 Dist-RPE）

性能优化 v4：
  - torch.jit.script 融合 SNN 子步体（~15 kernel → ~5 fused kernel）
  - torch.jit.script 融合权重更新（9 kernel → ~3 fused kernel）
  - 批量生成输入脉冲（1 次 bernoulli 替代 4 次）
  - 预分配所有 GPU 缓冲区
"""

import torch
import numpy as np
from config import (
    DEVICE, NUM_INPUT_NEURONS, NUM_HIDDEN_NEURONS, NUM_OUTPUT_NEURONS,
    LIF_BETA, LIF_THRESHOLD, SURROGATE_BETA,
    EPROP_LEARNING_RATE, ELIGIBILITY_DECAY, NEUROMODULATOR_SCALE,
    REWARD_DECAY,
    TARGET_SPIKE_RATE, HOMEOSTASIS_RATE,
    HOMEOSTASIS_SCALE_MIN, HOMEOSTASIS_SCALE_MAX,
    KWTA_K, KWTA_TEMPERATURE,
    INPUT_HIDDEN_DENSITY, HIDDEN_HIDDEN_DENSITY, HIDDEN_OUTPUT_DENSITY,
    INITIAL_WEIGHT_MEAN, INITIAL_WEIGHT_STD, EXCITATORY_RATIO,
    SNN_STEPS_PER_ACTION, SPIKE_HISTORY_WINDOW,
)

# Phase 1 标量 RPE 参数
SCALAR_RPE_BASELINE_DECAY = 0.99

# Gumbel 噪声池大小
_GUMBEL_POOL_SIZE = 256


# ══════════════════════════════════════════════════════════════
# JIT 编译核心：将 SNN 子步的 ~15 个独立 kernel 融合为更少的 kernel
# torch.jit.script 在首次调用时编译为 TorchScript，后续调用复用
# ══════════════════════════════════════════════════════════════

@torch.jit.script
def _snn_substep_p1(
    input_spikes: torch.Tensor,
    gumbel_noise: torch.Tensor,
    W_ih: torch.Tensor,
    W_hh_eff: torch.Tensor,
    W_ho: torch.Tensor,
    v_hidden: torch.Tensor,
    spike_hidden: torch.Tensor,
    v_output: torch.Tensor,
    elig_ih: torch.Tensor,
    elig_hh: torch.Tensor,
    elig_ho: torch.Tensor,
    trace_input: torch.Tensor,
    trace_hidden: torch.Tensor,
    spike_count_epoch: torch.Tensor,
    lif_beta: float,
    lif_threshold: float,
    kwta_k: int,
    kwta_temp: float,
    elig_decay: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor,
           torch.Tensor,
           torch.Tensor, torch.Tensor, torch.Tensor]:
    """Phase 1 SNN 单子步——JIT 编译融合版"""
    # 1. 隐藏层电流
    I_hidden = torch.mv(W_ih, input_spikes) + torch.mv(W_hh_eff, spike_hidden)

    # 2. LIF 隐藏层
    v_hidden = lif_beta * v_hidden + (1.0 - lif_beta) * I_hidden
    raw_spikes = (v_hidden >= lif_threshold).float()
    v_hidden = v_hidden - raw_spikes * lif_threshold

    # 3. k-WTA 稀疏化（使用 Gumbel 噪声池）
    noisy_scores = v_hidden + kwta_temp * gumbel_noise
    _, top_idx = torch.topk(noisy_scores, k=kwta_k)
    mask = torch.zeros_like(raw_spikes)
    mask.scatter_(0, top_idx, 1.0)
    spike_hidden = raw_spikes * mask

    # 4. 输出层电流
    I_output = torch.mv(W_ho, spike_hidden)

    # 5. LIF 输出层
    v_output = lif_beta * v_output + (1.0 - lif_beta) * I_output
    spike_output = (v_output >= lif_threshold).float()
    v_output = v_output - spike_output * lif_threshold

    # 6. e-prop 资格迹更新
    new_trace_input = elig_decay * trace_input + input_spikes
    elig_ih = elig_decay * elig_ih + torch.outer(spike_hidden, new_trace_input)

    trace_hid_for_hh = elig_decay * trace_hidden + spike_hidden
    elig_hh = elig_decay * elig_hh + torch.outer(spike_hidden, trace_hid_for_hh)

    new_trace_hidden = elig_decay * trace_hidden + spike_hidden
    elig_ho = elig_decay * elig_ho + torch.outer(spike_output, new_trace_hidden)

    # 7. 放电计数累积
    spike_count_epoch = spike_count_epoch + spike_hidden

    return (
        v_hidden, spike_hidden, v_output, spike_output,
        elig_ih, elig_hh, elig_ho,
        new_trace_input, new_trace_hidden,
        spike_count_epoch,
        input_spikes.sum(), spike_hidden.sum(), spike_output.sum(),
    )


@torch.jit.script
def _weight_update_p1(
    modulator: float,
    lr: float,
    elig_ih: torch.Tensor,
    elig_hh: torch.Tensor,
    elig_ho: torch.Tensor,
    W_ih: torch.Tensor,
    W_hh: torch.Tensor,
    W_ho: torch.Tensor,
    ei_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Phase 1 权重更新——JIT 编译融合版"""
    scale = lr * modulator
    delta_W_ih = scale * elig_ih
    delta_W_hh = scale * elig_hh
    delta_W_ho = scale * elig_ho

    W_ih = (W_ih + delta_W_ih).clamp(min=0.0)
    W_hh = (W_hh + delta_W_hh).clamp(min=0.0)
    W_ho = (W_ho + delta_W_ho).clamp(min=0.0)

    # 自连接清零
    W_hh.fill_diagonal_(0.0)

    # 重算 Dale's Law effective weight
    effective_W_hh = W_hh * ei_mask.unsqueeze(1)

    total_change = delta_W_ih.norm() + delta_W_hh.norm() + delta_W_ho.norm()

    return W_ih, W_hh, W_ho, effective_W_hh, total_change


class SNNBrainPhase1:
    """Phase 1 对照组大脑：LIF + e-prop + k-WTA（无 Memory / 无 Dist-RPE）"""

    def __init__(self, device=DEVICE):
        self.device = device
        self.n_input = NUM_INPUT_NEURONS
        self.n_hidden = NUM_HIDDEN_NEURONS
        self.n_output = NUM_OUTPUT_NEURONS

        # ── 突触权重矩阵 ──
        self.W_ih = self._init_weights(self.n_hidden, self.n_input, INPUT_HIDDEN_DENSITY)
        self.W_hh = self._init_weights(self.n_hidden, self.n_hidden, HIDDEN_HIDDEN_DENSITY)
        self.W_ho = self._init_weights(self.n_output, self.n_hidden, HIDDEN_OUTPUT_DENSITY)
        self.W_hh.fill_diagonal_(0.0)

        # ── Dale's Law: E/I 符号掩码 ──
        n_exc = int(self.n_hidden * EXCITATORY_RATIO)
        self.ei_mask = torch.ones(self.n_hidden, device=device)
        self.ei_mask[n_exc:] = -1.0
        self._effective_W_hh = self.W_hh * self.ei_mask.unsqueeze(1)

        # ── 神经元状态 ──
        self.v_hidden = torch.zeros(self.n_hidden, device=device)
        self.v_output = torch.zeros(self.n_output, device=device)
        self.spike_hidden = torch.zeros(self.n_hidden, device=device)
        self.spike_output = torch.zeros(self.n_output, device=device)

        # ── e-prop 资格迹 ──
        self.elig_ih = torch.zeros_like(self.W_ih)
        self.elig_hh = torch.zeros_like(self.W_hh)
        self.elig_ho = torch.zeros_like(self.W_ho)
        self.trace_input = torch.zeros(self.n_input, device=device)
        self.trace_hidden = torch.zeros(self.n_hidden, device=device)

        # ── 奖励信号 ──
        self.reward_signal = 0.0
        self.reward_baseline = 0.0

        # ── 输出层脉冲历史 ──
        self.output_spike_history = torch.zeros(
            SPIKE_HISTORY_WINDOW, self.n_output, device=device
        )
        self.history_ptr = 0

        # ── 突触稳态可塑性追踪 ──
        self.spike_count_epoch = torch.zeros(self.n_hidden, device=device)
        self.step_count_epoch = 0
        self.t = 0

        # ── Gumbel 噪声池 ──
        self._gumbel_pool = self._generate_gumbel_pool()
        self._gumbel_ptr = 0

    def _init_weights(self, n_post: int, n_pre: int, density: float) -> torch.Tensor:
        weights = torch.randn(n_post, n_pre, device=self.device) * INITIAL_WEIGHT_STD
        weights += INITIAL_WEIGHT_MEAN
        mask = torch.rand(n_post, n_pre, device=self.device) < density
        weights = weights * mask.float()
        return weights.abs()

    def _generate_gumbel_pool(self) -> torch.Tensor:
        uniform = torch.rand(
            _GUMBEL_POOL_SIZE, self.n_hidden, device=self.device
        ).clamp_(min=1e-8)
        return -torch.log(-torch.log(uniform))

    def encode_input(self, sensor_readings: torch.Tensor) -> torch.Tensor:
        """速率编码（保留向后兼容）"""
        spike_prob = 1.0 - sensor_readings
        return torch.bernoulli(spike_prob)

    def step(self, sensor_readings) -> tuple:
        """执行一个感知→决策周期

        优化 v4：JIT 编译融合 + 批量输入脉冲
        """
        if isinstance(sensor_readings, np.ndarray):
            sensor_readings = torch.from_numpy(
                sensor_readings.astype(np.float32)
            ).to(self.device)

        # 批量生成输入脉冲（1 次 bernoulli，4 组）
        spike_prob = 1.0 - sensor_readings
        input_spikes_batch = torch.bernoulli(
            spike_prob.unsqueeze(0).expand(SNN_STEPS_PER_ACTION, -1)
        )

        # 统计累加
        total_input = torch.zeros(1, device=self.device)
        total_hidden = torch.zeros(1, device=self.device)
        total_output = torch.zeros(1, device=self.device)

        for i in range(SNN_STEPS_PER_ACTION):
            gumbel_noise = self._gumbel_pool[self._gumbel_ptr]
            self._gumbel_ptr = (self._gumbel_ptr + 1) % _GUMBEL_POOL_SIZE

            (
                self.v_hidden, self.spike_hidden,
                self.v_output, spike_out,
                self.elig_ih, self.elig_hh, self.elig_ho,
                self.trace_input, self.trace_hidden,
                self.spike_count_epoch,
                in_sum, hid_sum, out_sum,
            ) = _snn_substep_p1(
                input_spikes_batch[i], gumbel_noise,
                self.W_ih, self._effective_W_hh, self.W_ho,
                self.v_hidden, self.spike_hidden, self.v_output,
                self.elig_ih, self.elig_hh, self.elig_ho,
                self.trace_input, self.trace_hidden,
                self.spike_count_epoch,
                LIF_BETA, LIF_THRESHOLD, KWTA_K, KWTA_TEMPERATURE,
                ELIGIBILITY_DECAY,
            )

            # 将本步 spike_output 写回实例变量（供 worm_cloze 读取累积预测）
            self.spike_output = spike_out
            self.output_spike_history[self.history_ptr % SPIKE_HISTORY_WINDOW] = spike_out
            self.history_ptr += 1

            total_input += in_sum
            total_hidden += hid_sum
            total_output += out_sum

        self.step_count_epoch += SNN_STEPS_PER_ACTION
        self.t += SNN_STEPS_PER_ACTION

        # 动作选择
        spike_counts = self.output_spike_history.sum(dim=0)
        if spike_counts.sum().item() == 0:
            action = torch.randint(0, self.n_output, (1,), device=self.device).item()
        else:
            action = spike_counts.argmax().item()

        # v20 性能优化：批量 GPU→CPU 同步（1 次替代 5 次 .item()）
        stat_scalars = torch.stack([
            (total_input / (self.n_input * SNN_STEPS_PER_ACTION)).squeeze(),
            (total_hidden / (self.n_hidden * SNN_STEPS_PER_ACTION)).squeeze(),
            (total_output / (self.n_output * SNN_STEPS_PER_ACTION)).squeeze(),
            self.v_hidden.mean(),
            self.v_hidden.max(),
        ])
        vec_bundle = torch.stack([spike_counts.detach(), self.v_output.detach()])
        all_gpu = torch.cat([stat_scalars, vec_bundle.reshape(-1)])
        sc = all_gpu.cpu().numpy()

        stats = {
            "input_spike_rate": float(sc[0]),
            "hidden_spike_rate": float(sc[1]),
            "output_spike_rate": float(sc[2]),
            "v_hidden_mean": float(sc[3]),
            "v_hidden_max": float(sc[4]),
            "output_spike_counts": sc[5:5 + self.n_output],
            "v_output": sc[5 + self.n_output:5 + 2 * self.n_output],
            "memory_surprise": 0.0,
        }
        return action, stats

    def apply_reward(self, reward: float) -> float:
        """Phase 1 标量 RPE + JIT 融合权重更新"""
        rpe = reward - self.reward_baseline
        self.reward_baseline = (
            SCALAR_RPE_BASELINE_DECAY * self.reward_baseline +
            (1.0 - SCALAR_RPE_BASELINE_DECAY) * reward
        )
        self.reward_signal = REWARD_DECAY * self.reward_signal + (
            1.0 - REWARD_DECAY
        ) * rpe

        modulator = self.reward_signal * NEUROMODULATOR_SCALE

        (
            self.W_ih, self.W_hh, self.W_ho,
            self._effective_W_hh, total_change,
        ) = _weight_update_p1(
            modulator,
            EPROP_LEARNING_RATE,
            self.elig_ih, self.elig_hh, self.elig_ho,
            self.W_ih, self.W_hh, self.W_ho,
            self.ei_mask,
        )
        return total_change.item()

    def apply_homeostasis(self) -> dict:
        """突触稳态可塑性"""
        if self.step_count_epoch == 0:
            return {"homeostasis_applied": False}
        actual_rate = self.spike_count_epoch / self.step_count_epoch
        ratio = TARGET_SPIKE_RATE / actual_rate.clamp(min=1e-6)
        ratio = ratio.clamp(min=HOMEOSTASIS_SCALE_MIN, max=HOMEOSTASIS_SCALE_MAX)
        scale = 1.0 + HOMEOSTASIS_RATE * (ratio - 1.0)
        self.W_ih *= scale.unsqueeze(1)
        self.W_ih.clamp_(min=0.0)
        return {
            "homeostasis_applied": True,
            "mean_actual_rate": actual_rate.mean().item(),
            "mean_scale": scale.mean().item(),
            "n_boosted": int((scale > 1.001).sum().item()),
            "n_suppressed": int((scale < 0.999).sum().item()),
        }

    def reset_state(self, food_efficiency: float = 0.0) -> None:
        """重置神经元状态（保留权重和学习基线）

        v18 修复：保留 reward_baseline 跨回合（仿生设计：多巴胺基线
        是长期适应值，不在回合间重置）。与 Phase 2 的 quantile_baselines
        跨回合持久保持一致。
        """
        self.v_hidden.zero_()
        self.v_output.zero_()
        self.spike_hidden.zero_()
        self.spike_output.zero_()
        self.trace_input.zero_()
        self.trace_hidden.zero_()
        self.output_spike_history.zero_()
        self.history_ptr = 0
        self.reward_signal = 0.0
        # v18: reward_baseline 不重置（仿生：跨回合持久基线）
        self.spike_count_epoch.zero_()
        self.step_count_epoch = 0

    def get_weights_snapshot(self) -> dict:
        return {
            "W_ih": self.W_ih.detach().cpu().clone(),
            "W_hh": self.W_hh.detach().cpu().clone(),
            "W_ho": self.W_ho.detach().cpu().clone(),
        }

    def get_weight_stats(self) -> dict:
        def _stats(w, name):
            w_np = w.detach().cpu().numpy()
            return {
                f"{name}_mean": float(np.mean(w_np)),
                f"{name}_std": float(np.std(w_np)),
                f"{name}_max": float(np.max(w_np)),
                f"{name}_nnz_ratio": float(np.count_nonzero(w_np) / w_np.size),
            }
        stats = {}
        stats.update(_stats(self.W_ih, "W_ih"))
        stats.update(_stats(self.W_hh, "W_hh"))
        stats.update(_stats(self.W_ho, "W_ho"))
        return stats
