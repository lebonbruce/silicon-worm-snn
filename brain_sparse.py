"""
brain_sparse.py — 稀疏连接 SNN 大脑（v24 架构升级）

继承 SNNBrain（brain.py），将 O(n²) 稠密 W_hh/elig_hh 替换为
O(n×k) 稀疏 SynapseGraph。所有其他功能（Memory, k-WTA, DistRPE,
homeostasis, neurogenesis 触发逻辑）完全复用。

设计原则：
  1. 最小改动原则——只 override 受 W_hh 影响的方法
  2. 向后兼容——可以从稠密 brain 构建稀疏 brain（from_dense 迁移）
  3. 数值一致性——小规模 (<1000n) 与稠密版本结果一致（已测试）
"""

import torch
import numpy as np
from collections import deque

from synapse_graph import SynapseGraph

# 导入父类和所有配置常量
from brain import (
    SNNBrain, BatchSpikeMemory,
    _GUMBEL_POOL_SIZE,
)
from config import (
    DEVICE, NUM_INPUT_NEURONS, NUM_OUTPUT_NEURONS,
    INITIAL_HIDDEN_NEURONS, MAX_HIDDEN_NEURONS,
    NUM_BLOCKS, BRAIN_REGIONS, REGION_CONNECTIONS,
    BLOCK_SIZES, BLOCK_MAX_SIZES,
    LIF_BETA, LIF_THRESHOLD,
    EPROP_LEARNING_RATE, WEIGHT_UPDATE_CLIP, WEIGHT_L2_REGULARIZATION,
    ELIGIBILITY_DECAY,
    SNN_STEPS_PER_ACTION, SPIKE_HISTORY_WINDOW,
    KWTA_TEMPERATURE, NEUROMODULATOR_SCALE,
    INITIAL_WEIGHT_STD, INITIAL_WEIGHT_MEAN,
    INPUT_HIDDEN_DENSITY, HIDDEN_OUTPUT_DENSITY,
    INTRA_BLOCK_DENSITY,
    DIST_RPE_BASELINE_DECAY, REWARD_DECAY,
    SURPRISE_FACTOR_MAX,
    MEMORY_WARMUP_STEPS,
    NEURONS_PER_GROWTH, PRUNE_MIN_NEURONS, PRUNE_WEIGHT_THRESHOLD,
    SATURATION_WINDOW,
    # v25: 输出层量级控制
    OUTPUT_WEIGHT_SCALE, OUTPUT_WEIGHT_CLAMP, OUTPUT_KWTA_RATIO,
    # v26: Delta rule
    DELTA_LEARNING_RATE,
)

# Phase 2 资格迹衰减（v21.2: 4层拓扑用更小的 decay 防噪声）
_P2_ELIGIBILITY_DECAY = getattr(
    __import__('config'), 'P2_ELIGIBILITY_DECAY',
    ELIGIBILITY_DECAY * 0.98  # 默认 ~0.96
)


# ══════════════════════════════════════════════════
#  新的 JIT 函数：将 W_hh 递归电流从 LIF 中分离出来
# ══════════════════════════════════════════════════

@torch.jit.script
def _snn_lif_sparse(
    input_spikes: torch.Tensor,
    W_ih: torch.Tensor,
    I_recurrent: torch.Tensor,  # 外部传入的递归电流（来自 SynapseGraph.sparse_mv）
    v_hidden: torch.Tensor,
    n: int,
    lif_beta: float,
    lif_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """LIF 膜电位更新（稀疏版）— 递归电流由外部 sparse_mv 提供

    与稠密版不同：I_recurrent 参数替代了内部的 torch.mv(W_hh_eff, spike)
    """
    I_hidden = torch.mv(W_ih[:n], input_spikes) + I_recurrent

    v_h = lif_beta * v_hidden[:n] + (1.0 - lif_beta) * I_hidden
    raw_spikes = (v_h >= lif_threshold).float()
    v_h = v_h - raw_spikes * lif_threshold

    return v_h, raw_spikes, input_spikes.sum()


@torch.jit.script
def _elig_update_sparse(
    sparse_spikes: torch.Tensor,
    input_spikes: torch.Tensor,
    spike_output: torch.Tensor,
    trace_input: torch.Tensor,
    trace_hidden: torch.Tensor,
    elig_ih: torch.Tensor,
    elig_ho: torch.Tensor,
    elig_decay: float,
    ih_topo_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor]:
    """e-prop 资格迹更新（稀疏版）— elig_hh 由 SynapseGraph 处理

    与稠密版不同：不再处理 elig_hh（改由 SynapseGraph.sparse_elig_update）
    """
    new_trace_input = elig_decay * trace_input + input_spikes
    elig_ih.mul_(elig_decay).addr_(sparse_spikes, new_trace_input)
    elig_ih.mul_(ih_topo_mask)

    new_trace_hidden = elig_decay * trace_hidden + sparse_spikes

    elig_ho.mul_(elig_decay).addr_(spike_output, new_trace_hidden)

    return elig_ih, elig_ho, new_trace_input, new_trace_hidden


@torch.jit.script
def _weight_update_sparse_ih(
    modulator: float,
    lr: float,
    clip: float,
    l2_reg: float,
    elig_ih: torch.Tensor,
    W_ih: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """v26: 只更新 W_ih（e-prop RL 信号）

    W_ho 不再用 e-prop 更新——改用 delta rule 局部监督信号（apply_output_delta）。
    W_hh 由 SynapseGraph.sparse_weight_update 处理。
    """
    scale = lr * modulator
    delta_W_ih = (scale * elig_ih).clamp(-clip, clip)
    W_ih = (W_ih + delta_W_ih).clamp(min=0.0)
    decay = 1.0 - l2_reg
    W_ih = W_ih * decay
    return W_ih, delta_W_ih.norm()


class SNNBrainSparse(SNNBrain):
    """稀疏连接版 SNN 大脑

    继承 SNNBrain，只替换 W_hh/elig_hh 路径为 SynapseGraph。
    保留：Memory, k-WTA, DistRPE, homeostasis, neurogenesis 触发逻辑。
    """

    def __init__(self, device=DEVICE, n_input=NUM_INPUT_NEURONS,
                 n_output=NUM_OUTPUT_NEURONS, n_hidden=INITIAL_HIDDEN_NEURONS,
                 n_max_hidden=MAX_HIDDEN_NEURONS,
                 k_per_neuron: int = 128,
                 edge_growth_factor: float = 4.0):
        """
        Args:
            k_per_neuron: 每个神经元的目标连接数
            edge_growth_factor: max_edges = 初始 nnz × growth_factor
        """
        # 调用父类 __init__（它会创建稠密 W_hh/elig_hh）
        super().__init__(device, n_input, n_output, n_hidden, n_max_hidden)

        self.k_per_neuron = k_per_neuron

        # ── 将稠密 W_hh 转换为稀疏 SynapseGraph ──
        # 注意：父类 __init__ 已经初始化了 W_hh（含拓扑掩码和 mask）
        self.synapse_graph = SynapseGraph.from_dense(
            self.W_hh, device,
            lr_scale_matrix=self._lr_scale_hh,
            growth_factor=edge_growth_factor,
        )

        # 释放稠密矩阵占用的显存
        # 用 _delattr_safe 避免属性不存在时报错
        for attr in ['W_hh', 'elig_hh', '_w_hh_cross_mask',
                      '_lr_scale_hh', '_effective_W_hh_active']:
            if hasattr(self, attr):
                delattr(self, attr)

        # ── v25 P1: Memory-Direct 独立预测路径 ──
        # W_mem_out 是独立于 W_ho 的权重矩阵，
        # Memory recall 通过此矩阵直接映射到输出空间，绕过 W_ho。
        # 这让 Memory 预测方向与 SNN 产生互补性（解决 cos=0.998 共线问题）。
        fan_in_mem = int(n_max_hidden * 0.5)
        fan_out_mem = n_output
        xavier_mem = (6.0 / (fan_in_mem + fan_out_mem)) ** 0.5
        # v28: 移除 0.01 缩放——旧值让 W_mem_out 比 W_ho 小 100x
        # Memory 无法产生有意义的输出贡献
        self.W_mem_out = torch.randn(n_output, n_max_hidden, device=device) * xavier_mem
        self.W_mem_out *= self._w_ho_mask  # 使用与 W_ho 相同的拓扑掩码
        # 为 W_mem_out 创建 elig 追踪（复用 elig_ho 的形状）
        self.elig_mem_out = torch.zeros(n_output, n_max_hidden, device=device)

        # ── v29: target → Memory value 投影矩阵 ──
        # 每个脑区有自己的投影：target_emb (n_output=32) → memory_value (MEMORY_DIM=32)
        # 维度一样但每个脑区需要在不同“视角”记忆同一个 target
        # 生物学依据：皇层→海马体的传入投射，不同皮层区域用不同的结构编码输入
        from config import MEMORY_DIM
        num_blocks_val = len(BRAIN_REGIONS)
        target_proj_scale = (6.0 / (n_output + MEMORY_DIM)) ** 0.5
        self._target_projectors = torch.randn(
            num_blocks_val, MEMORY_DIM, n_output, device=device
        ) * target_proj_scale
        self._memory_dim = MEMORY_DIM

        # ── v25: 输出层 k-WTA 参数 ──
        self._output_kwta_k = max(1, int(n_output * OUTPUT_KWTA_RATIO))

        print(f"[SNNBrainSparse] 稀疏图构建完成: {self.synapse_graph}")
        print(f"  显存节省: 删除了 5 个 ({self.n_max}×{self.n_max}) 矩阵 "
              f"≈ {5 * self.n_max**2 * 4 / 1024 / 1024:.1f} MB")
        print(f"  v25: 输出层 k-WTA k={self._output_kwta_k}/{n_output}")
        print(f"  v25: Memory-Direct W_mem_out shape={self.W_mem_out.shape}")

    def step(self, sensor_readings: torch.Tensor) -> tuple:
        """执行一个完整的感知→记忆→决策周期（稀疏版）

        主要变更：
          1. _snn_lif_p2 → _snn_lif_sparse + synapse_graph.sparse_mv
          2. _elig_update_p2 → _elig_update_sparse + synapse_graph.sparse_elig_update
        """
        if isinstance(sensor_readings, np.ndarray):
            sensor_readings = torch.from_numpy(
                sensor_readings.astype(np.float32)
            ).to(self.device)

        # 预计算 warmup_ratio
        action_steps_so_far = self.t / SNN_STEPS_PER_ACTION
        warmup_target = MEMORY_WARMUP_STEPS * 50
        warmup_ratio = min(1.0, action_steps_so_far / max(1, warmup_target))

        # 批量生成输入脉冲
        # v25: QR 正交 embedding 值可能在 [-1, 1] 范围，需 clamp 到 [0, 1]
        # 映射策略：低值→高放电概率，高值→低放电概率（速率编码的反向）
        spike_prob = (1.0 - sensor_readings).clamp(0.0, 1.0)
        input_spikes_batch = torch.bernoulli(
            spike_prob.unsqueeze(0).expand(SNN_STEPS_PER_ACTION, -1)
        )

        total_input = torch.zeros(1, device=self.device)
        total_hidden = torch.zeros(1, device=self.device)
        total_output = torch.zeros(1, device=self.device)

        n_total = self.n_max
        block_k_list: list[int] = [
            min(
                max(1, int(BRAIN_REGIONS[b].get("kwta_ratio", 0.2) * self.block_n_active[b])),
                self.block_n_active[b],
            )
            for b in range(self.num_blocks)
        ]

        # v24 Phase 3: Memory-Direct 预测输出（累积 Memory 对输出的直接贡献）
        self._memory_output_accum = torch.zeros(self.n_output, device=self.device)
        # v26: 累积调制后的隐藏层活动，供 delta rule 更新 W_ho
        self._modulated_accum = torch.zeros(self.n_max, device=self.device)
        # v26: 累积连续输出膜电位（不是二值 spike）——保留梯度信息
        self._v_output_accum = torch.zeros(self.n_output, device=self.device)

        for i in range(SNN_STEPS_PER_ACTION):
            # 1a. 稀疏递归电流（替代 torch.mv(W_hh_eff, spike_hidden)）
            I_recurrent = self.synapse_graph.sparse_mv(
                self.spike_hidden, self.ei_mask
            )

            # 1b. LIF 膜电位更新（接收外部递归电流）
            v_h, raw_spikes, in_sum = _snn_lif_sparse(
                input_spikes_batch[i],
                self.W_ih, I_recurrent,
                self.v_hidden, n_total,
                LIF_BETA, LIF_THRESHOLD,
            )
            self.v_hidden[:n_total] = v_h

            # 2. 批量 k-WTA 稀疏化（完全复用父类逻辑）
            self.spike_hidden[:n_total] = raw_spikes
            gumbel_noise = self._gumbel_pool[self._gumbel_ptr]
            self._gumbel_ptr = (self._gumbel_ptr + 1) % _GUMBEL_POOL_SIZE
            sparse_spikes = self._batch_kwta(
                self.spike_hidden, self.v_hidden, gumbel_noise, block_k_list
            )
            self.spike_hidden[:] = sparse_spikes
            self.spike_count_epoch += sparse_spikes

            # 3. Memory 调制（完全复用父类逻辑）
            memory_keys, self._modulated_buf = self.batch_memory.batch_forward(
                sparse_spikes, warmup_ratio
            )
            self._last_memory_keys_batch = memory_keys.detach()

            # 3b. v28: Memory-Direct 通过独立 W_mem_out 映射
            # v25 用 memory_delta = modulated - sparse（太小，~0.006 范数）
            # v28: 直接用 Memory recall 累积到输出——Memory 的贡献应该是独立通路
            # 只有当 Memory 调制产生了差异信号时才贡献
            memory_delta = self._modulated_buf - sparse_spikes
            # 只在有实际调制差异时贡献（避免 warmup 前的噪声）
            if memory_delta.abs().sum() > 0.01:
                memory_output_contrib = torch.mv(self.W_mem_out, memory_delta)
                self._memory_output_accum += memory_output_contrib.detach()

            # v26: 累积调制后的隐藏层活动（供 delta rule 使用）
            self._modulated_accum += self._modulated_buf.detach()

            total_hidden += sparse_spikes.sum()

            # 4. 输出层 + v25 输出层 k-WTA（只让 top-k 输出神经元放电）
            I_output = torch.mv(self.W_ho, self._modulated_buf)
            self.v_output = LIF_BETA * self.v_output + (1.0 - LIF_BETA) * I_output
            raw_output_spikes = (self.v_output >= LIF_THRESHOLD).float()
            # v25: 输出层 k-WTA 稀疏化——防止全部 32 个输出神经元同时放电
            if raw_output_spikes.sum() > self._output_kwta_k:
                _, top_idx = self.v_output.topk(self._output_kwta_k)
                kwta_mask = torch.zeros_like(raw_output_spikes)
                kwta_mask.scatter_(0, top_idx, 1.0)
                self.spike_output = raw_output_spikes * kwta_mask
            else:
                self.spike_output = raw_output_spikes
            self.v_output = self.v_output - self.spike_output * LIF_THRESHOLD

            # v26: 累积连续膜电位（delta rule 用连续值而不是二值 spike）
            self._v_output_accum += self.v_output.detach()

            # 5a. e-prop ih/ho 资格迹更新（稀疏版——不含 elig_hh）
            (
                self.elig_ih, self.elig_ho,
                self.trace_input, self.trace_hidden,
            ) = _elig_update_sparse(
                sparse_spikes, input_spikes_batch[i], self.spike_output,
                self.trace_input, self.trace_hidden,
                self.elig_ih, self.elig_ho,
                _P2_ELIGIBILITY_DECAY,
                self._w_ih_mask,
            )

            # 5b. elig_hh 稀疏更新（SynapseGraph 内部处理）
            self.synapse_graph.sparse_elig_update(
                sparse_spikes, self.trace_hidden, _P2_ELIGIBILITY_DECAY
            )

            # 6. 记录输出脉冲历史
            self.output_spike_history[self.history_ptr % SPIKE_HISTORY_WINDOW] = self.spike_output
            self.history_ptr += 1

            total_input += in_sum
            total_output += self.spike_output.sum()

            self.t += 1

        # 暴露 memory_prediction 供外部使用
        # 这是 Memory recall 通过 W_ho 映射到输出层的累积贡献
        self.memory_prediction = self._memory_output_accum.detach()

        # 记录脉冲模式
        self._pattern_buffer[self._pattern_ptr % SATURATION_WINDOW] = self.spike_hidden.detach()
        self._pattern_ptr += 1
        self._pattern_count = min(self._pattern_count + 1, SATURATION_WINDOW)

        self.step_count_epoch += SNN_STEPS_PER_ACTION

        # 动作选择
        spike_counts = self.output_spike_history.sum(dim=0)
        if spike_counts.sum().item() == 0:
            action = torch.randint(0, self.n_output, (1,), device=self.device).item()
        else:
            action = spike_counts.argmax().item()

        # 统计信息（复用父类格式）
        n_active_now = self.n_active
        surprise_emas = self.batch_memory.surprise_emas
        stat_scalars = torch.cat([
            torch.stack([
                (total_input / (self.n_input * SNN_STEPS_PER_ACTION)).squeeze(),
                (total_hidden / max(1, n_active_now * SNN_STEPS_PER_ACTION)).squeeze(),
                (total_output / (self.n_output * SNN_STEPS_PER_ACTION)).squeeze(),
                self.v_hidden.mean(),
                self.v_hidden.max(),
                surprise_emas.mean(),
            ]),
            surprise_emas,
            spike_counts.detach().float(),
            self.v_output.detach(),
        ])
        sc = stat_scalars.cpu().numpy()
        nb = self.num_blocks
        no = self.n_output
        stats = {
            "input_spike_rate": float(sc[0]),
            "hidden_spike_rate": float(sc[1]),
            "output_spike_rate": float(sc[2]),
            "v_hidden_mean": float(sc[3]),
            "v_hidden_max": float(sc[4]),
            "memory_surprise": float(sc[5]),
            "block_surprises": sc[6:6 + nb].tolist(),
            "output_spike_counts": sc[6 + nb:6 + nb + no],
            "v_output": sc[6 + nb + no:6 + nb + 2 * no],
            "n_active_neurons": n_active_now,
            "block_n_active": list(self.block_n_active),
            "total_neurons_born": self.total_neurons_born,
            "total_neurons_pruned": self.total_neurons_pruned,
            "representation_saturation": self.representation_saturation,
            # 稀疏图特有统计
            "synapse_nnz": self.synapse_graph.nnz,
            "synapse_utilization": self.synapse_graph.nnz / self.synapse_graph.max_edges,
        }

        return action, stats

    def apply_reward(self, reward: float) -> float:
        """应用奖惩信号（稀疏版）— W_hh 更新由 SynapseGraph 处理"""
        # ── Step 1: Distributional RPE（完全复用父类逻辑）──
        rpes = reward - self.quantile_baselines
        asymmetric_rpes = torch.where(
            rpes >= 0,
            self.quantile_taus * rpes,
            (1.0 - self.quantile_taus) * rpes,
        )
        self.quantile_baselines = (
            DIST_RPE_BASELINE_DECAY * self.quantile_baselines +
            (1.0 - DIST_RPE_BASELINE_DECAY) * reward
        )
        dist_rpe = asymmetric_rpes.mean().item()
        self.reward_signal = REWARD_DECAY * self.reward_signal + (
            1.0 - REWARD_DECAY
        ) * dist_rpe

        # ── Step 2: Memory 学习（RL 模式，向后兼容）──
        # v29: 如果有联想记忆目标，优先用联想模式；否则回退到 RL 模式
        if self._last_memory_keys_batch is not None:
            target_vals = getattr(self, '_pending_memory_target', None)
            self.batch_memory.batch_learn(
                self._last_memory_keys_batch, reward,
                target_values=target_vals,
            )
            # 清除待学习目标
            self._pending_memory_target = None

        # ── Step 3: 全局 RPE modulator ──
        max_surprise_t = self.batch_memory.surprise_emas.max()
        clamped_surprise = torch.clamp(max_surprise_t, max=SURPRISE_FACTOR_MAX - 1.0)
        global_surprise_factor = 1.0 + clamped_surprise.item()
        modulator = self.reward_signal * global_surprise_factor * NEUROMODULATOR_SCALE

        # ── Step 4a: v26 只更新 W_ih（e-prop RL）—— W_ho 用 delta rule 另外更新 ──
        self.W_ih, ih_change = _weight_update_sparse_ih(
            modulator,
            EPROP_LEARNING_RATE,
            WEIGHT_UPDATE_CLIP,
            WEIGHT_L2_REGULARIZATION,
            self.elig_ih,
            self.W_ih,
        )

        # ── Step 4b: W_hh 稀疏权重更新（SynapseGraph，e-prop RL）──
        hh_change = self.synapse_graph.sparse_weight_update(
            modulator, EPROP_LEARNING_RATE,
            WEIGHT_UPDATE_CLIP, WEIGHT_L2_REGULARIZATION,
        )

        # 拓扑掩码保护（W_ih）
        self.W_ih *= self._w_ih_mask

        total_change = ih_change.item() + hh_change.item()

        # 权重变化历史
        self._weight_change_history.append(total_change)
        # 简化版按块统计（稀疏图暂不按块拆分）
        for b in range(self.num_blocks):
            bs = self.block_start[b]
            bn = self.block_n_active[b]
            if bn > 0:
                block_val = self.W_ih[bs: bs + bn].abs().sum().item() / bn
                self._weight_change_history_per_block[b].append(block_val)
            else:
                self._weight_change_history_per_block[b].append(0.0)

        return total_change

    def apply_output_delta(self, target_emb: torch.Tensor) -> float:
        """v26: Delta rule 更新 W_ho / W_mem_out——每个输出神经元收到自己的误差信号

        生物学原理（Widrow-Hoff 1960 / 神经科学 delta rule）：
        每个输出突触的权重更新取决于：
          ΔW_ho[i,j] = lr * error[i] * input[j]
        其中 error[i] = target[i] - predicted[i]（该神经元应该放多少电 vs 实际放了多少）
        input[j] = 累积的调制后隐藏层活动（pre-synaptic activity）

        这是完全局部的学习规则——每个突触只看自己的 pre/post 活动 + 局部误差。

        Args:
            target_emb: (n_output,) 目标 embedding
            predicted_emb: (n_output,) SNN 预测的 embedding（已归一化或累积值）

        Returns:
            权重变化量
        """
        # v26: 使用连续的输出膜电位作为“预测向量”（不是二值 spike）
        # 膜电位保留了连续梯度信息，二值 spike 会丢失方向信息
        v_pred = self._v_output_accum / max(1, SNN_STEPS_PER_ACTION)
        v_pred_norm = v_pred / (v_pred.norm() + 1e-8)

        # 误差向量：每个输出维度独立的误差信号
        error = target_emb - v_pred_norm  # (n_output,)

        # Delta rule: ΔW = lr * outer(error, input)
        # input = 累积的调制后隐藏层活动 / 步数（归一化）
        input_signal = self._modulated_accum / max(1, SNN_STEPS_PER_ACTION)

        # W_ho 更新
        delta_W_ho = DELTA_LEARNING_RATE * torch.outer(error, input_signal)
        delta_W_ho = delta_W_ho.clamp(-WEIGHT_UPDATE_CLIP, WEIGHT_UPDATE_CLIP)
        self.W_ho = (self.W_ho + delta_W_ho).clamp(-OUTPUT_WEIGHT_CLAMP, OUTPUT_WEIGHT_CLAMP)
        self.W_ho *= self._w_ho_mask

        # W_mem_out 更新（同样的 delta rule）
        delta_W_mem = DELTA_LEARNING_RATE * 0.5 * torch.outer(error, input_signal)
        delta_W_mem = delta_W_mem.clamp(-WEIGHT_UPDATE_CLIP, WEIGHT_UPDATE_CLIP)
        self.W_mem_out = (self.W_mem_out + delta_W_mem).clamp(-OUTPUT_WEIGHT_CLAMP, OUTPUT_WEIGHT_CLAMP)
        self.W_mem_out *= self._w_ho_mask

        # v28: W_ho 行范数保护——防止 L2 衰减将输出权重缓慢杀死到零
        # 生物学依据：输出层突触有稳态可塑性（Turrigiano 1998），
        # 当突触群体权重低于功能阈值时会上调以维持信号传输
        ho_row_norms = self.W_ho.norm(dim=1, keepdim=True)
        min_row_norm = 0.1  # 最小行范数——保证每个输出维度至少有微弱信号
        scale_up = torch.where(
            ho_row_norms < min_row_norm,
            min_row_norm / (ho_row_norms + 1e-8),
            torch.ones_like(ho_row_norms),
        )
        self.W_ho = self.W_ho * scale_up

        return (delta_W_ho.norm() + delta_W_mem.norm()).item()

    @torch.no_grad()
    def learn_memory_target(self, target_emb: torch.Tensor) -> None:
        """v29: 联想记忆学习——让 Memory 记住 context→target 映射

        "用记忆换智商"核心实现：
          SNN 编码 context → Memory 存储 key→target_value
          下次看到类似 context → Memory 直接 recall 出正确 target

        同构模块设计：
          learn_memory_target 只设置 _pending_memory_target，
          实际学习在 apply_reward 中通过 batch_learn(target_values=...) 完成。
          觅食任务不调用此方法 → 自动回退 RL 模式 → 向后兼容。

        Args:
            target_emb: (n_output,) 正确答案的 embedding 向量
        """
        if self._last_memory_keys_batch is None:
            return

        # 投影 target_emb 到每个脑区的 Memory value 空间
        # target_emb: (n_output,) → (num_blocks, MEMORY_DIM)
        # _target_projectors: (num_blocks, MEMORY_DIM, n_output)
        projected = torch.matmul(
            self._target_projectors,    # (B, D, n_output)
            target_emb.unsqueeze(-1),   # (n_output, 1)
        ).squeeze(-1)  # (B, D)

        # 归一化——让 Memory value 的量级与 key 一致
        projected = torch.tanh(projected)

        # 存储为待学习目标——在 apply_reward 中实际执行学习
        self._pending_memory_target = projected

    def _update_effective_W_hh(self) -> None:
        """覆盖父类——稀疏版不需要此方法（无稠密 _effective_W_hh_active）"""
        pass  # SynapseGraph 内部已含 ei_mask 逻辑

    def grow_neurons(self, n_new: int = NEURONS_PER_GROWTH,
                     block_idx: int = -1) -> int:
        """稀疏版神经发生：新神经元用 add_edges 建立随机连接"""
        total_grown = 0
        blocks_to_grow = (
            [block_idx] if block_idx >= 0
            else [b for b in range(self.num_blocks) if self._should_grow_block(b)]
        )

        for b in blocks_to_grow:
            bs = self.block_start[b]
            bn = self.block_n_active[b]
            bmax = self.block_max_sizes[b]
            available = bmax - bn
            actual_new = min(n_new, available)
            if actual_new <= 0:
                continue

            new_bn = bn + actual_new
            region = BRAIN_REGIONS[b]

            # W_ih: 只连接该脑区的传感器（保持稠密——远小于 n²）
            sensor_ids = region["sensor_indices"]
            new_ih = torch.zeros(actual_new, self.n_input, device=self.device)
            if sensor_ids:
                n_sensors = len(sensor_ids)
                vals = (torch.randn(actual_new, n_sensors, device=self.device)
                        * INITIAL_WEIGHT_STD * 0.5 + INITIAL_WEIGHT_MEAN * 0.5).abs()
                mask_s = torch.rand(actual_new, n_sensors, device=self.device) < INPUT_HIDDEN_DENSITY
                new_ih[:, sensor_ids] = vals * mask_s.float()
            self.W_ih[bs + bn: bs + new_bn] = new_ih

            # 新神经元的全局 ID
            new_neuron_ids = torch.arange(
                bs + bn, bs + new_bn, device=self.device
            )

            # 块内连接：新神经元连接本块现有神经元
            existing_in_block = torch.arange(bs, bs + bn, device=self.device)
            if bn > 0:
                k_intra = min(self.k_per_neuron // 2, bn)
                self.synapse_graph.create_connections_for_new_neurons(
                    new_neuron_ids, existing_in_block,
                    k_in=k_intra, k_out=k_intra,
                    weight_mean=INITIAL_WEIGHT_MEAN * 0.3,
                    weight_std=INITIAL_WEIGHT_STD * 0.3,
                )

            # 跨块连接：按 REGION_CONNECTIONS 定义创建
            region_name = region["name"]
            for src_name, dst_name, density, lr_s in REGION_CONNECTIONS:
                if src_name == region_name:
                    dst_b = self._name_to_idx[dst_name]
                    obs, obn = self.block_start[dst_b], self.block_n_active[dst_b]
                    if obn == 0:
                        continue
                    other_ids = torch.arange(obs, obs + obn, device=self.device)
                    k_cross = max(1, int(obn * density))
                    self.synapse_graph.create_connections_for_new_neurons(
                        new_neuron_ids, other_ids,
                        k_in=0, k_out=k_cross,
                        weight_mean=INITIAL_WEIGHT_MEAN * 0.2,
                        weight_std=INITIAL_WEIGHT_STD * 0.2,
                        lr_scale_val=lr_s,
                    )
                elif dst_name == region_name:
                    src_b = self._name_to_idx[src_name]
                    obs, obn = self.block_start[src_b], self.block_n_active[src_b]
                    if obn == 0:
                        continue
                    other_ids = torch.arange(obs, obs + obn, device=self.device)
                    k_cross = max(1, int(obn * density))
                    self.synapse_graph.create_connections_for_new_neurons(
                        new_neuron_ids, other_ids,
                        k_in=k_cross, k_out=0,
                        weight_mean=INITIAL_WEIGHT_MEAN * 0.2,
                        weight_std=INITIAL_WEIGHT_STD * 0.2,
                        lr_scale_val=lr_s,
                    )

            # W_ho: 只有 output=True 的脑区连接输出
            if region.get("output", False):
                new_ho = torch.randn(self.n_output, actual_new, device=self.device) * INITIAL_WEIGHT_STD * 0.3
                mask_ho = torch.rand(self.n_output, actual_new, device=self.device) < HIDDEN_OUTPUT_DENSITY
                self.W_ho[:, bs + bn: bs + new_bn] = (new_ho * mask_ho.float()).abs()

            # 删除自连接
            self.synapse_graph.remove_self_loops()

            self.block_n_active[b] = new_bn
            self.batch_memory.grow_to(b, new_bn)
            total_grown += actual_new

            self._pre_growth_efficiency[b] = self._recent_food_efficiency
            self._post_growth_episodes[b] = 0
            self._growth_integrated[b] = False

        if total_grown > 0:
            self.total_neurons_born += total_grown
            self.n_hidden = self.n_active
            # 稀疏版不需要 _update_effective_W_hh
            self._build_batch_kwta_indices()

        return total_grown

    def prune_neurons(self) -> int:
        """稀疏版修剪：删除弱边而非重排矩阵"""
        total_pruned = 0

        for b in range(self.num_blocks):
            bs = self.block_start[b]
            bn = self.block_n_active[b]
            if bn <= PRUNE_MIN_NEURONS:
                continue

            # 计算每个神经元的入连接权重总和
            neuron_ids = torch.arange(bs, bs + bn, device=self.device)
            incoming = self.synapse_graph.incoming_weight_sum(neuron_ids)
            # 加上 W_ih 的贡献
            incoming += self.W_ih[bs: bs + bn].abs().sum(dim=1)

            weak_mask = incoming < PRUNE_WEIGHT_THRESHOLD
            n_weak = int(weak_mask.sum().item())
            if n_weak == 0:
                continue

            max_prunable = bn - PRUNE_MIN_NEURONS
            if n_weak > max_prunable:
                _, sorted_idx = incoming.sort()
                weak_mask = torch.zeros(bn, dtype=torch.bool, device=self.device)
                weak_mask[sorted_idx[:max_prunable]] = True
                n_weak = max_prunable

            # 删除弱神经元的所有边
            weak_neuron_ids = neuron_ids[weak_mask]
            edge_indices = self.synapse_graph.get_edges_for_neurons(weak_neuron_ids)
            if edge_indices.numel() > 0:
                keep_mask = torch.ones(self.synapse_graph.nnz, dtype=torch.bool, device=self.device)
                keep_mask[edge_indices] = False
                self.synapse_graph.remove_edges(keep_mask)

            # 清零弱神经元的 W_ih / W_ho / 状态
            for nid in weak_neuron_ids:
                idx = nid.item()
                self.W_ih[idx] = 0.0
                self.W_ho[:, idx] = 0.0
                self.v_hidden[idx] = 0.0
                self.spike_hidden[idx] = 0.0
                self.trace_hidden[idx] = 0.0
                self.spike_count_epoch[idx] = 0.0

            # 注意：稀疏版修剪不做紧凑重排（不改变 block_n_active）
            # 弱神经元保留神经元 ID 但所有连接被清除
            # 它们可以在未来被 neurogenesis 重新激活
            total_pruned += n_weak

        if total_pruned > 0:
            self.total_neurons_pruned += total_pruned
            self._build_batch_kwta_indices()

        return total_pruned

    def reset_state(self, food_efficiency: float = 0.0) -> None:
        """重置状态（重置 SynapseGraph 资格迹）"""
        super().reset_state(food_efficiency)
        self.synapse_graph.reset_elig()

    def get_weights_snapshot(self) -> dict:
        """v24: 返回稀疏权重快照"""
        n = self.n_active
        return {
            "W_ih": self.W_ih[:n].detach().cpu().clone(),
            "W_hh_sparse": {
                "nnz": self.synapse_graph.nnz,
                "src": self.synapse_graph.src[:self.synapse_graph.nnz].detach().cpu().clone(),
                "dst": self.synapse_graph.dst[:self.synapse_graph.nnz].detach().cpu().clone(),
                "weight": self.synapse_graph.weight[:self.synapse_graph.nnz].detach().cpu().clone(),
            },
            "W_ho": self.W_ho[:, :n].detach().cpu().clone(),
        }

    def get_weight_stats(self) -> dict:
        """v24: 返回稀疏权重统计"""
        n = self.n_active

        def _stats(w, name):
            w_np = w.detach().cpu().numpy()
            return {
                f"{name}_mean": float(np.mean(w_np)),
                f"{name}_std": float(np.std(w_np)),
                f"{name}_max": float(np.max(w_np)),
                f"{name}_nnz_ratio": float(np.count_nonzero(w_np) / max(w_np.size, 1)),
            }

        stats = {}
        stats.update(_stats(self.W_ih[:n], "W_ih"))
        stats.update(_stats(self.W_ho[:, :n], "W_ho"))
        # 稀疏 W_hh 统计
        graph_stats = self.synapse_graph.stats()
        stats["W_hh_nnz"] = graph_stats["nnz"]
        stats["W_hh_mean"] = graph_stats["mean_weight"]
        stats["W_hh_max"] = graph_stats["max_weight"]
        stats["W_hh_utilization"] = graph_stats["utilization"]
        return stats
