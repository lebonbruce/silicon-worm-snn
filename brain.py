"""
brain.py — GPU SNN 大脑（LIF + e-prop + k-WTA + Titans Memory + Distributional RPE）

Phase 2 核心升级：
  1. SpikeMemory（Google Titans 2024 适配 SNN）：
     隐藏层脉冲模式 → 压缩 key → M 矩阵在线学习 → 预测调制隐藏层
     天然产生惊讶信号（预测误差）
  2. Distributional RPE（Dabney 2020 Nature）：
     5 个分位数多巴胺神经元群替代单标量 RPE，
     异质信号天然抑制极端事件

性能优化 v3（基于 profiling 结果）：
  - 预分配所有 GPU 缓冲区，消除热循环内的 tensor 分配
  - 预生成 Gumbel 噪声池，消除每子步的 rand+log+log
  - I_hidden / modulated_spikes 使用预分配缓冲区

架构（Phase 2 信号流）：
  传感器(24) → [速率编码→脉冲] → 输入层 LIF(24)
                                       ↓  W_ih (稀疏)
                                隐藏层 LIF(128) ← 递归 W_hh (稀疏)
                                       ↓        ↑
                                [概率 k-WTA 稀疏化, k=25]
                                       ↓
                                SpikeMemory.encode → key(32)
                                SpikeMemory.recall(key) → prediction
                                SpikeMemory.modulate(隐藏脉冲, prediction)
                                       ↓ (调制后脉冲)
                                       ↓  W_ho (稀疏)
                                输出层 LIF(4)
                                       ↓
                                [脉冲率投票 → action]

  学习：
    e-prop 三因子: ΔW = lr × dist_rpe_modulator × eligibility
    记忆:          M.learn(key, reward_outcome) → surprise
    调制:          高 surprise → 放大 e-prop 学习信号
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import deque


# ═══ Phase 2 核心函数：JIT 编译 + 批量 k-WTA ═══
# v20.1 测试结论：
#   - torch.compile(reduce-overhead) 不兼容 elig 的 in-place 操作（mul_, addr_）
#   - torch.compile(default) 在 672×672 矩阵规模下无提速（Triton 开销 ≥ 收益）
#   - JIT 对此规模已是最优选择
#   - 批量 k-WTA（padded batch topk）相比 JIT 循环快 1.19x
_USE_COMPILE = False  # JIT 已是最优；设 True 可测试 torch.compile

@torch.jit.script
def _snn_lif_p2(
    input_spikes: torch.Tensor,
    W_ih: torch.Tensor,
    W_hh_eff: torch.Tensor,
    v_hidden: torch.Tensor,
    spike_hidden: torch.Tensor,
    n: int,
    lif_beta: float,
    lif_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Phase 2 LIF 膜电位更新 — JIT 编译

    v18 重构：将 LIF 更新与资格迹计算分离。
    资格迹必须在 k-WTA 稀疏化之后用 sparse_spikes 计算，
    否则 e-prop 在学习一个它实际没有执行的行为。

    只负责 LIF 膜电位更新，返回 raw_spikes 供外部 k-WTA 处理。
    """
    # 1. 隐藏层电流
    I_hidden = torch.mv(W_ih[:n], input_spikes) + torch.mv(W_hh_eff, spike_hidden[:n])

    # 2. LIF 隐藏层（无 k-WTA，raw spikes 由外部按块稀疏化）
    v_h = lif_beta * v_hidden[:n] + (1.0 - lif_beta) * I_hidden
    raw_spikes = (v_h >= lif_threshold).float()
    v_h = v_h - raw_spikes * lif_threshold

    return v_h, raw_spikes, input_spikes.sum()


@torch.jit.script
def _elig_update_p2(
    sparse_spikes: torch.Tensor,
    input_spikes: torch.Tensor,
    spike_output: torch.Tensor,
    trace_input: torch.Tensor,
    trace_hidden: torch.Tensor,
    elig_ih: torch.Tensor,
    elig_hh: torch.Tensor,
    elig_ho: torch.Tensor,
    elig_decay: float,
    hh_topo_mask: torch.Tensor,
    ih_topo_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor]:
    """e-prop 三因子资格迹更新 — JIT 编译

    v18 修复：使用 k-WTA 后的 sparse_spikes（实际执行的动作），
    而非 raw_spikes（所有超阈值神经元）。

    v20 性能优化：在资格迹累积后立即应用拓扑掩码，
    防止在永久为零的连接位置累积资格迹。
    这减少了 apply_reward 中不必要的计算。

    大脑原理：突触可塑性基于实际发生的突触前/后活动（Hebb 法则），
    不基于"本可以发放但被抑制的"神经元活动。
    """
    # 输入→隐藏资格迹（in-place: mul_ + addr_ 避免临时矩阵分配）
    new_trace_input = elig_decay * trace_input + input_spikes
    elig_ih.mul_(elig_decay).addr_(sparse_spikes, new_trace_input)
    # v20: 拓扑掩码 — 每个脑区只接收特定传感器
    elig_ih.mul_(ih_topo_mask)

    # 隐藏→隐藏资格迹
    new_trace_hidden = elig_decay * trace_hidden + sparse_spikes
    elig_hh.mul_(elig_decay).addr_(sparse_spikes, new_trace_hidden)
    # v20: 拓扑掩码 — 只在定义的跨块连接路径上累积资格迹
    elig_hh.mul_(hh_topo_mask)

    # 隐藏→输出资格迹
    elig_ho.mul_(elig_decay).addr_(spike_output, new_trace_hidden)

    return elig_ih, elig_hh, elig_ho, new_trace_input, new_trace_hidden


@torch.jit.script
def _weight_update_p2(
    modulator: float,
    lr: float,
    clip: float,
    l2_reg: float,
    ho_clamp: float,
    elig_ih: torch.Tensor,
    elig_hh: torch.Tensor,
    elig_ho: torch.Tensor,
    W_ih: torch.Tensor,
    W_hh: torch.Tensor,
    W_ho: torch.Tensor,
    ei_mask: torch.Tensor,
    n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Phase 2 权重更新 — JIT 编译融合版

    v13.4: 添加 L2 拼ᦟ正则化（weight decay），防止长期学习的权重漂移。
    大脑原理：突触权重受稳态约束，不会无限在任一方向漂移。
    """
    scale = lr * modulator
    delta_W_ih = (scale * elig_ih).clamp(-clip, clip)
    delta_W_hh = (scale * elig_hh).clamp(-clip, clip)
    delta_W_ho = (scale * elig_ho).clamp(-clip, clip)

    W_ih = (W_ih + delta_W_ih).clamp(min=0.0)
    W_hh = (W_hh + delta_W_hh).clamp(min=0.0)
    # v25: W_ho 允许负权重（输出层需要抑制关系来区分 token）
    # 并 clamp 到 ±ho_clamp 防止训练中膨胀
    W_ho = (W_ho + delta_W_ho).clamp(-ho_clamp, ho_clamp)

    # v13.4: L2 weight decay —— 向 0 收缩防止漂移
    # (1 - l2_reg) 系数每步将权重收缩微小量
    decay = 1.0 - l2_reg
    W_ih = W_ih * decay
    W_hh = W_hh * decay
    W_ho = W_ho * decay

    W_hh.fill_diagonal_(0.0)
    effective_W_hh = W_hh[:n, :n] * ei_mask[:n].unsqueeze(1)

    total_change = delta_W_ih.norm() + delta_W_hh.norm() + delta_W_ho.norm()
    return W_ih, W_hh, W_ho, effective_W_hh, total_change


@torch.jit.script
def _kwta_block_jit(
    raw_spikes: torch.Tensor,
    v_hidden: torch.Tensor,
    gumbel_noise: torch.Tensor,
    block_starts: list[int],
    block_n_active: list[int],
    block_k: list[int],
    kwta_temp: float,
) -> torch.Tensor:
    """v16 性能优化：按块独立 k-WTA 稀疏化 — JIT 编译版

    将原来 Python for 循环中的 4×5 = 20 次 GPU kernel launch
    融合为 TorchScript 中的单个编译块，显著减少 Python 解释器开销。

    大脑原理：每个皮层柱有独立的抑制性中间神经元网络，
    局部 WTA 在柱内独立进行，不与其他柱竞争。
    """
    result = torch.zeros_like(raw_spikes)
    for i in range(len(block_starts)):
        bs = block_starts[i]
        bn = block_n_active[i]
        k = block_k[i]
        if bn == 0:
            continue
        block_v = v_hidden[bs: bs + bn]
        block_s = raw_spikes[bs: bs + bn]
        gumbel = gumbel_noise[bs: bs + bn]
        noisy = block_v + kwta_temp * gumbel
        _, top_idx = torch.topk(noisy, k=k)
        mask = torch.zeros(bn, device=raw_spikes.device)
        mask.scatter_(0, top_idx, 1.0)
        result[bs: bs + bn] = block_s * mask
    return result


# ═══ v20.1: torch.compile 版本（优先使用） ═══
# 这些函数是普通 Python 函数，由 torch.compile 自动融合内核。
# 与 JIT 版本数学等价，但 compile 能挍获整个计算图并动态优化。

def _snn_lif_compiled(
    input_spikes: torch.Tensor,
    W_ih: torch.Tensor,
    W_hh_eff: torch.Tensor,
    v_hidden: torch.Tensor,
    spike_hidden: torch.Tensor,
    n: int,
    lif_beta: float,
    lif_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """数学等价于 _snn_lif_p2，但用 torch.compile 替代 JIT"""
    I_hidden = torch.mv(W_ih[:n], input_spikes) + torch.mv(W_hh_eff, spike_hidden[:n])
    v_h = lif_beta * v_hidden[:n] + (1.0 - lif_beta) * I_hidden
    raw_spikes = (v_h >= lif_threshold).float()
    v_h = v_h - raw_spikes * lif_threshold
    return v_h, raw_spikes, input_spikes.sum()


def _elig_update_compiled(
    sparse_spikes: torch.Tensor,
    input_spikes: torch.Tensor,
    spike_output: torch.Tensor,
    trace_input: torch.Tensor,
    trace_hidden: torch.Tensor,
    elig_ih: torch.Tensor,
    elig_hh: torch.Tensor,
    elig_ho: torch.Tensor,
    elig_decay: float,
    hh_topo_mask: torch.Tensor,
    ih_topo_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor]:
    """数学等价于 _elig_update_p2，但用 torch.compile 替代 JIT"""
    new_trace_input = elig_decay * trace_input + input_spikes
    elig_ih.mul_(elig_decay).addr_(sparse_spikes, new_trace_input)
    elig_ih.mul_(ih_topo_mask)

    new_trace_hidden = elig_decay * trace_hidden + sparse_spikes
    elig_hh.mul_(elig_decay).addr_(sparse_spikes, new_trace_hidden)
    elig_hh.mul_(hh_topo_mask)

    elig_ho.mul_(elig_decay).addr_(spike_output, new_trace_hidden)

    return elig_ih, elig_hh, elig_ho, new_trace_input, new_trace_hidden


def _weight_update_compiled(
    modulator: float,
    lr: float,
    clip: float,
    l2_reg: float,
    ho_clamp: float,
    elig_ih: torch.Tensor,
    elig_hh: torch.Tensor,
    elig_ho: torch.Tensor,
    W_ih: torch.Tensor,
    W_hh: torch.Tensor,
    W_ho: torch.Tensor,
    ei_mask: torch.Tensor,
    n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """数学等价于 _weight_update_p2，但用 torch.compile 替代 JIT"""
    scale = lr * modulator
    delta_W_ih = (scale * elig_ih).clamp(-clip, clip)
    delta_W_hh = (scale * elig_hh).clamp(-clip, clip)
    delta_W_ho = (scale * elig_ho).clamp(-clip, clip)

    W_ih = (W_ih + delta_W_ih).clamp(min=0.0)
    W_hh = (W_hh + delta_W_hh).clamp(min=0.0)
    # v25: W_ho 允许负权重 + clamp 防膨胀
    W_ho = (W_ho + delta_W_ho).clamp(-ho_clamp, ho_clamp)

    decay = 1.0 - l2_reg
    W_ih = W_ih * decay
    W_hh = W_hh * decay
    W_ho = W_ho * decay

    W_hh.fill_diagonal_(0.0)
    effective_W_hh = W_hh[:n, :n] * ei_mask[:n].unsqueeze(1)

    total_change = delta_W_ih.norm() + delta_W_hh.norm() + delta_W_ho.norm()
    return W_ih, W_hh, W_ho, effective_W_hh, total_change


# 尝试编译（失败时回退到 JIT）
# 注意：mode='default' 而非 'reduce-overhead'，后者使用 CUDA Graph
# 但 CUDA Graph 不兼容 elig 更新中的 in-place 操作（mul_, addr_）
if _USE_COMPILE:
    try:
        _lif_fn = torch.compile(_snn_lif_compiled, mode="default")
        _elig_fn = torch.compile(_elig_update_compiled, mode="default")
        _weight_fn = torch.compile(_weight_update_compiled, mode="default")
    except Exception:
        _USE_COMPILE = False
        _lif_fn = _snn_lif_p2
        _elig_fn = _elig_update_p2
        _weight_fn = _weight_update_p2
else:
    _lif_fn = _snn_lif_p2
    _elig_fn = _elig_update_p2
    _weight_fn = _weight_update_p2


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
    # Phase 2: Distributional RPE
    DIST_RPE_NUM_QUANTILES, DIST_RPE_TAUS, DIST_RPE_BASELINE_DECAY,
    # Phase 2: Titans Memory
    MEMORY_DIM, MEMORY_ONLINE_LR, MEMORY_SURPRISE_DECAY,
    MEMORY_MODULATION_SCALE,
    # Phase 2 修复（实验分析根因 1/2/3）
    SURPRISE_FACTOR_MAX, WEIGHT_UPDATE_CLIP, MEMORY_WARMUP_STEPS,
    # v7: Neurogenesis
    MAX_HIDDEN_NEURONS, INITIAL_HIDDEN_NEURONS,
    NEURONS_PER_GROWTH, PRUNE_WEIGHT_THRESHOLD,
    PRUNE_MIN_NEURONS,
    # v8: Representation Saturation
    SATURATION_WINDOW,
    # v18: 自适应神经发生
    SATURATION_PERCENTILE, SATURATION_HISTORY_LEN,
    SURPRISE_ZSCORE_THRESHOLD, SURPRISE_HISTORY_LEN,
    GROWTH_RECOVERY_WINDOW, GROWTH_RECOVERY_RATIO,
    GROWTH_MIN_COOLDOWN, GROWTH_MAX_COOLDOWN,
    PRUNE_STABILITY_WINDOW, PRUNE_STABILITY_RATIO,
    # v13.4: L2 regularization
    WEIGHT_L2_REGULARIZATION,
    # v19: 仿生脑区拓扑
    NUM_BLOCKS, BLOCK_SIZE, BLOCK_MAX_SIZE,
    BRAIN_REGIONS, REGION_CONNECTIONS, BLOCK_SIZES, BLOCK_MAX_SIZES,
    INTRA_BLOCK_DENSITY,
    # v25: 输出层量级控制
    OUTPUT_WEIGHT_SCALE, OUTPUT_WEIGHT_CLAMP, OUTPUT_KWTA_RATIO,
)

# v21.2: Phase 2 专用资格迹衰减——4 层脑区拓扑中信号跳数多，
# 0.98 会在层间积累噪声导致 credit assignment 污染。
# 0.96 ≈ 4-5 行动步窗口，足够覆盖"走向热区"的多步策略。
# Phase 1 继续使用 config.ELIGIBILITY_DECAY (0.98) — 单层直连无此问题。
_P2_ELIGIBILITY_DECAY: float = 0.96

# ── 性能优化 v3: Gumbel 噪声池大小 ──
_GUMBEL_POOL_SIZE = 256


class BatchSpikeMemory:
    """向量化批量 SpikeMemory — 所有块的记忆操作融合为 bmm

    性能优化核心：替代原 list[SpikeMemory] + Python for 循环。
    所有参数以 (num_blocks, ...) 形状存储，运算使用 torch.bmm 批量执行。

    原: 4 块 × 3 次 mv = 12 次 GPU kernel launch/子步
    新: 3 次 bmm/子步（encode + recall + decode 各一次）

    大脑原理同 SpikeMemory（海马体 CA1 情景记忆），
    但实现为批量并行——相当于 4 个海马体亚区同时处理。
    """

    def __init__(self, num_blocks: int, block_max_size: int,
                 block_n_active: list[int], memory_dim: int,
                 device: torch.device, block_starts: list[int] = None):
        self.num_blocks = num_blocks
        self.block_max_size = block_max_size  # 所有块中最大的 max_size
        self.memory_dim = memory_dim
        self.device = device
        self.block_n_active = list(block_n_active)

        # v19: 记录每块在 flat 数组中的起始位置（支持变长块）
        if block_starts is not None:
            self.block_starts = list(block_starts)
        else:
            # 向后兼容：假设所有块等大
            self.block_starts = [i * block_max_size for i in range(num_blocks)]

        # v20 性能优化：预计算 gather/scatter 索引张量
        # 替代 _extract_block_spikes / _scatter_to_flat 中的 Python for 循环
        self._build_index_tensors()

        # 编码器: (num_blocks, memory_dim, block_max_size)
        init_scale = 1.0 / np.sqrt(block_max_size)
        self.encoders = torch.randn(
            num_blocks, memory_dim, block_max_size, device=device
        ) * init_scale

        # 记忆矩阵 M: (num_blocks, memory_dim, memory_dim)
        m_scale = 1.0 / np.sqrt(memory_dim)
        self.M_weights = torch.randn(
            num_blocks, memory_dim, memory_dim, device=device
        ) * m_scale

        # 解码器: (num_blocks, block_max_size, memory_dim)
        self.decoders = torch.randn(
            num_blocks, block_max_size, memory_dim, device=device
        ) * m_scale

        self.online_lr = MEMORY_ONLINE_LR
        self.surprise_emas = torch.zeros(num_blocks, device=device)

        # 活跃掩码: (num_blocks, block_max_size)
        self.active_mask = torch.zeros(num_blocks, block_max_size, device=device)
        for b in range(num_blocks):
            self.active_mask[b, :block_n_active[b]] = 1.0

    def _build_index_tensors(self) -> None:
        """v20 性能优化：构建 gather/scatter 索引张量

        预计算 flat→block 和 block→flat 的映射关系：
          _gather_idx: (num_blocks, block_max_size) 从 flat 数组 gather 到 block 数组
          _scatter_idx: (total,) 从 block 结果 scatter 回 flat 数组
          _scatter_block_idx: 每个 scatter 元素对应的 block 内偏移

        这些索引在 __init__ 和 grow_to 时重建，step() 中直接使用。
        """
        # gather 索引：每块从 flat 的哪些位置取值
        # 超出活跃范围的位置映射到 flat[0]（取值后被 active_mask 掩码掉）
        gather = torch.zeros(self.num_blocks, self.block_max_size, dtype=torch.long, device=self.device)
        for b in range(self.num_blocks):
            bs = self.block_starts[b]
            bn = self.block_n_active[b]
            for i in range(bn):
                gather[b, i] = bs + i
        self._gather_idx = gather

        # scatter 索引：block→flat 的反向映射（只包含活跃元素）
        scatter_flat_idx = []  # flat 数组中的目标位置
        scatter_src = []       # (block_idx, offset) 对
        for b in range(self.num_blocks):
            bs = self.block_starts[b]
            bn = self.block_n_active[b]
            for i in range(bn):
                scatter_flat_idx.append(bs + i)
                scatter_src.append((b, i))
        if scatter_flat_idx:
            self._scatter_flat_idx = torch.tensor(scatter_flat_idx, dtype=torch.long, device=self.device)
            self._scatter_block_idx = torch.tensor([s[0] for s in scatter_src], dtype=torch.long, device=self.device)
            self._scatter_offset_idx = torch.tensor([s[1] for s in scatter_src], dtype=torch.long, device=self.device)
        else:
            self._scatter_flat_idx = torch.zeros(0, dtype=torch.long, device=self.device)
            self._scatter_block_idx = torch.zeros(0, dtype=torch.long, device=self.device)
            self._scatter_offset_idx = torch.zeros(0, dtype=torch.long, device=self.device)

    @property
    def surprise_ema(self) -> float:
        """向后兼容 worm.py: self.brain.memory.surprise_ema

        v19: 返回所有脑区惊讶度的最大值。
        大脑原理：任何一个脑区发现新模式（杏仁核新颖性检测），
        都应驱动探索行为，而非被其他脑区的"正常"稀释。
        """
        return self.surprise_emas.max().item()

    def _extract_block_spikes(self, flat_spikes: torch.Tensor) -> torch.Tensor:
        """从 flat (n_max,) 数组中提取各块脉冲，填充为 (num_blocks, block_max_size)

        v20 性能优化：使用预计算 _gather_idx 索引张量 + active_mask，
        替代 Python for 循环。单次 index_select + reshape 替代 6 次切片。
        """
        # (num_blocks * block_max_size,) → (num_blocks, block_max_size)
        gathered = flat_spikes[self._gather_idx.reshape(-1)].reshape(
            self.num_blocks, self.block_max_size
        )
        return gathered * self.active_mask

    def _scatter_to_flat(self, block_tensor: torch.Tensor, flat_size: int) -> torch.Tensor:
        """将 (num_blocks, block_max_size) 结果写回到 flat (n_max,) 数组

        v20 性能优化：使用预计算 scatter 索引张量，
        替代 Python for 循环。单次 scatter_ 替代 6 次切片赋值。
        """
        result = torch.zeros(flat_size, device=self.device)
        if self._scatter_flat_idx.numel() > 0:
            values = block_tensor[self._scatter_block_idx, self._scatter_offset_idx]
            result.scatter_(0, self._scatter_flat_idx, values)
        return result

    @torch.no_grad()
    def batch_forward(self, sparse_spikes_flat: torch.Tensor,
                      warmup_ratio: float) -> tuple[torch.Tensor, torch.Tensor]:
        """批量 encode → recall → modulate（3 次 bmm 替代 12 次 mv）

        v19: 支持变长块（通过 _extract_block_spikes / _scatter_to_flat）

        Args:
            sparse_spikes_flat: (n_max,) 全隐藏层稀疏脉冲
            warmup_ratio: Memory 调制升温比例 [0, 1]

        Returns:
            keys: (num_blocks, memory_dim) 各块记忆 key
            modulated_flat: (n_max,) 调制后脉冲向量
        """
        # 提取各块脉冲: (n_max,) → (num_blocks, block_max_size)
        block_spikes = self._extract_block_spikes(sparse_spikes_flat)

        # 1. Encode: keys = tanh(encoders @ spikes)
        keys = torch.tanh(
            torch.bmm(self.encoders, block_spikes.unsqueeze(2))
        ).squeeze(2)

        # 2. Recall: predictions = M @ keys
        predictions = torch.bmm(
            self.M_weights, keys.unsqueeze(2)
        ).squeeze(2)

        # 3. Decode + Modulate
        feedback = torch.bmm(
            self.decoders, predictions.unsqueeze(2)
        ).squeeze(2)
        memory_signal = torch.tanh(feedback) * MEMORY_MODULATION_SCALE

        modulated = (block_spikes + memory_signal * warmup_ratio) * self.active_mask

        # 写回: (num_blocks, block_max_size) → (n_max,)
        return keys, self._scatter_to_flat(modulated, sparse_spikes_flat.shape[0])

    @torch.no_grad()
    def batch_learn(self, keys: torch.Tensor, reward: float,
                    target_values: torch.Tensor = None) -> None:
        """v29: 批量在线学习——支持 RL 模式和联想模式

        两种模式（同构接口）：
          1. RL 模式 (target_values=None): values = keys × reward
             → 适用于觅食等只有标量奖励的任务
          2. 联想模式 (target_values 提供): values = target_values
             → 适用于语言等需要记住结构化映射的任务
             → "用记忆换智商"核心：Memory 记住 context→answer

        生物学依据：海马体 CA1 区存储联想记忆时，
        学习目标由皮层（视觉/听觉/语言区）提供，
        而非多巴胺标量信号。多巴胺控制的是"是否值得记"，
        不是"记什么内容"。

        Args:
            keys: (num_blocks, memory_dim) 各块的 key（已 detach）
            reward: 标量奖励（RL 模式使用）
            target_values: (num_blocks, memory_dim) 联想记忆目标向量
                          如果提供，则使用联想模式，忽略 reward
        """
        if target_values is not None:
            # 联想模式：直接学习 key → target_value 映射
            values = target_values  # (B, D)
        else:
            # RL 模式（向后兼容）：学习 key → key * reward 映射
            reward_scaled = torch.tanh(
                torch.tensor(reward, dtype=torch.float32, device=self.device)
            )
            values = keys * reward_scaled  # (B, D)

        # 当前预测
        predictions = torch.bmm(
            self.M_weights, keys.unsqueeze(2)
        ).squeeze(2)  # (B, D)

        # 惊讶度 = 预测误差 L2
        errors = predictions - values  # (B, D)
        surprises = errors.norm(dim=1)  # (B,)

        # 解析梯度: dW = 2/dim * outer(error, key)
        # (B, D, 1) @ (B, 1, D) → (B, D, D)
        dim = float(keys.shape[1])
        grads = (2.0 / dim) * torch.bmm(errors.unsqueeze(2), keys.unsqueeze(1))

        self.M_weights -= self.online_lr * grads

        # 更新惊讶度 EMA（全部在 GPU 上，无 .item() 同步）
        self.surprise_emas = (
            MEMORY_SURPRISE_DECAY * self.surprise_emas +
            (1.0 - MEMORY_SURPRISE_DECAY) * surprises
        )

    def grow_to(self, block_idx: int, new_n_active: int) -> None:
        """扩展指定块的活跃维度（更新掩码 + 重建索引）"""
        assert new_n_active <= self.block_max_size
        old_n = self.block_n_active[block_idx]
        self.block_n_active[block_idx] = new_n_active
        # 新增的神经元位置掩码置 1
        if new_n_active > old_n:
            self.active_mask[block_idx, old_n:new_n_active] = 1.0
        # v20: 重建 gather/scatter 索引
        self._build_index_tensors()

    def reset(self) -> None:
        """重置运行态（有意保留 M_weights 和 surprise_emas）

        仿生设计决策（非遗忘）：
          - M_weights 是长期情景记忆（海马体 CA1），跨回合持久
          - surprise_emas 是新颖性检测基线，跨回合累积使系统
            逐渐适应"正常"模式，只对真正新颖的模式产生惊讶
          - encoders/decoders 是固定随机投影（不学习），无需重置
        """
        pass


class SNNBrain:
    """GPU SNN 大脑：LIF + e-prop + k-WTA + Titans Memory + Distributional RPE + 脑区拓扑

    v19: 仿生脑区拓扑架构。隐藏层分为 N 个功能脑区（由 BRAIN_REGIONS 定义）：
      - 不同脑区接收不同传感器输入 → 强制功能分化
      - 层级结构：感觉区→联合区→运动区
      - 只有运动区连接输出 → 迫使脑区合作
      - 每个脑区独立 k-WTA / Memory / 神经发生
      - RPE 调制按脑区独立（每个脑区用自己的 surprise）

    拓扑定义为数据（config.py），brain.py 对拓扑透明。
    """

    def __init__(self, device=DEVICE, n_input=NUM_INPUT_NEURONS,
                 n_output=NUM_OUTPUT_NEURONS, n_hidden=INITIAL_HIDDEN_NEURONS,
                 n_max_hidden=MAX_HIDDEN_NEURONS):
        self.device = device
        self.n_input = n_input
        self.n_max = n_max_hidden
        self.n_output = n_output

        # ── v19: 从 BRAIN_REGIONS 图构建脑区拓扑 ──
        self.num_blocks = NUM_BLOCKS
        self.region_names = [r["name"] for r in BRAIN_REGIONS]
        self._name_to_idx = {r["name"]: i for i, r in enumerate(BRAIN_REGIONS)}

        # 每块初始/最大神经元数（不再均匀分配）
        self.block_n_active: list[int] = list(BLOCK_SIZES)
        self.block_max_sizes: list[int] = list(BLOCK_MAX_SIZES)

        # block_start[i] = 第 i 块在隐藏层大数组中的起始索引
        # 每块占一段固定长度 block_max_sizes[i] 的槽位
        cumulative = 0
        self.block_start: list[int] = []
        for bmax in self.block_max_sizes:
            self.block_start.append(cumulative)
            cumulative += bmax

        # 向后兼容
        self.n_hidden = sum(self.block_n_active)

        # ── 拓扑掩码：限制 W_ih / W_ho / W_hh 跨块连接 ──
        # 这些掩码在训练中永久有效，防止学习打破拓扑约束

        # W_ih 掩码：每个脑区只接收 sensor_indices 指定的传感器
        self._w_ih_mask = torch.zeros(self.n_max, self.n_input, device=device)
        for b, region in enumerate(BRAIN_REGIONS):
            bs = self.block_start[b]
            bmax = self.block_max_sizes[b]
            sensor_ids = region["sensor_indices"]
            if sensor_ids:
                self._w_ih_mask[bs: bs + bmax, sensor_ids] = 1.0

        # W_ho 掩码：只有 output=True 的脑区连接到动作输出
        self._w_ho_mask = torch.zeros(self.n_output, self.n_max, device=device)
        for b, region in enumerate(BRAIN_REGIONS):
            if region.get("output", False):
                bs = self.block_start[b]
                bmax = self.block_max_sizes[b]
                self._w_ho_mask[:, bs: bs + bmax] = 1.0

        # W_hh 跨块掩码：只在 REGION_CONNECTIONS 定义的路径上允许跨块连接
        self._w_hh_cross_mask = torch.zeros(self.n_max, self.n_max, device=device)
        # 块内连接全部允许
        for b in range(NUM_BLOCKS):
            bs = self.block_start[b]
            bmax = self.block_max_sizes[b]
            self._w_hh_cross_mask[bs: bs + bmax, bs: bs + bmax] = 1.0
        # 定义路径的跨块连接
        for src_name, dst_name, _, _lr in REGION_CONNECTIONS:
            src_b = self._name_to_idx[src_name]
            dst_b = self._name_to_idx[dst_name]
            src_bs, src_bmax = self.block_start[src_b], self.block_max_sizes[src_b]
            dst_bs, dst_bmax = self.block_start[dst_b], self.block_max_sizes[dst_b]
            self._w_hh_cross_mask[dst_bs: dst_bs + dst_bmax, src_bs: src_bs + src_bmax] = 1.0

        # v19.1: 每条跨块连接路径的学习率缩放掩码
        # 块内连接 lr_scale = 1.0，跨块连接用 REGION_CONNECTIONS 定义的 lr_scale
        self._lr_scale_hh = torch.ones(self.n_max, self.n_max, device=device)
        for src_name, dst_name, _, lr_scale in REGION_CONNECTIONS:
            src_b = self._name_to_idx[src_name]
            dst_b = self._name_to_idx[dst_name]
            src_bs, src_bmax = self.block_start[src_b], self.block_max_sizes[src_b]
            dst_bs, dst_bmax = self.block_start[dst_b], self.block_max_sizes[dst_b]
            self._lr_scale_hh[dst_bs: dst_bs + dst_bmax, src_bs: src_bs + src_bmax] = lr_scale

        # ── 突触权重矩阵初始化（受拓扑掩码约束） ──
        self.W_ih = self._init_weights(self.n_max, self.n_input, INPUT_HIDDEN_DENSITY)
        self.W_ih *= self._w_ih_mask  # 拓扑约束

        self.W_hh = self._init_W_hh_topology()

        # v25: W_ho 使用 Xavier 初始化（允许负权重，量级远小于旧的 mean=0.5）
        self.W_ho = self._init_output_weights(self.n_output, self.n_max, HIDDEN_OUTPUT_DENSITY)
        self.W_ho *= self._w_ho_mask  # 拓扑约束

        # 未激活区域权重清零
        for b in range(NUM_BLOCKS):
            bs = self.block_start[b]
            bn = self.block_n_active[b]
            bmax = self.block_max_sizes[b]
            self.W_ih[bs + bn: bs + bmax] = 0.0
            self.W_hh[bs + bn: bs + bmax, :] = 0.0
            self.W_hh[:, bs + bn: bs + bmax] = 0.0
            self.W_ho[:, bs + bn: bs + bmax] = 0.0

        self.W_hh.fill_diagonal_(0.0)

        # ── Dale's Law: E/I 符号掩码 ──
        self.ei_mask = torch.ones(self.n_max, device=device)
        for b in range(NUM_BLOCKS):
            bs = self.block_start[b]
            bmax = self.block_max_sizes[b]
            n_inh = int(bmax * (1.0 - EXCITATORY_RATIO))
            self.ei_mask[bs + bmax - n_inh: bs + bmax] = -1.0
        self._update_effective_W_hh()

        # ── 神经元状态 ──
        self.v_hidden = torch.zeros(self.n_max, device=device)
        self.v_output = torch.zeros(self.n_output, device=device)
        self.spike_hidden = torch.zeros(self.n_max, device=device)
        self.spike_output = torch.zeros(self.n_output, device=device)

        # ── e-prop 资格迹 ──
        self.elig_ih = torch.zeros(self.n_max, self.n_input, device=device)
        self.elig_hh = torch.zeros(self.n_max, self.n_max, device=device)
        self.elig_ho = torch.zeros(self.n_output, self.n_max, device=device)
        self.trace_input = torch.zeros(self.n_input, device=device)
        self.trace_hidden = torch.zeros(self.n_max, device=device)

        # ── 奖励信号 ──
        self.reward_signal = 0.0

        # ── Distributional RPE ──
        self.quantile_baselines = torch.zeros(DIST_RPE_NUM_QUANTILES, device=device)
        self.quantile_taus = torch.tensor(DIST_RPE_TAUS, dtype=torch.float32, device=device)

        # ── BatchSpikeMemory ──
        # v19: 各块 max_size 可能不同，取最大值作为 batch 维度
        batch_max_size = max(self.block_max_sizes)
        self.batch_memory = BatchSpikeMemory(
            num_blocks=NUM_BLOCKS,
            block_max_size=batch_max_size,
            block_n_active=self.block_n_active,
            memory_dim=MEMORY_DIM,
            device=device,
            block_starts=self.block_start,  # v19: 变长块支持
        )
        self.memory = self.batch_memory
        self._last_memory_keys_batch: torch.Tensor = None

        # ── 输出层脉冲历史 ──
        self.output_spike_history = torch.zeros(SPIKE_HISTORY_WINDOW, self.n_output, device=device)
        self.history_ptr = 0

        # ── 突触稳态可塑性追踪 ──
        self.spike_count_epoch = torch.zeros(self.n_max, device=device)
        self.step_count_epoch = 0

        # ── v18: 自适应神经发生状态追踪 ──
        self._saturation_history: list[deque] = [
            deque(maxlen=SATURATION_HISTORY_LEN) for _ in range(NUM_BLOCKS)
        ]
        self._surprise_history: list[deque] = [
            deque(maxlen=SURPRISE_HISTORY_LEN) for _ in range(NUM_BLOCKS)
        ]
        self._pre_growth_efficiency: list[float] = [0.0] * NUM_BLOCKS
        self._post_growth_episodes: list[int] = [GROWTH_MAX_COOLDOWN] * NUM_BLOCKS
        self._growth_integrated: list[bool] = [True] * NUM_BLOCKS
        self._recent_food_efficiency: float = 0.0

        # v19: 每块独立权重变化追踪（替代全局 _weight_change_history）
        self._weight_change_history_per_block: list[deque] = [
            deque(maxlen=PRUNE_STABILITY_WINDOW) for _ in range(NUM_BLOCKS)
        ]
        # 向后兼容（全局总量仍可查）
        self._weight_change_history: deque = deque(maxlen=PRUNE_STABILITY_WINDOW)

        self.total_neurons_born = 0
        self.total_neurons_pruned = 0
        self.episode_count = 0
        self.t = 0

        # ── 性能优化：预分配 GPU 缓冲区 ──
        self._gpu_input_sum = torch.zeros(1, device=device)
        self._gpu_hidden_sum = torch.zeros(1, device=device)
        self._gpu_output_sum = torch.zeros(1, device=device)
        self._I_hidden_buf = torch.zeros(self.n_max, device=device)
        self._modulated_buf = torch.zeros(self.n_max, device=device)
        self._gumbel_pool = self._generate_gumbel_pool()
        self._gumbel_ptr = 0

        # v20.1: 批量 k-WTA 预计算索引
        self._build_batch_kwta_indices()

        # ── 表征饱和度监控 ──
        self._pattern_buffer = torch.zeros(SATURATION_WINDOW, self.n_max, device=device)
        self._pattern_ptr = 0
        self._pattern_count = 0
        self.block_representation_saturation: list[float] = [0.0] * NUM_BLOCKS
        self.representation_saturation = 0.0

    def _init_weights(self, n_post: int, n_pre: int, density: float) -> torch.Tensor:
        """按指定稀疏密度初始化突触权重"""
        weights = torch.randn(n_post, n_pre, device=self.device) * INITIAL_WEIGHT_STD
        weights += INITIAL_WEIGHT_MEAN
        mask = torch.rand(n_post, n_pre, device=self.device) < density
        weights = weights * mask.float()
        weights = weights.abs()
        return weights

    def _init_output_weights(self, n_post: int, n_pre: int, density: float) -> torch.Tensor:
        """v25: Xavier 初始化输出层权重（允许正负，量级远小于 _init_weights）

        根因修复：旧初始化 mean=0.5 + abs() 导致 v_output = 169（threshold=0.6 的 282x），
        32/32 输出神经元全部饱和放电。Xavier 初始化量级 ≈ sqrt(6/(fan_in+fan_out)) × scale，
        使 v_output 在合理范围内（~threshold 附近），恢复输出层判别力。

        允许负权重：Cloze 任务中"某个隐藏模式应抑制某个输出维度"是合理的，
        强制非负会丢失一半信息空间。
        """
        fan_in = int(n_pre * density)  # 有效连入数
        fan_out = n_post
        xavier_scale = (6.0 / (fan_in + fan_out)) ** 0.5
        weights = torch.randn(n_post, n_pre, device=self.device) * xavier_scale * OUTPUT_WEIGHT_SCALE
        mask = torch.rand(n_post, n_pre, device=self.device) < density
        weights = weights * mask.float()
        # 不取 abs()——允许正负权重
        return weights

    def _init_W_hh_topology(self) -> torch.Tensor:
        """v19: 按脑区拓扑初始化 W_hh

        块内：INTRA_BLOCK_DENSITY 密度的局部回路
        跨块：只在 REGION_CONNECTIONS 定义的路径上初始化，密度由连接定义
        未定义路径：永久为零（由 _w_hh_cross_mask 保护）
        """
        W = torch.zeros(self.n_max, self.n_max, device=self.device)

        # 块内连接（各脑区独立的局部回路）
        for b in range(NUM_BLOCKS):
            bs = self.block_start[b]
            bmax = self.block_max_sizes[b]
            intra = self._init_weights(bmax, bmax, INTRA_BLOCK_DENSITY)
            W[bs: bs + bmax, bs: bs + bmax] = intra

        # 跨块连接（只在定义路径上）
        for src_name, dst_name, density, _ in REGION_CONNECTIONS:
            src_b = self._name_to_idx[src_name]
            dst_b = self._name_to_idx[dst_name]
            src_bs = self.block_start[src_b]
            src_bmax = self.block_max_sizes[src_b]
            dst_bs = self.block_start[dst_b]
            dst_bmax = self.block_max_sizes[dst_b]
            cross = self._init_weights(dst_bmax, src_bmax, density)
            W[dst_bs: dst_bs + dst_bmax, src_bs: src_bs + src_bmax] = cross

        return W

    @property
    def n_active(self) -> int:
        """v16: 所有块活跃神经元总数（只读属性，由 block_n_active 派生）"""
        return sum(self.block_n_active)

    def _generate_gumbel_pool(self) -> torch.Tensor:
        """预生成 Gumbel 噪声池（性能优化 v3）

        避免每子步调用 torch.rand + log + log（3 次 kernel launch）。
        预分配最大维度 n_max，运行时取 [:n_active] 切片。
        """
        uniform = torch.rand(
            _GUMBEL_POOL_SIZE, self.n_max, device=self.device
        ).clamp_(min=1e-8)
        return -torch.log(-torch.log(uniform))

    def _build_batch_kwta_indices(self) -> None:
        """v20.1: 预计算批量 k-WTA 所需的 gather/scatter 索引张量

        将 6 个脑区的 k-WTA 合并为单次 padded batch topk，
        消除 _kwta_block_jit 中的 Python for 循环。
        基准测试：0.335ms vs JIT 0.399ms (1.19x)。
        """
        max_block_size = max(self.block_max_sizes)
        num_blocks = self.num_blocks
        device = self.device

        # gather 索引：从 flat 数组取每块数据
        gather = torch.zeros(num_blocks, max_block_size, dtype=torch.long, device=device)
        active_mask = torch.zeros(num_blocks, max_block_size, device=device)
        for b in range(num_blocks):
            bs = self.block_start[b]
            bn = self.block_n_active[b]
            for i in range(bn):
                gather[b, i] = bs + i
            active_mask[b, :bn] = 1.0

        self._kwta_gather_idx = gather
        self._kwta_active_mask = active_mask
        self._kwta_max_block_size = max_block_size

        # scatter 索引：将块结果写回 flat
        scatter_flat = []
        scatter_block = []
        scatter_offset = []
        for b in range(num_blocks):
            bs = self.block_start[b]
            bn = self.block_n_active[b]
            for i in range(bn):
                scatter_flat.append(bs + i)
                scatter_block.append(b)
                scatter_offset.append(i)
        if scatter_flat:
            self._kwta_scatter_flat = torch.tensor(scatter_flat, dtype=torch.long, device=device)
            self._kwta_scatter_block = torch.tensor(scatter_block, dtype=torch.long, device=device)
            self._kwta_scatter_offset = torch.tensor(scatter_offset, dtype=torch.long, device=device)
        else:
            self._kwta_scatter_flat = torch.zeros(0, dtype=torch.long, device=device)
            self._kwta_scatter_block = torch.zeros(0, dtype=torch.long, device=device)
            self._kwta_scatter_offset = torch.zeros(0, dtype=torch.long, device=device)

    def _batch_kwta(self, raw_spikes: torch.Tensor, v_hidden: torch.Tensor,
                    gumbel_noise: torch.Tensor, block_k_list: list[int]) -> torch.Tensor:
        """v20.1: 向量化批量 k-WTA（单次 padded batch topk 替代每块循环）

        数学等价于 _kwta_block_jit，但使用预计算索引 + 单次 topk。
        """
        nb = self.num_blocks
        mbs = self._kwta_max_block_size
        max_k = max(block_k_list)
        k_tensor = torch.tensor(block_k_list, dtype=torch.long, device=self.device)

        # Gather 到 (num_blocks, max_block_size)
        flat_idx = self._kwta_gather_idx.reshape(-1)
        v_blocks = v_hidden[flat_idx].reshape(nb, mbs) * self._kwta_active_mask
        s_blocks = raw_spikes[flat_idx].reshape(nb, mbs) * self._kwta_active_mask
        g_blocks = gumbel_noise[flat_idx].reshape(nb, mbs) * self._kwta_active_mask

        noisy = v_blocks + KWTA_TEMPERATURE * g_blocks
        # inactive 位置设为 -inf 防止被选中
        noisy = noisy + (1.0 - self._kwta_active_mask) * (-1e9)

        # 批量 topk
        _, top_indices = torch.topk(noisy, k=max_k, dim=1)

        # 用 arange 广播构建每块前 k[b] 个的有效掩码
        range_idx = torch.arange(max_k, device=self.device).unsqueeze(0)
        valid_top = (range_idx < k_tensor.unsqueeze(1)).float()

        block_mask = torch.zeros(nb, mbs, device=self.device)
        block_mask.scatter_(1, top_indices, valid_top)

        selected = s_blocks * block_mask

        # Scatter 回 flat
        result = torch.zeros_like(raw_spikes)
        if self._kwta_scatter_flat.numel() > 0:
            values = selected[self._kwta_scatter_block, self._kwta_scatter_offset]
            result.scatter_(0, self._kwta_scatter_flat, values)
        return result

    def step(self, sensor_readings: torch.Tensor) -> tuple:
        """执行一个完整的感知→记忆→决策周期

        v16: 按块独立 k-WTA 和 Memory。
        JIT 核心子步仍处理全局 W_hh（包含块对角 + 稀疏跨块）。
        k-WTA 和 Memory 按块独立执行。

        Returns:
            (action, stats_dict)
        """
        if isinstance(sensor_readings, np.ndarray):
            sensor_readings = torch.from_numpy(
                sensor_readings.astype(np.float32)
            ).to(self.device)

        # 预计算 warmup_ratio（Memory 调制升温保护）
        action_steps_so_far = self.t / SNN_STEPS_PER_ACTION
        warmup_target = MEMORY_WARMUP_STEPS * 50
        warmup_ratio = min(1.0, action_steps_so_far / max(1, warmup_target))
        inv_warmup = 1.0 - warmup_ratio

        # 批量生成输入脉冲（1 次 bernoulli）
        spike_prob = (1.0 - sensor_readings).clamp(0.0, 1.0)
        input_spikes_batch = torch.bernoulli(
            spike_prob.unsqueeze(0).expand(SNN_STEPS_PER_ACTION, -1)
        )

        # 统计累加
        total_input = torch.zeros(1, device=self.device)
        total_hidden = torch.zeros(1, device=self.device)
        total_output = torch.zeros(1, device=self.device)

        # v19.1: 每块独立 kwta_ratio（不同脑区不同稀疏性）
        n_total = self.n_max
        block_k_list: list[int] = [
            min(
                max(1, int(BRAIN_REGIONS[b].get("kwta_ratio", 0.2) * self.block_n_active[b])),
                self.block_n_active[b],
            )
            for b in range(self.num_blocks)
        ]

        for i in range(SNN_STEPS_PER_ACTION):
            # 1. LIF 膜电位更新（v20.1: 使用 torch.compile 或 JIT）
            v_h, raw_spikes, in_sum = _lif_fn(
                input_spikes_batch[i],
                self.W_ih, self._effective_W_hh_active,
                self.v_hidden, self.spike_hidden,
                n_total, LIF_BETA, LIF_THRESHOLD,
            )
            self.v_hidden[:n_total] = v_h

            # 2. 批量 k-WTA 稀疏化（v20.1: 向量化单次 padded topk）
            self.spike_hidden[:n_total] = raw_spikes
            gumbel_noise = self._gumbel_pool[self._gumbel_ptr]
            self._gumbel_ptr = (self._gumbel_ptr + 1) % _GUMBEL_POOL_SIZE
            sparse_spikes = self._batch_kwta(
                self.spike_hidden, self.v_hidden, gumbel_noise, block_k_list
            )
            self.spike_hidden[:] = sparse_spikes
            self.spike_count_epoch += sparse_spikes

            # 3. Memory 调制（用于输出层驱动，不影响资格迹）
            memory_keys, self._modulated_buf = self.batch_memory.batch_forward(
                sparse_spikes, warmup_ratio
            )
            self._last_memory_keys_batch = memory_keys.detach()

            total_hidden += sparse_spikes.sum()

            # 4. 输出层（使用 Memory 调制后的 modulated 向量驱动）
            I_output = torch.mv(self.W_ho, self._modulated_buf)
            self.v_output = LIF_BETA * self.v_output + (1.0 - LIF_BETA) * I_output
            self.spike_output = (self.v_output >= LIF_THRESHOLD).float()
            self.v_output = self.v_output - self.spike_output * LIF_THRESHOLD

            # 5. e-prop 资格迹更新（v20.1: 使用 torch.compile 或 JIT）
            (
                self.elig_ih, self.elig_hh, self.elig_ho,
                self.trace_input, self.trace_hidden,
            ) = _elig_fn(
                sparse_spikes, input_spikes_batch[i], self.spike_output,
                self.trace_input, self.trace_hidden,
                self.elig_ih, self.elig_hh, self.elig_ho,
                _P2_ELIGIBILITY_DECAY,  # v21.2: Phase2 专用 0.96（4层拓扑防噪声）
                self._w_hh_cross_mask,
                self._w_ih_mask,
            )

            # 6. 记录输出脉冲历史
            self.output_spike_history[self.history_ptr % SPIKE_HISTORY_WINDOW] = self.spike_output
            self.history_ptr += 1

            total_input += in_sum
            total_output += self.spike_output.sum()

            self.t += 1

        # 记录当前脉冲模式（用于饱和度计算）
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

        # ── v20: 统计（单次 GPU→CPU 同步） ──
        n_active_now = self.n_active
        # 将所有标量统计合并成一个张量，一次 .cpu() 传输
        surprise_emas = self.batch_memory.surprise_emas  # (num_blocks,)
        stat_scalars = torch.cat([
            torch.stack([
                (total_input / (self.n_input * SNN_STEPS_PER_ACTION)).squeeze(),
                (total_hidden / max(1, n_active_now * SNN_STEPS_PER_ACTION)).squeeze(),
                (total_output / (self.n_output * SNN_STEPS_PER_ACTION)).squeeze(),
                self.v_hidden.mean(),
                self.v_hidden.max(),
                surprise_emas.mean(),
            ]),
            surprise_emas,  # 附加 block surprises
            spike_counts.detach().float(),  # 附加 output spike counts
            self.v_output.detach(),  # 附加 v_output
        ])
        sc = stat_scalars.cpu().numpy()
        # 解析一次性传输的结果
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
        }

        return action, stats

    def apply_reward(self, reward: float) -> float:
        """应用奖惩信号 — Distributional RPE + 记忆惊讶调制

        Phase 2 升级（替代旧标量 RPE）：
          1. 5 个分位数独立计算 RPE（Dabney 2020 Nature）
          2. 不对称损失函数：τ 控制乐观/悲观偏差
          3. 聚合后的异质调节信号驱动 e-prop 权重更新
          4. SpikeMemory 学习 key → reward_value 映射
          5. 记忆惊讶度放大学习信号（不熟悉情境学更多）

        大脑原理（Dabney 2020）：
          VTA 的多巴胺神经元不是编码单一标量 RPE，
          而是不同神经元编码奖励分布的不同分位数。
          乐观神经元（τ=0.9）对正RPE反应强；
          悲观神经元（τ=0.1）对负RPE反应强。
          这让学习信号更稳定：极端奖励事件被分散编码，
          不会产生单一巨大信号导致权重震荡。

        Args:
            reward: 即时奖惩信号

        Returns:
            权重变化的 L2 范数
        """
        # ── Step 1: Distributional RPE ──
        # 每个分位数独立计算奖励预测误差
        rpes = reward - self.quantile_baselines  # [5]

        # 不对称损失（Dabney 2020 核心机制）：
        # τ=0.1 → 对负RPE反应强（悲观神经元，关注最坏情况）
        # τ=0.9 → 对正RPE反应强（乐观神经元，关注最好情况）
        asymmetric_rpes = torch.where(
            rpes >= 0,
            self.quantile_taus * rpes,           # 正RPE × τ
            (1.0 - self.quantile_taus) * rpes,   # 负RPE × (1-τ)
        )

        # 更新各分位数基线（独立追踪）
        self.quantile_baselines = (
            DIST_RPE_BASELINE_DECAY * self.quantile_baselines +
            (1.0 - DIST_RPE_BASELINE_DECAY) * reward
        )

        # 聚合：所有分位数 RPE 的均值作为调节信号
        dist_rpe = asymmetric_rpes.mean().item()

        # 平滑 RPE 信号（时间积分）
        self.reward_signal = REWARD_DECAY * self.reward_signal + (
            1.0 - REWARD_DECAY
        ) * dist_rpe

        # ── Step 2: Memory 在线学习 ──
        if self._last_memory_keys_batch is not None:
            self.batch_memory.batch_learn(self._last_memory_keys_batch, reward)

        # ── Step 3: 全局 RPE modulator（基础学习信号）──
        # v19: 惊讶度调制仍用全局 max surprise（用于总体学习强度缩放）
        # v20: 保持在 GPU 上计算 modulator，减少 .item() 同步
        max_surprise_t = self.batch_memory.surprise_emas.max()
        clamped_surprise = torch.clamp(max_surprise_t, max=SURPRISE_FACTOR_MAX - 1.0)
        global_surprise_factor = 1.0 + clamped_surprise.item()
        modulator = self.reward_signal * global_surprise_factor * NEUROMODULATOR_SCALE

        # v19.1: 按路径缩放 W_hh 资格迹（反馈连接学习更慢）
        scaled_elig_hh = self.elig_hh * self._lr_scale_hh

        # v20.1: torch.compile/JIT 融合的权重更新
        (
            self.W_ih, self.W_hh, self.W_ho,
            self._effective_W_hh_active, total_change,
        ) = _weight_fn(
            modulator,
            EPROP_LEARNING_RATE,
            WEIGHT_UPDATE_CLIP,
            WEIGHT_L2_REGULARIZATION,
            OUTPUT_WEIGHT_CLAMP,
            self.elig_ih, scaled_elig_hh, self.elig_ho,
            self.W_ih, self.W_hh, self.W_ho,
            self.ei_mask,
            self.n_max,
        )

        # v19: 强制执行拓扑掩码（防止 JIT 权重更新打破拓扑约束）
        # 学习可能在被掩码阻止的位置产生微小权重，必须重新清零
        self.W_ih *= self._w_ih_mask
        self.W_hh *= self._w_hh_cross_mask
        self.W_ho *= self._w_ho_mask
        self._effective_W_hh_active = self.W_hh * self.ei_mask.unsqueeze(1)

        # v20 性能优化：批量计算每块权重变化，一次 .cpu() 同步
        # 替代逐块 .item() 的 6 次 GPU→CPU 同步
        block_changes = torch.zeros(self.num_blocks, device=self.device)
        for b in range(self.num_blocks):
            bs = self.block_start[b]
            bn = self.block_n_active[b]
            if bn > 0:
                block_changes[b] = (
                    self.W_ih[bs: bs + bn].abs().sum() +
                    self.W_hh[bs: bs + bn, :].abs().sum()
                ) / bn
        # 一次 GPU→CPU 传输：total_change + 各块 block_changes
        all_changes = torch.cat([total_change.unsqueeze(0), block_changes]).cpu().numpy()
        total_val = float(all_changes[0])
        self._weight_change_history.append(total_val)
        for b in range(self.num_blocks):
            self._weight_change_history_per_block[b].append(float(all_changes[1 + b]))

        return total_val

    def apply_homeostasis(self) -> dict:
        """v16: 按块独立突触稳态可塑性（Synaptic Scaling）"""
        if self.step_count_epoch == 0:
            return {"homeostasis_applied": False}

        total_boosted = 0
        total_suppressed = 0
        rate_list = []
        for b in range(self.num_blocks):
            bs = self.block_start[b]
            bn = self.block_n_active[b]
            if bn == 0:
                continue
            actual_rate = self.spike_count_epoch[bs: bs + bn] / self.step_count_epoch
            ratio = TARGET_SPIKE_RATE / actual_rate.clamp(min=1e-6)
            ratio = ratio.clamp(min=HOMEOSTASIS_SCALE_MIN, max=HOMEOSTASIS_SCALE_MAX)
            scale = 1.0 + HOMEOSTASIS_RATE * (ratio - 1.0)
            self.W_ih[bs: bs + bn] *= scale.unsqueeze(1)
            self.W_ih.clamp_(min=0.0)
            rate_list.append(actual_rate.mean().item())
            total_boosted += int((scale > 1.001).sum().item())
            total_suppressed += int((scale < 0.999).sum().item())

        return {
            "homeostasis_applied": True,
            "mean_actual_rate": float(np.mean(rate_list)) if rate_list else 0.0,
            "mean_scale": 1.0,
            "n_boosted": total_boosted,
            "n_suppressed": total_suppressed,
        }

    def reset_state(self, food_efficiency: float = 0.0) -> None:
        """Reset neuron state (preserve weights, batch_memory, growth state)

        v18: 接收上一轮的食物效率用于自适应冷却期判断。
        每块的 growth integration 状态基于生长后性能恢复来更新。

        Args:
            food_efficiency: 上一轮的食物效率 (food_eaten / survival_time)，
                             由外部 (experiment_compare.py) 传入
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
        self._last_memory_keys_batch = None

        # v17: BatchSpikeMemory reset（preserve surprise_emas）
        self.batch_memory.reset()

        self.spike_count_epoch.zero_()
        self.step_count_epoch = 0

        # episode tracking
        self.episode_count += 1
        self._recent_food_efficiency = food_efficiency

        # 回合结束时计算表征饱和度（按块）
        self._compute_saturation()

        # v18: 更新自适应统计历史
        for b in range(self.num_blocks):
            self._saturation_history[b].append(self.block_representation_saturation[b])
            self._surprise_history[b].append(self.batch_memory.surprise_emas[b].item())

        # v18: 更新生长后整合追踪
        # 大脑原理：新生神经元整合完成 = 网络性能恢复到生长前水平
        for b in range(self.num_blocks):
            if not self._growth_integrated[b]:
                self._post_growth_episodes[b] += 1
                # 检查是否已过最短冷却期
                if self._post_growth_episodes[b] >= GROWTH_MIN_COOLDOWN:
                    # 检查性能恢复：当前效率 >= 生长前效率 × 恢复比例
                    pre_eff = self._pre_growth_efficiency[b]
                    if pre_eff < 1e-8:
                        # 生长前效率接近零 → 无法用比例判断 → 用绝对冷却期
                        if self._post_growth_episodes[b] >= GROWTH_RECOVERY_WINDOW:
                            self._growth_integrated[b] = True
                    elif food_efficiency >= pre_eff * GROWTH_RECOVERY_RATIO:
                        self._growth_integrated[b] = True
                # 安全阀：超过最长冷却期强制标记为已整合
                if self._post_growth_episodes[b] >= GROWTH_MAX_COOLDOWN:
                    self._growth_integrated[b] = True

    def get_weights_snapshot(self) -> dict:
        """v7: only return active portion"""
        n = self.n_active
        return {
            "W_ih": self.W_ih[:n].detach().cpu().clone(),
            "W_hh": self.W_hh[:n, :n].detach().cpu().clone(),
            "W_ho": self.W_ho[:, :n].detach().cpu().clone(),
        }

    def get_weight_stats(self) -> dict:
        """v7: only stats on active portion"""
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
        stats.update(_stats(self.W_hh[:n, :n], "W_hh"))
        stats.update(_stats(self.W_ho[:, :n], "W_ho"))
        return stats

    def _update_effective_W_hh(self) -> None:
        """计算 Dale's Law 有效 W_hh 缓存（含拓扑掩码保护）"""
        self.W_hh *= self._w_hh_cross_mask  # v19: 强制拓扑
        self._effective_W_hh_active = self.W_hh * self.ei_mask.unsqueeze(1)

    def grow_neurons(self, n_new: int = NEURONS_PER_GROWTH, block_idx: int = -1) -> int:
        """v18: 按块独立神经发生（Neurogenesis）

        在指定块（或所有自适应判定需要生长的块）中激活新神经元。
        新神经元在块的固定槽位内激活（[bs+bn, bs+bn+n_new]），
        块内高密度连接 + 稀疏跨块连接。

        v18 改进：
          - 块选择使用 _should_grow_block()（自适应百分位/z-score），替代旧固定阈值
          - 生长后记录当前效率和重置整合状态，用于自适应冷却期

        Args:
            n_new:     每个触发块激活的新神经元数
            block_idx: 指定块索引（-1 = 对所有应生长块执行）

        Returns:
            实际增加的神经元总数
        """
        total_grown = 0
        blocks_to_grow = (
            [block_idx] if block_idx >= 0
            else [b for b in range(self.num_blocks) if self._should_grow_block(b)]
        )

        for b in blocks_to_grow:
            bs = self.block_start[b]
            bn = self.block_n_active[b]
            bmax = self.block_max_sizes[b]  # v19: 每块独立 max
            available = bmax - bn
            actual_new = min(n_new, available)
            if actual_new <= 0:
                continue

            new_bn = bn + actual_new
            region = BRAIN_REGIONS[b]

            # W_ih: 只连接该脑区负责的传感器
            sensor_ids = region["sensor_indices"]
            new_ih = torch.zeros(actual_new, self.n_input, device=self.device)
            if sensor_ids:
                n_sensors = len(sensor_ids)
                vals = (torch.randn(actual_new, n_sensors, device=self.device)
                        * INITIAL_WEIGHT_STD * 0.5 + INITIAL_WEIGHT_MEAN * 0.5).abs()
                mask_s = torch.rand(actual_new, n_sensors, device=self.device) < INPUT_HIDDEN_DENSITY
                new_ih[:, sensor_ids] = vals * mask_s.float()
            self.W_ih[bs + bn: bs + new_bn] = new_ih

            # 块内 W_hh：新 rows 接收本块现有神经元
            new_hh_row = torch.randn(actual_new, new_bn, device=self.device) * INITIAL_WEIGHT_STD * 0.3
            mask_hh_row = torch.rand(actual_new, new_bn, device=self.device) < INTRA_BLOCK_DENSITY
            self.W_hh[bs + bn: bs + new_bn, bs: bs + new_bn] = (new_hh_row * mask_hh_row.float()).abs()

            # 块内 W_hh：新 cols 向现有神经元输出
            new_hh_col = torch.randn(bn, actual_new, device=self.device) * INITIAL_WEIGHT_STD * 0.3
            mask_hh_col = torch.rand(bn, actual_new, device=self.device) < INTRA_BLOCK_DENSITY
            self.W_hh[bs: bs + bn, bs + bn: bs + new_bn] = (new_hh_col * mask_hh_col.float()).abs()

            # v19: 跨块连接只在 REGION_CONNECTIONS 定义的路径上创建
            region_name = region["name"]
            for src_name, dst_name, density, _ in REGION_CONNECTIONS:
                if src_name == region_name:
                    # 本块是源，向目标块输出
                    dst_b = self._name_to_idx[dst_name]
                    obs, obn = self.block_start[dst_b], self.block_n_active[dst_b]
                    if obn == 0:
                        continue
                    c_out = torch.randn(obn, actual_new, device=self.device) * INITIAL_WEIGHT_STD * 0.2
                    m_out = torch.rand(obn, actual_new, device=self.device) < density
                    self.W_hh[obs: obs + obn, bs + bn: bs + new_bn] = (c_out * m_out.float()).abs()
                elif dst_name == region_name:
                    # 本块是目标，接收源块输入
                    src_b = self._name_to_idx[src_name]
                    obs, obn = self.block_start[src_b], self.block_n_active[src_b]
                    if obn == 0:
                        continue
                    c_in = torch.randn(actual_new, obn, device=self.device) * INITIAL_WEIGHT_STD * 0.2
                    m_in = torch.rand(actual_new, obn, device=self.device) < density
                    self.W_hh[bs + bn: bs + new_bn, obs: obs + obn] = (c_in * m_in.float()).abs()

            # W_ho: 只有 output=True 的脑区连接输出
            if region.get("output", False):
                new_ho = torch.randn(self.n_output, actual_new, device=self.device) * INITIAL_WEIGHT_STD * 0.3
                mask_ho = torch.rand(self.n_output, actual_new, device=self.device) < HIDDEN_OUTPUT_DENSITY
                self.W_ho[:, bs + bn: bs + new_bn] = (new_ho * mask_ho.float()).abs()

            self.W_hh.fill_diagonal_(0.0)

            self.block_n_active[b] = new_bn
            self.batch_memory.grow_to(b, new_bn)
            total_grown += actual_new

            self._pre_growth_efficiency[b] = self._recent_food_efficiency
            self._post_growth_episodes[b] = 0
            self._growth_integrated[b] = False

        if total_grown > 0:
            self.total_neurons_born += total_grown
            self.n_hidden = self.n_active
            self._update_effective_W_hh()
            # v20.1: 重建批量 k-WTA 索引
            self._build_batch_kwta_indices()

        return total_grown

    def prune_neurons(self) -> int:
        """v16: 按块独立神经元修剪（Synaptic Pruning）

        术语内对弱连接神经元进行紧凑重排。
        块间连接版本也同时更新。

        Returns:
            全部块修剪的神经元总数
        """
        total_pruned = 0

        for b in range(self.num_blocks):
            bs = self.block_start[b]
            bn = self.block_n_active[b]
            if bn <= PRUNE_MIN_NEURONS:
                continue

            # 块内赋入强度
            incoming = (self.W_ih[bs: bs + bn].abs().sum(dim=1) +
                        self.W_hh[bs: bs + bn, bs: bs + bn].abs().sum(dim=1))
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

            keep_mask = ~weak_mask
            keep_local = torch.where(keep_mask)[0]  # 块内相对索引
            keep_global = bs + keep_local          # 全局索引
            new_bn = keep_local.shape[0]

            # 块内权重重排（W_ih）
            self.W_ih[bs: bs + new_bn] = self.W_ih[keep_global]
            self.W_ih[bs + new_bn: bs + bn] = 0.0

            # W_hh 块内重排
            temp_blk = self.W_hh[keep_global][:, keep_global].clone()
            self.W_hh[bs: bs + bn, bs: bs + bn] = 0.0
            self.W_hh[bs: bs + new_bn, bs: bs + new_bn] = temp_blk
            self.W_hh[bs + new_bn: bs + bn, :] = 0.0
            self.W_hh[:, bs + new_bn: bs + bn] = 0.0

            # 跨块连接
            for other_b in range(self.num_blocks):
                if other_b == b:
                    continue
                obs = self.block_start[other_b]
                obn = self.block_n_active[other_b]
                # 其他块发射到本块的列重排
                self.W_hh[bs: bs + new_bn, obs: obs + obn] = self.W_hh[keep_global, :][:, obs: obs + obn]
                self.W_hh[bs + new_bn: bs + bn, obs: obs + obn] = 0.0
                # 本块发射到其他块的行重排
                self.W_hh[obs: obs + obn, bs: bs + new_bn] = self.W_hh[obs: obs + obn, :][:, keep_global]
                self.W_hh[obs: obs + obn, bs + new_bn: bs + bn] = 0.0

            # W_ho 列重排
            self.W_ho[:, bs: bs + new_bn] = self.W_ho[:, keep_global]
            self.W_ho[:, bs + new_bn: bs + bn] = 0.0

            # 状态张量重排
            def _rearrange(t, axis):
                if axis == 0:
                    t[bs: bs + new_bn] = t[keep_global]
                    t[bs + new_bn: bs + bn] = 0.0
                else:
                    t[:, bs: bs + new_bn] = t[:, keep_global]
                    t[:, bs + new_bn: bs + bn] = 0.0

            _rearrange(self.v_hidden, 0)
            _rearrange(self.spike_hidden, 0)
            _rearrange(self.trace_hidden, 0)
            _rearrange(self.spike_count_epoch, 0)
            _rearrange(self.elig_ih, 0)

            # elig_hh 块内重排
            temp_eq = self.elig_hh[keep_global][:, keep_global].clone()
            self.elig_hh[bs: bs + bn, bs: bs + bn] = 0.0
            self.elig_hh[bs: bs + new_bn, bs: bs + new_bn] = temp_eq
            # elig_hh 跨块
            for other_b in range(self.num_blocks):
                if other_b == b:
                    continue
                obs = self.block_start[other_b]
                obn = self.block_n_active[other_b]
                self.elig_hh[bs: bs + new_bn, obs: obs + obn] = self.elig_hh[keep_global, :][:, obs: obs + obn]
                self.elig_hh[bs + new_bn: bs + bn, obs: obs + obn] = 0.0
                self.elig_hh[obs: obs + obn, bs: bs + new_bn] = self.elig_hh[obs: obs + obn, :][:, keep_global]
                self.elig_hh[obs: obs + obn, bs + new_bn: bs + bn] = 0.0

            self.elig_ho[:, bs: bs + new_bn] = self.elig_ho[:, keep_global]
            self.elig_ho[:, bs + new_bn: bs + bn] = 0.0

            self.W_hh.fill_diagonal_(0.0)

            self.block_n_active[b] = new_bn
            self.batch_memory.grow_to(b, new_bn)
            total_pruned += n_weak

        if total_pruned > 0:
            self.total_neurons_pruned += total_pruned
            self.n_hidden = self.n_active
            self._update_effective_W_hh()
            # v20.1: 重建批量 k-WTA 索引
            self._build_batch_kwta_indices()

        return total_pruned

    def _compute_saturation(self) -> None:
        """v18: 按块计算表征饱和度，取均值作为全局值

        采样参数基于 SATURATION_WINDOW 的比例计算，不使用硬编码数字。
        最小有效数据量 = 窗口大小的 20%（需积累足够模式后才有统计意义）。
        采样对数量 = 窗口大小的 40%（在精度和计算量之间平衡）。
        """
        # 最小有效模式数：窗口大小的 20%（自适应于窗口设置）
        min_patterns = max(2, SATURATION_WINDOW // 5)
        if self._pattern_count < min_patterns:
            for b in range(self.num_blocks):
                self.block_representation_saturation[b] = 0.0
            self.representation_saturation = 0.0
            return

        count = self._pattern_count
        # 采样对数量：窗口大小的 40%（自适应于窗口设置）
        n_samples = min(count, max(5, SATURATION_WINDOW * 2 // 5))
        idx1 = torch.randint(0, count, (n_samples,), device=self.device)
        idx2 = torch.randint(0, count, (n_samples,), device=self.device)
        idx2 = torch.where(idx1 == idx2, (idx2 + 1) % count, idx2)

        block_sats = []
        for b in range(self.num_blocks):
            bs = self.block_start[b]
            bn = self.block_n_active[b]
            if bn == 0:
                block_sats.append(0.0)
                continue
            patterns = self._pattern_buffer[:count, bs: bs + bn]
            norms = patterns.norm(dim=1, keepdim=True).clamp(min=1e-8)
            normalized = patterns / norms
            cosines = (normalized[idx1] * normalized[idx2]).sum(dim=1)
            sat = cosines.mean().item()
            self.block_representation_saturation[b] = sat
            block_sats.append(sat)

        self.representation_saturation = float(np.mean(block_sats))

    def _should_grow_block(self, b: int) -> bool:
        """v18: 单块自适应生长判断（核心方法）

        触发条件（两个信号取 OR，任一满足 + 冷却完成即触发）：
          1. 编码饱和度异常高：当前值 > 历史第 SATURATION_PERCENTILE 百分位
          2. 惊讶度异常高：当前值 > 历史均值 + SURPRISE_ZSCORE_THRESHOLD × σ

        冷却条件（自适应，非固定间隔）：
          生长后性能已恢复（_growth_integrated[b] = True）

        大脑原理：
          DG 区神经发生速率受环境压力和学习需求共同驱动。
          "新信息太多记不住"（高饱和度）或"遇到全新状况"（高惊讶）→ 需要更多神经元。
          新神经元整合完成才允许下一波发生（Ge et al., 2006 Nature）。

        Args:
            b: 块索引

        Returns:
            该块是否应触发神经发生
        """
        if self.block_n_active[b] >= self.block_max_sizes[b]:
            return False

        # 冷却条件：新神经元是否已整合
        if not self._growth_integrated[b]:
            return False

        # 信号 1：编码饱和度异常高（自适应百分位阈值）
        sat = self.block_representation_saturation[b]
        sat_history = self._saturation_history[b]
        sat_triggered = False
        if len(sat_history) >= 10:
            # 从历史分布自适应推导阈值
            sorted_hist = sorted(sat_history)
            percentile_idx = int(len(sorted_hist) * SATURATION_PERCENTILE / 100.0)
            percentile_idx = min(percentile_idx, len(sorted_hist) - 1)
            adaptive_sat_threshold = sorted_hist[percentile_idx]
            sat_triggered = sat > adaptive_sat_threshold
        else:
            # 历史不足时使用保守触发：饱和度接近 1.0（几乎完全冗余）
            sat_triggered = sat > 0.95

        # 信号 2：惊讶度异常高（自适应 z-score 检测）
        surprise = self.batch_memory.surprise_emas[b].item()
        surprise_history = self._surprise_history[b]
        surprise_triggered = False
        if len(surprise_history) >= 10:
            # 从历史统计自适应推导阈值
            hist_list = list(surprise_history)
            mean_s = sum(hist_list) / len(hist_list)
            var_s = sum((x - mean_s) ** 2 for x in hist_list) / len(hist_list)
            std_s = var_s ** 0.5
            if std_s > 1e-8:
                z_score = (surprise - mean_s) / std_s
                surprise_triggered = z_score > SURPRISE_ZSCORE_THRESHOLD
        else:
            # 历史不足时保守触发
            surprise_triggered = surprise > 1.0

        return sat_triggered or surprise_triggered

    def should_grow(self) -> bool:
        """v18: 任一块需要生长则返回 True（委托给 _should_grow_block）"""
        return any(self._should_grow_block(b) for b in range(self.num_blocks))

    def should_prune(self) -> bool:
        """v19: 按块独立判断修剪触发

        任何一个块达到稳定期即触发修剪（prune_neurons 内部逐块执行）。
        大脑原理：不同脑区学习进度不同，稳定时间不同。
        """
        if self.episode_count < 2:
            return False
        if not any(bn > PRUNE_MIN_NEURONS for bn in self.block_n_active):
            return False

        for b in range(self.num_blocks):
            if self.block_n_active[b] <= PRUNE_MIN_NEURONS:
                continue
            history = self._weight_change_history_per_block[b]
            if len(history) < PRUNE_STABILITY_WINDOW:
                continue
            hist_list = list(history)
            overall_mean = sum(hist_list) / len(hist_list)
            if overall_mean < 1e-8:
                continue
            recent_n = min(5, len(hist_list))
            recent_mean = sum(hist_list[-recent_n:]) / recent_n
            if recent_mean < overall_mean * PRUNE_STABILITY_RATIO:
                return True

        return False
