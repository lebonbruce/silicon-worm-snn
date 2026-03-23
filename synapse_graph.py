"""
synapse_graph.py — COO 稀疏突触连接图

核心数据结构：替代稠密 W_hh (n×n) + elig_hh (n×n) 矩阵。
使用 COO (Coordinate) 格式的边列表存储突触连接。

设计原则：
  1. O(n×k) 空间和计算——k 是每个神经元的平均连接数，不随 n 增长
  2. 预分配缓冲区——避免动态扩展的显存碎片
  3. 支持动态 add/remove——神经发生和修剪只需操作边列表
  4. `scatter_add_` 实现稀疏 matmul——GPU 原生支持，无需自定义 CUDA kernel

大脑原理：
  人脑 860 亿神经元，每个平均 ~7000 突触，连接率仅 0.000008%。
  稀疏连接不是限制，而是大脑高效计算的基础。
"""

import torch
import numpy as np
from typing import Optional, Tuple


class SynapseGraph:
    """COO 稀疏突触图 — 替代稠密 W_hh + elig_hh

    存储格式：预分配固定大小的 1D 缓冲区，用 _nnz 跟踪活跃边数。
    所有操作只访问 [0:_nnz] 范围内的元素。

    Attributes:
        src: (max_edges,) int32 — 突触前神经元 ID（发送端）
        dst: (max_edges,) int32 — 突触后神经元 ID（接收端）
        weight: (max_edges,) float32 — 突触权重绝对值（Dale's Law 符号由 ei_mask 处理）
        elig: (max_edges,) float32 — 资格迹（与 weight 一一对应）
        lr_scale: (max_edges,) float32 — 逐边学习率缩放
    """

    def __init__(self, max_edges: int, device: torch.device,
                 k_per_neuron: int = 128):
        """
        Args:
            max_edges: 预分配边数上限（应 >> 初始边数，留出生长空间）
            device: 计算设备
            k_per_neuron: 每个神经元的目标连接数（grow 时使用）
        """
        self.max_edges = max_edges
        self.device = device
        self.k_per_neuron = k_per_neuron
        self._nnz = 0  # 当前活跃边数

        # 预分配缓冲区
        self.src = torch.zeros(max_edges, dtype=torch.int64, device=device)
        self.dst = torch.zeros(max_edges, dtype=torch.int64, device=device)
        self.weight = torch.zeros(max_edges, dtype=torch.float32, device=device)
        self.elig = torch.zeros(max_edges, dtype=torch.float32, device=device)
        self.lr_scale = torch.ones(max_edges, dtype=torch.float32, device=device)

    @property
    def nnz(self) -> int:
        """当前活跃边数"""
        return self._nnz

    @property
    def active_slice(self) -> slice:
        """活跃边的 slice 索引"""
        return slice(0, self._nnz)

    # ══════════════════════════════════════════════════
    #  核心计算：稀疏 matmul / 资格迹 / 权重更新
    # ══════════════════════════════════════════════════

    def sparse_mv(self, x: torch.Tensor, ei_mask: torch.Tensor) -> torch.Tensor:
        """稀疏矩阵-向量乘：替代 torch.mv(W_hh_eff, spike_hidden)

        等价于 y = (W_hh * ei_mask.unsqueeze(1)) @ x，但只计算非零连接。
        时间复杂度 O(nnz)，空间复杂度 O(n)。

        Args:
            x: (n,) 输入向量（如 spike_hidden）
            ei_mask: (n,) Dale's Law 符号掩码（+1 兴奋 / -1 抑制）

        Returns:
            result: (n,) 输出向量 = sum_j(W[i,j] * ei_mask[j] * x[j]) for each i
        """
        if self._nnz == 0:
            return torch.zeros_like(x)

        s = self.active_slice
        # 取突触前神经元的值
        pre_vals = x[self.src[s]]                           # (nnz,)
        # 乘以权重和 Dale's Law 符号
        # 注意：稠密版 W_eff = W * ei_mask.unsqueeze(1) 是按行（dst）广播，
        # 即 ei_mask 控制的是目标神经元的 E/I 类型，不是源
        weighted = pre_vals * self.weight[s] * ei_mask[self.dst[s]]  # (nnz,)
        # 按目标神经元聚合（scatter_add 是 GPU 原生操作）
        result = torch.zeros_like(x)
        result.scatter_add_(0, self.dst[s], weighted)
        return result

    def sparse_elig_update(self, sparse_spikes: torch.Tensor,
                           trace_hidden: torch.Tensor,
                           decay: float) -> None:
        """稀疏资格迹更新：替代 elig_hh.mul_(decay).addr_(post, pre)

        只在有突触连接的位置更新资格迹。
        资格迹 = decay * elig + post_spike[dst] * pre_trace[src]

        大脑原理：Hebb 法则——"一起放电的神经元连在一起"。
        只有实际存在突触的位置才能积累可塑性信号。

        Args:
            sparse_spikes: (n,) 稀疏化后的脉冲（k-WTA 输出）
            trace_hidden: (n,) 递归迹（指数衰减的历史 spike 统计）
            decay: 资格迹衰减系数
        """
        if self._nnz == 0:
            return

        s = self.active_slice
        # 衰减现有资格迹
        self.elig[s] *= decay
        # 在 post 放电且 pre 有迹的边上累加
        post_spike = sparse_spikes[self.dst[s]]    # (nnz,) 突触后放电
        pre_trace = trace_hidden[self.src[s]]      # (nnz,) 突触前迹
        self.elig[s] += post_spike * pre_trace

    def sparse_weight_update(self, modulator: float, lr: float,
                             clip: float, l2_reg: float) -> torch.Tensor:
        """稀疏权重更新：替代 JIT _weight_update_p2 中的 W_hh 部分

        ΔW = clamp(lr * modulator * elig * lr_scale, -clip, clip)
        W = clamp(W + ΔW, min=0) * (1 - l2_reg)

        Args:
            modulator: 全局神经调质信号（RPE × surprise）
            lr: 基础学习率
            clip: 权重更新裁剪值
            l2_reg: L2 正则化强度

        Returns:
            total_change: 权重变化的总 L1 范数（标量）
        """
        if self._nnz == 0:
            return torch.tensor(0.0, device=self.device)

        s = self.active_slice
        scale = lr * modulator
        delta = (scale * self.elig[s] * self.lr_scale[s]).clamp(-clip, clip)

        self.weight[s] = (self.weight[s] + delta).clamp(min=0.0)
        # L2 weight decay
        self.weight[s] *= (1.0 - l2_reg)

        return delta.abs().sum()

    # ══════════════════════════════════════════════════
    #  动态拓扑：添加/删除边（神经发生/修剪）
    # ══════════════════════════════════════════════════

    def add_edges(self, new_src: torch.Tensor, new_dst: torch.Tensor,
                  new_weight: torch.Tensor,
                  new_lr_scale: Optional[torch.Tensor] = None) -> int:
        """添加新突触连接（神经发生时调用）

        Args:
            new_src: (m,) 新边的源神经元 ID
            new_dst: (m,) 新边的目标神经元 ID
            new_weight: (m,) 新边的初始权重
            new_lr_scale: (m,) 新边的学习率缩放（默认 1.0）

        Returns:
            实际添加的边数（可能小于 m，如果缓冲区满）
        """
        m = new_src.shape[0]
        available = self.max_edges - self._nnz
        actual = min(m, available)
        if actual <= 0:
            return 0

        start = self._nnz
        end = start + actual
        self.src[start:end] = new_src[:actual]
        self.dst[start:end] = new_dst[:actual]
        self.weight[start:end] = new_weight[:actual]
        self.elig[start:end] = 0.0  # 新边无资格迹
        if new_lr_scale is not None:
            self.lr_scale[start:end] = new_lr_scale[:actual]
        else:
            self.lr_scale[start:end] = 1.0

        self._nnz = end
        return actual

    def remove_edges(self, mask: torch.Tensor) -> int:
        """删除指定边（修剪时调用）

        Args:
            mask: (nnz,) bool — True = 保留，False = 删除

        Returns:
            删除的边数
        """
        if self._nnz == 0:
            return 0

        keep_indices = torch.where(mask[:self._nnz])[0]
        new_nnz = keep_indices.shape[0]
        removed = self._nnz - new_nnz

        if removed == 0:
            return 0

        # 紧凑化：将保留的边移到前面
        self.src[:new_nnz] = self.src[keep_indices]
        self.dst[:new_nnz] = self.dst[keep_indices]
        self.weight[:new_nnz] = self.weight[keep_indices]
        self.elig[:new_nnz] = self.elig[keep_indices]
        self.lr_scale[:new_nnz] = self.lr_scale[keep_indices]

        # 清零释放的尾部
        self.src[new_nnz:self._nnz] = 0
        self.dst[new_nnz:self._nnz] = 0
        self.weight[new_nnz:self._nnz] = 0.0
        self.elig[new_nnz:self._nnz] = 0.0
        self.lr_scale[new_nnz:self._nnz] = 1.0

        self._nnz = new_nnz
        return removed

    def remove_weak_edges(self, threshold: float) -> int:
        """删除权重低于阈值的边（修剪快捷方法）

        Args:
            threshold: 权重阈值，low于此值的边被删除

        Returns:
            删除的边数
        """
        if self._nnz == 0:
            return 0
        keep_mask = self.weight[:self._nnz] >= threshold
        return self.remove_edges(keep_mask)

    def remove_self_loops(self) -> int:
        """删除自连接（src == dst 的边）"""
        if self._nnz == 0:
            return 0
        keep_mask = self.src[:self._nnz] != self.dst[:self._nnz]
        return self.remove_edges(keep_mask)

    # ══════════════════════════════════════════════════
    #  神经发生辅助：为新神经元创建随机连接
    # ══════════════════════════════════════════════════

    def create_connections_for_new_neurons(
        self, new_neuron_ids: torch.Tensor,
        existing_neuron_ids: torch.Tensor,
        k_in: int, k_out: int,
        weight_mean: float = 0.25, weight_std: float = 0.08,
        lr_scale_val: float = 1.0,
    ) -> int:
        """为新生神经元创建稀疏随机连接

        每个新神经元：
          - 从 existing_neuron_ids 中随机选 k_in 个作为输入（incoming 突触）
          - 随机选 k_out 个作为输出（outgoing 突触）

        大脑原理：新生神经元（如海马 DG 区）初始随机连接邻近的成熟神经元，
        然后通过活动依赖的突触可塑性逐步整合入现有回路。

        Args:
            new_neuron_ids: (n_new,) 新神经元的全局 ID
            existing_neuron_ids: (n_exist,) 可连接的现有神经元的全局 ID
            k_in: 每个新神经元的入连接数
            k_out: 每个新神经元的出连接数
            weight_mean: 初始权重均值
            weight_std: 初始权重标准差
            lr_scale_val: 这些连接的学习率缩放

        Returns:
            实际添加的边数
        """
        n_new = new_neuron_ids.shape[0]
        n_exist = existing_neuron_ids.shape[0]
        if n_new == 0 or n_exist == 0:
            return 0

        # 限制 k 不超过可连接的神经元数
        actual_k_in = min(k_in, n_exist)
        actual_k_out = min(k_out, n_exist)

        all_src = []
        all_dst = []

        for i in range(n_new):
            nid = new_neuron_ids[i]

            # 入连接：existing → new[i]
            in_perm = torch.randperm(n_exist, device=self.device)[:actual_k_in]
            in_sources = existing_neuron_ids[in_perm]
            all_src.append(in_sources)
            all_dst.append(nid.expand(actual_k_in))

            # 出连接：new[i] → existing
            out_perm = torch.randperm(n_exist, device=self.device)[:actual_k_out]
            out_targets = existing_neuron_ids[out_perm]
            all_src.append(nid.expand(actual_k_out))
            all_dst.append(out_targets)

        all_src_t = torch.cat(all_src)
        all_dst_t = torch.cat(all_dst)
        n_edges = all_src_t.shape[0]

        # 初始权重：小值，类似成熟权重的一半（新突触弱于成熟突触）
        new_weights = (torch.randn(n_edges, device=self.device) * weight_std + weight_mean).abs()
        new_lr = torch.full((n_edges,), lr_scale_val, device=self.device)

        return self.add_edges(all_src_t, all_dst_t, new_weights, new_lr)

    # ══════════════════════════════════════════════════
    #  查询与调试
    # ══════════════════════════════════════════════════

    def get_edges_for_neurons(self, neuron_ids: torch.Tensor,
                              direction: str = "both") -> torch.Tensor:
        """获取指定神经元相关的所有边的索引

        Args:
            neuron_ids: 查询的神经元 ID 集合
            direction: "in"=入边, "out"=出边, "both"=所有

        Returns:
            edge_indices: 匹配的边在缓冲区中的索引
        """
        if self._nnz == 0:
            return torch.tensor([], dtype=torch.long, device=self.device)

        s = self.active_slice
        nid_set = set(neuron_ids.tolist())

        if direction == "in":
            mask = torch.tensor(
                [self.dst[i].item() in nid_set for i in range(self._nnz)],
                dtype=torch.bool, device=self.device
            )
        elif direction == "out":
            mask = torch.tensor(
                [self.src[i].item() in nid_set for i in range(self._nnz)],
                dtype=torch.bool, device=self.device
            )
        else:
            mask = torch.tensor(
                [self.src[i].item() in nid_set or self.dst[i].item() in nid_set
                 for i in range(self._nnz)],
                dtype=torch.bool, device=self.device
            )

        return torch.where(mask)[0]

    def incoming_weight_sum(self, neuron_ids: torch.Tensor) -> torch.Tensor:
        """计算指定神经元的入连接权重总和

        等价于稠密版本的 W_hh[neuron_ids, :].abs().sum(dim=1)
        用于修剪判断（弱连接 = 低入权重总和）

        Args:
            neuron_ids: (m,) 查询的神经元 ID

        Returns:
            weight_sums: (m,) 每个神经元的入连接权重总和
        """
        result = torch.zeros(neuron_ids.shape[0], device=self.device)
        if self._nnz == 0:
            return result

        s = self.active_slice
        # 为每个活跃边查找其 dst 是否在 neuron_ids 中
        for idx, nid in enumerate(neuron_ids):
            mask = self.dst[s] == nid
            result[idx] = self.weight[s][mask].sum()

        return result

    def to_dense(self, n: int) -> torch.Tensor:
        """转换为稠密矩阵（仅用于调试和数值验证）

        Args:
            n: 矩阵维度

        Returns:
            W: (n, n) 稠密矩阵，W[dst, src] = weight（含 sign 由外部处理）
        """
        W = torch.zeros(n, n, device=self.device)
        if self._nnz > 0:
            s = self.active_slice
            W[self.dst[s], self.src[s]] = self.weight[s]
        return W

    @classmethod
    def from_dense(cls, W: torch.Tensor, device: torch.device,
                   lr_scale_matrix: Optional[torch.Tensor] = None,
                   growth_factor: float = 4.0) -> 'SynapseGraph':
        """从稠密矩阵构建稀疏图（兼容旧代码迁移）

        Args:
            W: (n, n) 稠密权重矩阵（已含 mask，零值 = 无连接）
            device: 计算设备
            lr_scale_matrix: (n, n) 逐连接学习率缩放（可选）
            growth_factor: max_edges = nnz * growth_factor（预留生长空间）

        Returns:
            SynapseGraph 实例
        """
        # 提取非零位置
        nonzero = torch.nonzero(W, as_tuple=False)  # (nnz, 2)
        nnz = nonzero.shape[0]
        max_edges = int(nnz * growth_factor)

        graph = cls(max_edges=max(max_edges, 1024), device=device)

        if nnz > 0:
            # COO 格式：nonzero[:, 0] = row = dst, nonzero[:, 1] = col = src
            # 因为 W[dst, src] = weight（矩阵行=目标，列=源）
            graph.src[:nnz] = nonzero[:, 1].to(dtype=torch.int64)
            graph.dst[:nnz] = nonzero[:, 0].to(dtype=torch.int64)
            graph.weight[:nnz] = W[nonzero[:, 0], nonzero[:, 1]]

            if lr_scale_matrix is not None:
                graph.lr_scale[:nnz] = lr_scale_matrix[nonzero[:, 0], nonzero[:, 1]]

            graph._nnz = nnz

        return graph

    def reset_elig(self) -> None:
        """重置所有资格迹（episode 开始时调用）"""
        if self._nnz > 0:
            self.elig[:self._nnz] = 0.0

    def stats(self) -> dict:
        """返回统计信息"""
        if self._nnz == 0:
            return {
                "nnz": 0,
                "max_edges": self.max_edges,
                "utilization": 0.0,
                "mean_weight": 0.0,
                "max_weight": 0.0,
                "mean_elig": 0.0,
            }

        s = self.active_slice
        return {
            "nnz": self._nnz,
            "max_edges": self.max_edges,
            "utilization": self._nnz / self.max_edges,
            "mean_weight": self.weight[s].mean().item(),
            "max_weight": self.weight[s].max().item(),
            "mean_elig": self.elig[s].abs().mean().item(),
        }

    def __repr__(self) -> str:
        return (f"SynapseGraph(nnz={self._nnz}, max={self.max_edges}, "
                f"util={self._nnz/self.max_edges:.1%}, "
                f"device={self.device})")
