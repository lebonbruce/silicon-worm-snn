"""
brain_region_tree.py — 层级脑区树（v24 Phase 4）

替代固定的 BRAIN_REGIONS list，支持脑区自动分裂/合并。
每个脑区是树中的一个节点（RegionNode），叶子节点 = 实际计算单元。

分裂条件（自适应）：
  - 该脑区神经元数 > REGION_SPLIT_THRESHOLD
  - 且饱和度持续超过历史第 95 百分位

分裂过程：
  1. 对脑区内神经元的 spike pattern 做 2-means 聚类
  2. 分成两个子脑区，各自继承对应的突触连接
  3. 子脑区之间建立跨区连接

大脑原理：
  皮层面积在进化中通过区域分化扩展，新的功能区从已有区域特化而来。
  这不是平均分割，而是基于活动模式的功能聚类分裂。
"""

import torch
import numpy as np
from collections import deque
from typing import Optional, List, Dict, Tuple


# ── 分裂参数 ──
REGION_SPLIT_THRESHOLD = 128     # 神经元数超过此值才考虑分裂
REGION_SPLIT_SAT_PERCENTILE = 95 # 饱和度超过历史第 95 百分位触发
REGION_SPLIT_HISTORY_MIN = 20    # 至少积累 20 个历史样本才判断
REGION_MAX_DEPTH = 6             # 树最大深度（防止无限分裂）
INTER_SPLIT_DENSITY = 0.15       # 分裂后两个子脑区之间的连接密度
INTER_SPLIT_LR_SCALE = 0.8       # 子脑区间连接的学习率缩放


class RegionNode:
    """脑区树节点

    叶子节点 = 实际参与计算的脑区（有 Memory、k-WTA 等）。
    内部节点 = 已分裂的脑区（只记录历史，不参与计算）。

    Attributes:
        name: 脑区名称（唯一标识）
        neuron_ids: 该脑区包含的全局神经元 ID 集合
        children: 子节点列表（叶子为空）
        parent: 父节点（根为 None）
        device: 绑定的计算设备（Phase 5 多 GPU 用）
        sensor_indices: 直接接收的传感器编号（继承自初始区域定义）
        kwta_ratio: k-WTA 比例
        is_output: 是否连接输出层
        depth: 在树中的深度（根 = 0）
    """

    _id_counter = 0  # 全局节点 ID 计数器

    def __init__(self, name: str, neuron_ids: list,
                 sensor_indices: list = None,
                 kwta_ratio: float = 0.2,
                 is_output: bool = False,
                 device: torch.device = None,
                 parent: 'RegionNode' = None,
                 depth: int = 0):
        RegionNode._id_counter += 1
        self.uid = RegionNode._id_counter

        self.name = name
        self.neuron_ids = list(neuron_ids)
        self.sensor_indices = sensor_indices or []
        self.kwta_ratio = kwta_ratio
        self.is_output = is_output
        self.device = device
        self.parent = parent
        self.depth = depth

        self.children: List[RegionNode] = []

        # 饱和度历史（用于判断是否需要分裂）
        self.saturation_history: deque = deque(maxlen=100)
        # spike pattern buffer（用于 2-means 聚类分裂）
        self._pattern_buffer: list = []
        self._pattern_buffer_max = 50

    @property
    def is_leaf(self) -> bool:
        """叶子节点 = 实际参与计算的脑区"""
        return len(self.children) == 0

    @property
    def size(self) -> int:
        """当前神经元数"""
        return len(self.neuron_ids)

    def record_pattern(self, spike_pattern: torch.Tensor) -> None:
        """记录 spike pattern（用于分裂时的聚类）

        Args:
            spike_pattern: (n_neurons_in_region,) 该脑区的 spike 向量
        """
        if len(self._pattern_buffer) >= self._pattern_buffer_max:
            self._pattern_buffer.pop(0)
        self._pattern_buffer.append(spike_pattern.detach().cpu().numpy())

    def record_saturation(self, sat: float) -> None:
        """记录饱和度"""
        self.saturation_history.append(sat)

    def should_split(self) -> bool:
        """判断是否应该分裂

        条件：
          1. 是叶子节点
          2. 神经元数 > REGION_SPLIT_THRESHOLD
          3. 饱和度超过历史第 95 百分位
          4. 深度未达上限
          5. 有足够的历史数据
        """
        if not self.is_leaf:
            return False
        if self.size < REGION_SPLIT_THRESHOLD:
            return False
        if self.depth >= REGION_MAX_DEPTH:
            return False
        if len(self.saturation_history) < REGION_SPLIT_HISTORY_MIN:
            return False

        sorted_hist = sorted(self.saturation_history)
        threshold_idx = min(
            int(len(sorted_hist) * REGION_SPLIT_SAT_PERCENTILE / 100.0),
            len(sorted_hist) - 1
        )
        threshold = sorted_hist[threshold_idx]
        current_sat = self.saturation_history[-1]

        return current_sat > threshold

    def __repr__(self) -> str:
        leaf_str = "🌿" if self.is_leaf else "🌲"
        return f"{leaf_str}Region({self.name}, n={self.size}, depth={self.depth})"


class BrainRegionTree:
    """层级脑区管理器

    维护所有脑区的树形结构。支持动态分裂。

    用法：
        tree = BrainRegionTree.from_config(BRAIN_REGIONS, device)
        leaves = tree.get_leaves()  # 获取所有活跃脑区
        tree.try_split(brain)       # 检查并执行分裂
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.roots: List[RegionNode] = []
        self._name_to_node: Dict[str, RegionNode] = {}

    @classmethod
    def from_config(cls, brain_regions: list,
                    device: torch.device,
                    block_starts: list = None,
                    block_n_active: list = None) -> 'BrainRegionTree':
        """从 config.BRAIN_REGIONS 构建初始树

        初始状态下所有脑区都是叶子（树只有一层）。

        Args:
            brain_regions: config.BRAIN_REGIONS 列表
            device: 计算设备
            block_starts: 每个脑区在全局数组中的起始索引
            block_n_active: 每个脑区的活跃神经元数

        Returns:
            BrainRegionTree 实例
        """
        tree = cls(device)

        for i, region_def in enumerate(brain_regions):
            bs = block_starts[i] if block_starts else i * region_def.get("max_size", 64)
            bn = block_n_active[i] if block_n_active else region_def["size"]
            neuron_ids = list(range(bs, bs + bn))

            node = RegionNode(
                name=region_def["name"],
                neuron_ids=neuron_ids,
                sensor_indices=region_def.get("sensor_indices", []),
                kwta_ratio=region_def.get("kwta_ratio", 0.2),
                is_output=region_def.get("output", False),
                device=device,
                depth=0,
            )
            tree.roots.append(node)
            tree._name_to_node[node.name] = node

        return tree

    def get_leaves(self) -> List[RegionNode]:
        """获取所有叶子节点（活跃脑区）"""
        leaves = []
        for root in self.roots:
            self._collect_leaves(root, leaves)
        return leaves

    def _collect_leaves(self, node: RegionNode, result: List[RegionNode]):
        if node.is_leaf:
            result.append(node)
        else:
            for child in node.children:
                self._collect_leaves(child, result)

    def get_node(self, name: str) -> Optional[RegionNode]:
        """按名称查找节点"""
        return self._name_to_node.get(name)

    @property
    def num_leaves(self) -> int:
        return len(self.get_leaves())

    def split_region(self, node: RegionNode,
                     synapse_graph=None) -> Tuple[RegionNode, RegionNode]:
        """将一个叶子脑区分裂为两个子脑区

        使用 2-means 聚类基于 spike pattern 分割神经元。

        Args:
            node: 要分裂的脑区节点（必须是叶子）
            synapse_graph: SynapseGraph 实例（用于为新子脑区间建立连接）

        Returns:
            (child_a, child_b): 两个新的叶子节点
        """
        assert node.is_leaf, f"只能分裂叶子节点: {node.name}"
        assert node.size >= 2, f"脑区太小无法分裂: {node.size}"

        neuron_ids = node.neuron_ids
        n = len(neuron_ids)

        # ── 2-means 聚类 ──
        if len(node._pattern_buffer) >= 5:
            # 有足够的 spike pattern → 聚类
            patterns = np.array(node._pattern_buffer)  # (T, n)
            # 每个神经元的平均发放率作为特征
            features = patterns.mean(axis=0)  # (n,)

            # 简单 2-means：按中位数分割
            median = np.median(features)
            mask_a = features >= median
            mask_b = ~mask_a

            # 确保两侧都有神经元
            if mask_a.sum() == 0 or mask_b.sum() == 0:
                # fallback：随机等分
                half = n // 2
                mask_a = np.zeros(n, dtype=bool)
                mask_a[:half] = True
                mask_b = ~mask_a
        else:
            # 历史不足 → 随机等分
            half = n // 2
            mask_a = np.zeros(n, dtype=bool)
            mask_a[:half] = True
            mask_b = ~mask_a

        ids_a = [neuron_ids[i] for i in range(n) if mask_a[i]]
        ids_b = [neuron_ids[i] for i in range(n) if mask_b[i]]

        # 创建子节点
        child_a = RegionNode(
            name=f"{node.name}_a",
            neuron_ids=ids_a,
            sensor_indices=node.sensor_indices,  # 两个子脑区都继承传感器
            kwta_ratio=node.kwta_ratio,
            is_output=node.is_output,
            device=node.device,
            parent=node,
            depth=node.depth + 1,
        )
        child_b = RegionNode(
            name=f"{node.name}_b",
            neuron_ids=ids_b,
            sensor_indices=node.sensor_indices,
            kwta_ratio=node.kwta_ratio,
            is_output=node.is_output,
            device=node.device,
            parent=node,
            depth=node.depth + 1,
        )

        node.children = [child_a, child_b]
        self._name_to_node[child_a.name] = child_a
        self._name_to_node[child_b.name] = child_b

        # 在子脑区间建立交叉连接（维持信号流）
        if synapse_graph is not None and ids_a and ids_b:
            ids_a_t = torch.tensor(ids_a, device=self.device)
            ids_b_t = torch.tensor(ids_b, device=self.device)
            k_cross = max(1, int(min(len(ids_a), len(ids_b)) * INTER_SPLIT_DENSITY))

            # A → B
            synapse_graph.create_connections_for_new_neurons(
                ids_a_t[:min(k_cross, len(ids_a))],
                ids_b_t[:min(k_cross, len(ids_b))],
                k_in=0, k_out=1,
                weight_mean=0.1, weight_std=0.05,
                lr_scale_val=INTER_SPLIT_LR_SCALE,
            )
            # B → A
            synapse_graph.create_connections_for_new_neurons(
                ids_b_t[:min(k_cross, len(ids_b))],
                ids_a_t[:min(k_cross, len(ids_a))],
                k_in=0, k_out=1,
                weight_mean=0.1, weight_std=0.05,
                lr_scale_val=INTER_SPLIT_LR_SCALE,
            )

        return child_a, child_b

    def try_split_all(self, synapse_graph=None) -> List[Tuple[str, RegionNode, RegionNode]]:
        """检查所有叶子节点，对满足条件的执行分裂

        Args:
            synapse_graph: SynapseGraph 实例

        Returns:
            分裂记录列表: [(原名, 子A, 子B), ...]
        """
        splits = []
        for leaf in self.get_leaves():
            if leaf.should_split():
                child_a, child_b = self.split_region(leaf, synapse_graph)
                splits.append((leaf.name, child_a, child_b))
        return splits

    def summary(self) -> str:
        """树结构摘要"""
        leaves = self.get_leaves()
        total_neurons = sum(leaf.size for leaf in leaves)
        lines = [
            f"BrainRegionTree: {len(leaves)} 活跃脑区, {total_neurons} 总神经元",
        ]
        for leaf in leaves:
            depth_prefix = "  " * leaf.depth
            output_mark = " [OUTPUT]" if leaf.is_output else ""
            sensor_mark = f" [sensors={len(leaf.sensor_indices)}]" if leaf.sensor_indices else ""
            lines.append(
                f"  {depth_prefix}{leaf.name}: {leaf.size}n, "
                f"depth={leaf.depth}{output_mark}{sensor_mark}"
            )
        return "\n".join(lines)

    def to_brain_regions_list(self) -> list:
        """将当前树状态导出为 BRAIN_REGIONS 格式的 list

        这允许 brain_sparse.py 的初始化逻辑继续使用列表格式。
        """
        result = []
        for leaf in self.get_leaves():
            region_dict = {
                "name": leaf.name,
                "sensor_indices": leaf.sensor_indices,
                "size": leaf.size,
                "max_size": leaf.size * 2,  # 允许翻倍生长
                "kwta_ratio": leaf.kwta_ratio,
            }
            if leaf.is_output:
                region_dict["output"] = True
            result.append(region_dict)
        return result

    def to_connections_list(self, existing_connections: list) -> list:
        """根据树结构生成连接列表

        保持原始连接路径，并为分裂后的子脑区添加继承连接。
        如果原始连接是 A→B，分裂后 A_a 和 A_b 都连接到 B。

        Args:
            existing_connections: 原始 REGION_CONNECTIONS 列表

        Returns:
            更新后的连接列表
        """
        new_connections = []
        leaf_names = {leaf.name for leaf in self.get_leaves()}

        for src_name, dst_name, density, lr_scale in existing_connections:
            # 查找源和目标的所有叶子
            src_leaves = self._find_descendant_leaves(src_name)
            dst_leaves = self._find_descendant_leaves(dst_name)

            for src_leaf in src_leaves:
                for dst_leaf in dst_leaves:
                    if src_leaf.name in leaf_names and dst_leaf.name in leaf_names:
                        new_connections.append(
                            (src_leaf.name, dst_leaf.name, density, lr_scale)
                        )

        # 添加分裂子脑区之间的连接
        for leaf in self.get_leaves():
            if leaf.parent is not None and len(leaf.parent.children) == 2:
                sibling = [c for c in leaf.parent.children if c != leaf]
                if sibling:
                    sib = sibling[0]
                    # 只添加一次（避免重复）
                    if leaf.name < sib.name:
                        new_connections.append(
                            (leaf.name, sib.name, INTER_SPLIT_DENSITY, INTER_SPLIT_LR_SCALE)
                        )
                        new_connections.append(
                            (sib.name, leaf.name, INTER_SPLIT_DENSITY, INTER_SPLIT_LR_SCALE)
                        )

        return new_connections

    def _find_descendant_leaves(self, name: str) -> List[RegionNode]:
        """查找指定节点的所有叶子后代"""
        node = self._name_to_node.get(name)
        if node is None:
            return []
        leaves = []
        self._collect_leaves(node, leaves)
        return leaves

    def __repr__(self) -> str:
        return self.summary()
