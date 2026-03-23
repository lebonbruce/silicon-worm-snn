"""
distributed_brain.py — 分布式多 GPU 设备抽象（v24 Phase 5）

软件层设备管理：每个脑区可以被分配到不同的 GPU 设备。
当前实现为单 GPU 上的"虚拟分布式"——所有脑区在同一设备上运行，
但通过 DeviceManager 的接口抽象，未来切换到多 GPU 只需修改分配策略。

核心设计：
  - DeviceManager: 管理可用设备列表 + 脑区→设备映射
  - CrossDeviceRouter: 跨设备 spike 路由（当前为同设备 copy，未来替换为 NCCL）
  - 与 BrainRegionTree 配合：分裂产生的新脑区自动分配设备

大脑原理：
  大脑不同区域的计算由不同的物理脑区执行，
  通过白质纤维束（如胼胝体）进行通信。
  通信有延迟和带宽约束——这正好对应 GPU 间 PCIe/NVLink 带宽。
"""

import torch
from typing import List, Dict, Optional


class DeviceManager:
    """多设备管理器

    管理可用的计算设备，为脑区分配设备，
    并处理跨设备的 tensor 传输。

    Attributes:
        devices: 可用设备列表
        region_device_map: 脑区名 → 设备 的映射
    """

    def __init__(self, devices: List[torch.device] = None,
                 strategy: str = "round_robin"):
        """
        Args:
            devices: 可用设备列表。None 则自动检测所有 GPU
            strategy: 分配策略 ("round_robin", "load_balance", "manual")
        """
        if devices is not None:
            self.devices = list(devices)
        else:
            self.devices = self._detect_devices()

        self.strategy = strategy
        self.region_device_map: Dict[str, torch.device] = {}
        self._next_device_idx = 0

        # 设备间带宽统计（用于负载均衡）
        self._device_load: Dict[str, int] = {str(d): 0 for d in self.devices}

        print(f"[DeviceManager] 初始化完成")
        print(f"  可用设备: {[str(d) for d in self.devices]}")
        print(f"  分配策略: {self.strategy}")

    @staticmethod
    def _detect_devices() -> List[torch.device]:
        """自动检测所有可用的 GPU 设备"""
        if torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            devices = [torch.device(f"cuda:{i}") for i in range(num_gpus)]
            for i, d in enumerate(devices):
                name = torch.cuda.get_device_name(i)
                mem = torch.cuda.get_device_properties(i).total_mem / (1024**3)
                print(f"  GPU {i}: {name} ({mem:.1f} GB)")
            return devices
        else:
            return [torch.device("cpu")]

    def assign_device(self, region_name: str,
                      device: torch.device = None,
                      neuron_count: int = 0) -> torch.device:
        """为脑区分配计算设备

        Args:
            region_name: 脑区名称
            device: 手动指定设备（strategy="manual" 时必须）
            neuron_count: 该脑区的神经元数（用于负载均衡）

        Returns:
            分配的设备
        """
        if device is not None:
            assigned = device
        elif self.strategy == "round_robin":
            assigned = self.devices[self._next_device_idx % len(self.devices)]
            self._next_device_idx += 1
        elif self.strategy == "load_balance":
            # 分配到当前负载最低的设备
            min_load = min(self._device_load.values())
            for d in self.devices:
                if self._device_load[str(d)] == min_load:
                    assigned = d
                    break
        else:
            assigned = self.devices[0]

        self.region_device_map[region_name] = assigned
        self._device_load[str(assigned)] = (
            self._device_load.get(str(assigned), 0) + neuron_count
        )
        return assigned

    def get_device(self, region_name: str) -> torch.device:
        """获取脑区的设备"""
        return self.region_device_map.get(region_name, self.devices[0])

    def transfer_tensor(self, tensor: torch.Tensor,
                        src_region: str, dst_region: str) -> torch.Tensor:
        """在脑区间传输 tensor（跨设备时会触发 D2D copy）

        Args:
            tensor: 要传输的 tensor
            src_region: 源脑区名
            dst_region: 目标脑区名

        Returns:
            在目标设备上的 tensor
        """
        dst_device = self.get_device(dst_region)
        if tensor.device == dst_device:
            return tensor  # 同设备，零成本
        return tensor.to(dst_device)

    @property
    def num_devices(self) -> int:
        return len(self.devices)

    @property
    def is_multi_device(self) -> bool:
        """是否真正使用多设备"""
        if len(self.region_device_map) == 0:
            return False
        unique_devices = set(str(d) for d in self.region_device_map.values())
        return len(unique_devices) > 1

    def summary(self) -> str:
        """设备分配摘要"""
        lines = [f"DeviceManager: {self.num_devices} 设备, "
                 f"{'多 GPU' if self.is_multi_device else '单 GPU'}"]
        for region, device in sorted(self.region_device_map.items()):
            load = self._device_load.get(str(device), 0)
            lines.append(f"  {region} → {device} (load={load}n)")
        return "\n".join(lines)


class CrossDeviceRouter:
    """跨设备 spike 路由器

    当脑区分布在不同 GPU 上时，跨脑区的 spike 信号需要路由。
    当前实现为批量传输（每个 SNN step 收集所有跨设备 spike，
    批量 copy），未来可替换为 NCCL all-gather。

    大脑原理：白质纤维束的传导有固定延迟 (10-50ms)，
    对应于跨 GPU 的传输延迟。
    """

    def __init__(self, device_manager: DeviceManager):
        self.dm = device_manager
        self._transfer_count = 0
        self._same_device_count = 0

    def route_spikes(self, spikes: torch.Tensor,
                     src_region: str, dst_region: str) -> torch.Tensor:
        """路由 spike 信号

        Args:
            spikes: 源脑区的 spike 向量
            src_region: 源脑区名
            dst_region: 目标脑区名

        Returns:
            在目标设备上的 spike 向量
        """
        result = self.dm.transfer_tensor(spikes, src_region, dst_region)
        if spikes.device == result.device:
            self._same_device_count += 1
        else:
            self._transfer_count += 1
        return result

    def batch_route(self, spike_dict: Dict[str, torch.Tensor],
                    dst_region: str) -> Dict[str, torch.Tensor]:
        """批量路由：将多个源脑区的 spike 传输到一个目标脑区

        Args:
            spike_dict: {源脑区名: spike tensor} 字典
            dst_region: 目标脑区名

        Returns:
            {源脑区名: 在目标设备上的 spike tensor} 字典
        """
        result = {}
        for src_name, spikes in spike_dict.items():
            result[src_name] = self.route_spikes(spikes, src_name, dst_region)
        return result

    @property
    def stats(self) -> dict:
        total = self._transfer_count + self._same_device_count
        return {
            "total_routes": total,
            "cross_device_transfers": self._transfer_count,
            "same_device_routes": self._same_device_count,
            "transfer_ratio": self._transfer_count / max(1, total),
        }

    def reset_stats(self):
        self._transfer_count = 0
        self._same_device_count = 0
