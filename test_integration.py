"""Phase 4+5+6 综合集成测试 — 验证所有新组件协同工作"""
import sys; sys.path.insert(0, '/app')
import os; os.chdir('/app')
import torch
import numpy as np
import time

# 配置覆盖（cloze 模式）
import config
config.NUM_INPUT_NEURONS = 160
config.NUM_OUTPUT_NEURONS = 32
config.SPATIAL_MODE = False
config.TEMPORAL_MODE = False
_N = config.NUM_INPUT_NEURONS
config.BRAIN_REGIONS = [
    {"name": "thalamus",       "sensor_indices": list(range(_N)), "size": 48,  "max_size": 64,  "kwta_ratio": 0.30},
    {"name": "sensory_food",   "sensor_indices": [],              "size": 32,  "max_size": 48,  "kwta_ratio": 0.20},
    {"name": "sensory_poison", "sensor_indices": [],              "size": 32,  "max_size": 48,  "kwta_ratio": 0.20},
    {"name": "sensory_wall",   "sensor_indices": [],              "size": 32,  "max_size": 48,  "kwta_ratio": 0.20},
    {"name": "association",    "sensor_indices": [],              "size": 64,  "max_size": 96,  "kwta_ratio": 0.15},
    {"name": "motor",          "sensor_indices": [],              "size": 32,  "max_size": 48,  "kwta_ratio": 0.25, "output": True},
]
config.NUM_BLOCKS = len(config.BRAIN_REGIONS)
config.BLOCK_SIZES = [r["size"] for r in config.BRAIN_REGIONS]
config.BLOCK_MAX_SIZES = [r["max_size"] for r in config.BRAIN_REGIONS]
config.NUM_HIDDEN_NEURONS = sum(config.BLOCK_SIZES)
config.MAX_HIDDEN_NEURONS = sum(config.BLOCK_MAX_SIZES)
config.INITIAL_HIDDEN_NEURONS = config.NUM_HIDDEN_NEURONS
config.BLOCK_SIZE = max(config.BLOCK_SIZES)
config.BLOCK_MAX_SIZE = max(config.BLOCK_MAX_SIZES)
config.KWTA_K = max(5, config.NUM_HIDDEN_NEURONS // 8)

import importlib
import brain as brain_mod; importlib.reload(brain_mod)
import brain_sparse as bs_mod; importlib.reload(bs_mod)
from brain_region_tree import BrainRegionTree, RegionNode
from distributed_brain import DeviceManager, CrossDeviceRouter

device = config.DEVICE
print(f"设备: {device}")

passed = 0
total = 0
def check(name, cond, detail=""):
    global passed, total
    total += 1
    if cond:
        passed += 1
        print(f"  [PASS] {name}")
    else:
        print(f"  [FAIL] {name} — {detail}")

# ═══ Phase 4: BrainRegionTree 与 brain_sparse 集成 ═══
print("\n[Phase 4] BrainRegionTree 与 brain_sparse 集成")
brain = bs_mod.SNNBrainSparse(device=device)
tree = BrainRegionTree.from_config(
    config.BRAIN_REGIONS, device,
    brain.block_start, brain.block_n_active,
)
check("树构建成功", tree.num_leaves == 6)

# 运行 20 步，记录 spike patterns 到脑区树
for _ in range(20):
    x = torch.rand(config.NUM_INPUT_NEURONS, device=device)
    action, stats = brain.step(x)
    # 将 spike 记录到对应脑区节点
    for leaf in tree.get_leaves():
        ids = leaf.neuron_ids
        spike_slice = brain.spike_hidden[ids].detach()
        leaf.record_pattern(spike_slice)
        # 模拟饱和度（用 spike 率近似）
        sat = spike_slice.mean().item()
        leaf.record_saturation(sat)

check("20 步后所有叶子有 pattern", all(len(l._pattern_buffer) > 0 for l in tree.get_leaves()))
print(f"  {tree.summary()}")

# ═══ Phase 5: DeviceManager + CrossDeviceRouter ═══
print("\n[Phase 5] DeviceManager + CrossDeviceRouter")
dm = DeviceManager(devices=[device])
for leaf in tree.get_leaves():
    dm.assign_device(leaf.name, neuron_count=leaf.size)
check("设备分配完成", len(dm.region_device_map) == 6)

router = CrossDeviceRouter(dm)
spikes = torch.rand(48, device=device)
routed = router.route_spikes(spikes, "thalamus", "motor")
check("spike 路由成功", routed.shape == spikes.shape)
check("同设备零拷贝", router.stats["cross_device_transfers"] == 0)

# 批量路由
spike_dict = {
    "thalamus": torch.rand(48, device=device),
    "sensory_food": torch.rand(32, device=device),
}
routed_dict = router.batch_route(spike_dict, "association")
check("批量路由成功", len(routed_dict) == 2)
print(dm.summary())

# ═══ Phase 6: 综合长跑测试 ═══
print("\n[Phase 6] 50 步 step + apply_reward + memory_prediction 综合")
brain = bs_mod.SNNBrainSparse(device=device)
t0 = time.perf_counter()
total_mem_pred_norm = 0.0
for step_i in range(50):
    x = torch.rand(config.NUM_INPUT_NEURONS, device=device)
    action, stats = brain.step(x)
    if hasattr(brain, 'memory_prediction'):
        total_mem_pred_norm += brain.memory_prediction.norm().item()
    if step_i % 10 == 0:
        change = brain.apply_reward(0.5 if step_i % 20 == 0 else -0.3)
torch.cuda.synchronize()
elapsed = time.perf_counter() - t0

check("50 步完成", True)
check(f"有 memory_prediction", hasattr(brain, 'memory_prediction'))
check(f"memory_pred 非全零", total_mem_pred_norm > 0,
      f"total_norm={total_mem_pred_norm:.4f}")
check("synapse_nnz in stats", "synapse_nnz" in stats)
check("synapse_utilization in stats", "synapse_utilization" in stats)
print(f"  50 步耗时: {elapsed:.3f}s ({elapsed/50*1000:.1f}ms/step)")
print(f"  n_active={stats['n_active_neurons']} nnz={stats['synapse_nnz']}")
print(f"  memory_prediction norm={total_mem_pred_norm:.4f}")

# ═══ 总结 ═══
print(f"\n{'='*60}")
print(f"通过: {passed}/{total}")
if passed == total:
    print("✅ Phase 4+5+6 综合集成测试全部通过！")
else:
    print(f"❌ {total - passed} 个测试失败")
print(f"{'='*60}")
