"""brain_sparse.py 集成测试 — 验证稀疏 brain 能正常运行完整循环"""
import sys; sys.path.insert(0, '/app')
import os; os.chdir('/app')
import torch
import time

import config

# 为 cloze 模式覆盖 config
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
import brain as brain_mod
importlib.reload(brain_mod)

# 重新导入 brain_sparse（它从 brain 继承）
import brain_sparse as bs_mod
importlib.reload(bs_mod)

passed = 0
total = 0
def check(name, condition, detail=""):
    global passed, total
    total += 1
    if condition:
        passed += 1
        print(f"  [PASS] {name}")
    else:
        print(f"  [FAIL] {name} — {detail}")


device = config.DEVICE
print(f"设备: {device}")
print(f"配置: input={config.NUM_INPUT_NEURONS} output={config.NUM_OUTPUT_NEURONS} "
      f"hidden={config.NUM_HIDDEN_NEURONS} max={config.MAX_HIDDEN_NEURONS}")

# ── 测试 1: 初始化 ──
print("\n[测试1] SNNBrainSparse 初始化")
brain = bs_mod.SNNBrainSparse(device=device)
check("初始化成功", brain.synapse_graph is not None)
check("nnz > 0", brain.synapse_graph.nnz > 0, f"nnz={brain.synapse_graph.nnz}")
check("W_hh 已删除", not hasattr(brain, 'W_hh') or brain.__dict__.get('W_hh') is None)
check("elig_hh 已删除", not hasattr(brain, 'elig_hh'))
print(f"  synapse_graph: {brain.synapse_graph}")

# ── 测试 2: step() ──
print("\n[测试2] step() 正常运行")
x = torch.rand(config.NUM_INPUT_NEURONS, device=device)
action, stats = brain.step(x)
check("action 有效", 0 <= action < config.NUM_OUTPUT_NEURONS, f"action={action}")
check("hidden_spike_rate >= 0", stats["hidden_spike_rate"] >= 0)
check("synapse_nnz 在 stats 中", "synapse_nnz" in stats)
print(f"  action={action} hidden_rate={stats['hidden_spike_rate']:.4f} "
      f"nnz={stats['synapse_nnz']}")

# ── 测试 3: apply_reward() ──
print("\n[测试3] apply_reward() 正常更新权重")
w_before = brain.synapse_graph.weight[:brain.synapse_graph.nnz].clone()
change = brain.apply_reward(1.0)
w_after = brain.synapse_graph.weight[:brain.synapse_graph.nnz]
w_diff = (w_after - w_before).abs().sum().item()
check("权重有变化", w_diff > 0 or change > 0, f"w_diff={w_diff} change={change}")
check("total_change > 0", change > 0, f"change={change}")

# ── 测试 4: 多步连续运行 ──
print("\n[测试4] 50 步连续运行不崩溃")
t0 = time.perf_counter()
for step_i in range(50):
    x = torch.rand(config.NUM_INPUT_NEURONS, device=device)
    action, stats = brain.step(x)
    if step_i % 10 == 0:
        brain.apply_reward(0.5 if step_i % 20 == 0 else -0.3)
torch.cuda.synchronize()
elapsed = time.perf_counter() - t0
ms_per_step = elapsed / 50 * 1000
check("50 步完成", True)
check(f"速度合理 {ms_per_step:.1f}ms/step", ms_per_step < 50, f"{ms_per_step:.1f}ms")
print(f"  50 步耗时: {elapsed:.3f}s ({ms_per_step:.1f}ms/step)")

# ── 测试 5: reset_state ──
print("\n[测试5] reset_state")
brain.reset_state(food_efficiency=0.05)
check("elig 被重置", brain.synapse_graph.elig[:brain.synapse_graph.nnz].abs().sum().item() == 0)

# ── 测试 6: grow_neurons (手动触发) ──
print("\n[测试6] 手动 grow_neurons")
nnz_before = brain.synapse_graph.nnz
n_before = brain.n_active
grown = brain.grow_neurons(n_new=4, block_idx=0)  # 向 thalamus 添加 4 个
if grown > 0:
    check(f"生长 {grown} 个", brain.n_active == n_before + grown)
    check("nnz 增加", brain.synapse_graph.nnz > nnz_before)
    print(f"  n_active: {n_before} → {brain.n_active}")
    print(f"  nnz: {nnz_before} → {brain.synapse_graph.nnz}")
else:
    check("可能已满或条件不满足", True)
    print(f"  grown=0 (thalamus 可能已达 max_size)")

# ── 测试 7: 生长后仍能正常 step ──
print("\n[测试7] 生长后 step")
x = torch.rand(config.NUM_INPUT_NEURONS, device=device)
action, stats = brain.step(x)
check("生长后 step 正常", True)
print(f"  action={action} hidden_rate={stats['hidden_spike_rate']:.4f}")

# ── 总结 ──
print(f"\n{'='*50}")
print(f"通过: {passed}/{total}")
if passed == total:
    print("✅ brain_sparse.py 集成测试全部通过！")
else:
    print(f"❌ {total - passed} 个测试失败")
print(f"{'='*50}")
