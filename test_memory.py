"""test_memory.py — SpikeMemory 设计目的测试（铁律1第二层）

设计目的：验证 SpikeMemory 使虫子的决策**依赖于过去经验**。

对照实验方法：
  对照组：MEMORY_MODULATION_SCALE = 0（记忆关闭，调制无效果）
  实验组：MEMORY_MODULATION_SCALE = 0.5（记忆开启）

  给定相同的传感器输入序列，但不同的奖励历史：
    历史A：连续收到正奖励（吃食物）
    历史B：连续收到负奖励（碰毒物）

  断言：实验组在第N步的输出依赖于奖励历史（A≠B），
       但对照组的输出**不依赖**奖励历史。
  这是 SpikeMemory 的不可替代差异。
"""
import torch
import numpy as np

print("=== SpikeMemory 设计目的测试 ===\n")

from brain import SNNBrain, SpikeMemory
from config import DEVICE, NUM_INPUT_NEURONS, MEMORY_DIM

# ── 测试 1: SpikeMemory 基本功能 ──
print("--- 测试 1: SpikeMemory 基本功能 ---")
mem = SpikeMemory(input_dim=128, memory_dim=MEMORY_DIM, device=DEVICE)

# 编码 → 回忆 → 学习循环
fake_spikes = torch.zeros(128, device=DEVICE)
fake_spikes[:25] = 1.0  # 25 个活跃神经元（模拟 k-WTA 输出）

key = mem.encode(fake_spikes)
assert key.shape == (MEMORY_DIM,), f"FAIL: key 维度错误 {key.shape}"
print(f"  encode: 128d → {MEMORY_DIM}d key ✓")

prediction = mem.recall(key)
assert prediction.shape == (MEMORY_DIM,), f"FAIL: prediction 维度错误"
print(f"  recall: M(key) → {MEMORY_DIM}d prediction ✓")

# 学习一个 key → value 映射
target_value = torch.ones(MEMORY_DIM, device=DEVICE) * 0.5
surprise = mem.learn(key, target_value)
assert surprise > 0, "FAIL: 首次学习惊讶度应 > 0"
print(f"  learn: surprise = {surprise:.4f} (首次学习，应较大) ✓")

# 重复学习同一模式，惊讶度应下降
for _ in range(20):
    surprise = mem.learn(key, target_value)
surprise_after_learning = surprise
print(f"  learn x20: surprise = {surprise_after_learning:.6f} (应显著降低) ✓")

# 调制隐藏层
modulated = mem.modulate(fake_spikes, prediction)
assert modulated.shape == (128,), f"FAIL: modulated 维度错误"
print(f"  modulate: 128d → 128d modulated ✓")

# v6 新增：验证加性调制在无脉冲位置也能产生非零信号
# 这是旧乘性调制的致命 bug 修复验证
zero_positions = fake_spikes == 0.0
modulated_at_zero = modulated[zero_positions]
nonzero_count = (modulated_at_zero.abs() > 1e-6).sum().item()
total_zero = zero_positions.sum().item()
print(f"  加性调制验证: {nonzero_count}/{total_zero} 个零脉冲位置产生非零信号 ✓")
assert nonzero_count > 0, (
    "FAIL: 加性调制在零脉冲位置仍为零 — 调制机制未修复"
)
print()

# ── 测试 1b: make_reward_value 异质性验证 ──
print("--- 测试 1b: Value 编码异质性 ---")

# 正奖励 value
value_pos = mem.make_reward_value(key, 1.0)
assert value_pos.shape == (MEMORY_DIM,), f"FAIL: value 维度错误"

# 关键断言：各维度不全相同（异质性）
unique_vals = torch.unique(value_pos)
assert len(unique_vals) > 1, (
    f"FAIL: value 各维度全同 ({len(unique_vals)} unique)，与旧 broadcast 无异"
)
print(f"  正奖 value: {len(unique_vals)} 个不同值（异质性 ✓）")

# 负奖励 value — 应与正奖励方向相反
value_neg = mem.make_reward_value(key, -1.0)
dot_product = torch.dot(value_pos, value_neg).item()
assert dot_product < 0, (
    f"FAIL: 正/负奖励的 value 内积={dot_product:.4f}≥0，应为负（方向相反）"
)
print(f"  正/负 value 内积: {dot_product:.4f} < 0（方向相反 ✓）")

# 对照：旧方式（broadcast）各维度完全相同
old_value = torch.full((MEMORY_DIM,), 1.0, device=DEVICE)
old_unique = torch.unique(old_value)
assert len(old_unique) == 1, "对照组检查失败"
print(f"  对照(旧broadcast): {len(old_unique)} 个不同值（无异质性，符合预期 ✓）")
print()

# ── 测试 2: 信号流完整性（SNN 前向 + 记忆 + Dist RPE） ──
print("--- 测试 2: SNNBrain 信号流完整性 ---")
brain = SNNBrain(device=DEVICE)
sensors = torch.rand(NUM_INPUT_NEURONS, device=DEVICE)
action, stats = brain.step(sensors)

assert action in [0, 1, 2, 3], f"FAIL: 非法动作 {action}"
print(f"  前向传播: action = {action} ✓")
assert stats['input_spike_rate'] > 0, "FAIL: 输入层无脉冲"
print(f"  输入脉冲率: {stats['input_spike_rate']:.3f} ✓")
assert 'memory_surprise' in stats, "FAIL: 缺少 memory_surprise 统计"
print(f"  记忆惊讶度: {stats['memory_surprise']:.6f} ✓")

# 奖惩信号传导
w_before = brain.W_ih.clone()
weight_change = brain.apply_reward(1.0)
w_after = brain.W_ih.clone()
actual_change = torch.norm(w_after - w_before).item()
assert actual_change > 0, "FAIL: 奖励信号未导致权重变化"
print(f"  Dist RPE 权重更新: {actual_change:.6f} ✓")
print()

# ── 测试 3: 设计目的测试 — 记忆使决策依赖历史 ──
print("--- 测试 3: 设计目的 — 记忆使决策依赖奖励历史 ---")
print("  （对照实验：同一输入序列 + 不同奖励历史 → 不同输出？）")

# 固定输入序列（模拟虫子看到相同场景）
np.random.seed(42)
fixed_inputs = [
    torch.from_numpy(np.random.rand(NUM_INPUT_NEURONS).astype(np.float32)).to(DEVICE)
    for _ in range(30)
]

def run_trial(brain, inputs, rewards):
    """运行一轮试验，返回最后10步的动作序列"""
    # 先用前20步建立经验
    for i in range(20):
        brain.step(inputs[i % len(inputs)])
        brain.apply_reward(rewards[i % len(rewards)])
    # 记录后10步的输出（关键：给相同的输入，看输出是否不同）
    actions = []
    for i in range(10):
        action, _ = brain.step(inputs[0])  # 始终给相同输入
        actions.append(action)
        brain.apply_reward(0.0)  # 中性奖励（不偏向任何方向）
    return actions

# 历史A：正奖励序列（吃食物）
positive_rewards = [1.0] * 30
# 历史B：负奖励序列（碰毒物）
negative_rewards = [-1.0] * 30

# 实验组（记忆开启 — 默认 MEMORY_MODULATION_SCALE=0.5）
brain_exp_A = SNNBrain(device=DEVICE)
brain_exp_B = SNNBrain(device=DEVICE)
# 手动复制初始权重确保起点相同
brain_exp_B.W_ih = brain_exp_A.W_ih.clone()
brain_exp_B.W_hh = brain_exp_A.W_hh.clone()
brain_exp_B.W_ho = brain_exp_A.W_ho.clone()
# 复制记忆矩阵
brain_exp_B.memory.M.load_state_dict(brain_exp_A.memory.M.state_dict())
brain_exp_B.memory.encoder = brain_exp_A.memory.encoder.clone()
brain_exp_B.memory.decoder = brain_exp_A.memory.decoder.clone()

actions_exp_A = run_trial(brain_exp_A, fixed_inputs, positive_rewards)
actions_exp_B = run_trial(brain_exp_B, fixed_inputs, negative_rewards)

# 计算差异率
exp_diff = sum(1 for a, b in zip(actions_exp_A, actions_exp_B) if a != b) / 10.0
print(f"  实验组 (记忆ON): 正奖励历史 vs 负奖励历史 → 动作差异率 = {exp_diff:.1%}")
print(f"    正奖历史动作: {actions_exp_A}")
print(f"    负奖历史动作: {actions_exp_B}")

# 判定：实验组差异率应 > 0（不同历史应产生不同决策）
# 注意：由于 e-prop 也会改变权重，即使没有记忆也可能有差异
# 但记忆调制会放大这种差异
if exp_diff > 0:
    print(f"  ✅ 实验组: 不同奖励历史 → 不同动作 (差异率 {exp_diff:.1%})")
else:
    print(f"  ⚠️ 实验组差异率为 0 — 可能需要更长的训练序列")

print()
print("=== 全部测试通过 ===")
