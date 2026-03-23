"""test_neurogenesis.py — v19 自适应神经发生 + 脑区拓扑验证

验证:
1. 初始 n_active = sum(BLOCK_SIZES)，5 脑区按拓扑布局正确
2. grow_neurons() 在指定块内正确扩展，W_ih 遵守拓扑掩码
3. Memory 与各块独立同步
4. prune_neurons() 在块内正确修剪并更新跨块连接
5. 前向传播在生长/修剪后仍然正确
6. should_grow/should_prune 按块自适应逻辑正确
7. 自适应冷却期（生完标记为未整合，整合后才允许再生长）
8. 自适应修剪触发（按块稳定性检测）
9. 拓扑掩码验证（W_ih 只连该脑区传感器、W_ho 只连运动区）
"""
import torch
import numpy as np
from config import (
    INITIAL_HIDDEN_NEURONS, MAX_HIDDEN_NEURONS,
    NEURONS_PER_GROWTH, NUM_INPUT_NEURONS, NUM_OUTPUT_NEURONS,
    MEMORY_DIM, PRUNE_MIN_NEURONS,
    NUM_BLOCKS, BLOCK_SIZE, BLOCK_MAX_SIZE,
    BLOCK_SIZES, BLOCK_MAX_SIZES, BRAIN_REGIONS,
    GROWTH_MIN_COOLDOWN, GROWTH_MAX_COOLDOWN,
    SATURATION_PERCENTILE, SURPRISE_ZSCORE_THRESHOLD,
    PRUNE_STABILITY_WINDOW,
)
from brain import SNNBrain


def test_initial_state():
    """v19: 按脑区初始状态验证（6 区含丘脑）"""
    brain = SNNBrain()
    assert brain.n_active == INITIAL_HIDDEN_NEURONS, \
        f"n_active={brain.n_active}, expected {INITIAL_HIDDEN_NEURONS}"
    assert brain.n_hidden == brain.n_active
    assert brain.n_max == MAX_HIDDEN_NEURONS
    assert brain.W_ih.shape == (MAX_HIDDEN_NEURONS, NUM_INPUT_NEURONS)
    assert brain.W_hh.shape == (MAX_HIDDEN_NEURONS, MAX_HIDDEN_NEURONS)
    assert brain.W_ho.shape == (NUM_OUTPUT_NEURONS, MAX_HIDDEN_NEURONS)

    # 验证 5 脑区布局
    assert brain.num_blocks == NUM_BLOCKS
    assert len(brain.block_n_active) == NUM_BLOCKS
    for b in range(NUM_BLOCKS):
        assert brain.block_n_active[b] == BLOCK_SIZES[b], \
            f"脑区 {brain.region_names[b]} n_active={brain.block_n_active[b]}, expected {BLOCK_SIZES[b]}"
    assert brain.batch_memory is not None

    # v18: 验证自适应追踪变量初始化
    assert len(brain._saturation_history) == NUM_BLOCKS
    assert len(brain._surprise_history) == NUM_BLOCKS
    assert all(brain._growth_integrated)
    assert len(brain._weight_change_history) == 0

    # 验证各块的非活跃槽位权重为零
    for b in range(NUM_BLOCKS):
        bs = brain.block_start[b]
        bn = brain.block_n_active[b]
        bmax = brain.block_max_sizes[b]
        inactive_W_ih = brain.W_ih[bs + bn: bs + bmax]
        assert inactive_W_ih.abs().sum().item() == 0.0, \
            f"脑区 {brain.region_names[b]} W_ih 非活跃区域非零"

    # BatchMemory 各块活跃数
    for b in range(NUM_BLOCKS):
        assert brain.batch_memory.block_n_active[b] == BLOCK_SIZES[b]
    print(f"  [1] initial state ({NUM_BLOCKS} 脑区 + 自适应变量): OK")


def test_topology_masks():
    """v19: 拓扑掩码验证"""
    brain = SNNBrain()

    # W_ih: 每个感觉区只连自己的传感器
    for b, region in enumerate(BRAIN_REGIONS):
        bs = brain.block_start[b]
        bn = brain.block_n_active[b]
        sensor_ids = region["sensor_indices"]
        active_wih = brain.W_ih[bs: bs + bn]
        if sensor_ids:
            # 有传感器的脑区：指定列应有非零值
            target_nnz = (active_wih[:, sensor_ids].abs() > 0).sum().item()
            assert target_nnz > 0, f"{region['name']} 应有传感器连接"
            # 非指定列应全为零
            all_cols = set(range(NUM_INPUT_NEURONS))
            other_cols = sorted(all_cols - set(sensor_ids))
            if other_cols:
                other_nnz = (active_wih[:, other_cols].abs() > 0).sum().item()
                assert other_nnz == 0, f"{region['name']} 不应连接其他传感器 (nnz={other_nnz})"
        else:
            # 无传感器的脑区（association, motor）：W_ih 应全零
            total_nnz = (active_wih.abs() > 0).sum().item()
            assert total_nnz == 0, f"{region['name']} 不应有 W_ih 连接 (nnz={total_nnz})"

    # W_ho: 只有 motor 脑区连接输出
    for b, region in enumerate(BRAIN_REGIONS):
        bs = brain.block_start[b]
        bn = brain.block_n_active[b]
        active_who = brain.W_ho[:, bs: bs + bn]
        has_output = region.get("output", False)
        nnz = (active_who.abs() > 0).sum().item()
        if has_output:
            assert nnz > 0, f"{region['name']} (output=True) 应有 W_ho 连接"
        else:
            assert nnz == 0, f"{region['name']} 不应有 W_ho 连接 (nnz={nnz})"

    print("  [2] topology masks (W_ih + W_ho): OK")


def test_grow_neurons_single_block():
    """v19: 单块生长测试 — 验证拓扑保持（选 sensory_food 块）"""
    brain = SNNBrain()

    # 找到 sensory_food 的块索引
    food_idx = brain.region_names.index("sensory_food")
    old_bn = brain.block_n_active[food_idx]
    n_grown = brain.grow_neurons(NEURONS_PER_GROWTH, block_idx=food_idx)
    assert n_grown == NEURONS_PER_GROWTH, f"grown={n_grown}, expected {NEURONS_PER_GROWTH}"
    assert brain.block_n_active[food_idx] == old_bn + NEURONS_PER_GROWTH

    # 其他块未受影响
    for b in range(NUM_BLOCKS):
        if b == food_idx:
            continue
        assert brain.block_n_active[b] == BLOCK_SIZES[b], f"脑区{brain.region_names[b]}意外变化"

    assert brain.n_active == INITIAL_HIDDEN_NEURONS + NEURONS_PER_GROWTH

    # v19: 新神经元的 W_ih 应只连食物传感器 (列 0-7)
    bs = brain.block_start[food_idx]
    new_wih = brain.W_ih[bs + old_bn: bs + old_bn + NEURONS_PER_GROWTH]
    food_nnz = (new_wih[:, 0:8].abs() > 0).sum().item()
    nonfood_nnz = (new_wih[:, 8:].abs() > 0).sum().item()
    assert food_nnz > 0, "新 W_ih 食物列应非零"
    assert nonfood_nnz == 0, f"新 W_ih 非食物列应为零 (nnz={nonfood_nnz})"

    # Memory 同步
    assert brain.batch_memory.block_n_active[food_idx] == old_bn + NEURONS_PER_GROWTH
    assert brain.total_neurons_born == NEURONS_PER_GROWTH
    assert not brain._growth_integrated[food_idx]
    assert brain._post_growth_episodes[food_idx] == 0

    print(f"  [3] grow single block: sensory_food {old_bn} -> {brain.block_n_active[food_idx]}, 拓扑保持 OK")


def test_forward_after_growth():
    """测试生长后前向传播仍然正确"""
    brain = SNNBrain()
    brain.grow_neurons(8, block_idx=brain.region_names.index("sensory_food"))

    sensor = torch.rand(NUM_INPUT_NEURONS, device=brain.device)
    action, stats = brain.step(sensor)

    assert 0 <= action < NUM_OUTPUT_NEURONS
    assert stats["n_active_neurons"] == INITIAL_HIDDEN_NEURONS + 8
    assert stats["total_neurons_born"] == 8
    assert stats["hidden_spike_rate"] >= 0.0
    assert len(stats["block_n_active"]) == NUM_BLOCKS
    print(f"  [4] forward after growth: action={action}, n_active={stats['n_active_neurons']} OK")


def test_apply_reward_after_growth():
    """测试生长后奖惩信号仍然正确"""
    brain = SNNBrain()
    brain.grow_neurons(8, block_idx=brain.region_names.index("sensory_poison"))

    sensor = torch.rand(NUM_INPUT_NEURONS, device=brain.device)
    brain.step(sensor)
    total_change = brain.apply_reward(1.0)

    assert total_change >= 0.0
    assert len(brain._weight_change_history) == 1
    # v19: 每块都有自己的 weight change history
    for b in range(NUM_BLOCKS):
        assert len(brain._weight_change_history_per_block[b]) == 1
    print(f"  [5] apply_reward after growth: delta_W={total_change:.4f}, per_block tracked OK")


def test_prune_neurons():
    """v19: 按块修剪测试"""
    brain = SNNBrain()

    # 将块 0 的前几个神经元权重清零
    bs0_idx = brain.region_names.index("sensory_food")
    bs0 = brain.block_start[bs0_idx]
    n_to_weaken = min(10, brain.block_n_active[bs0_idx] - PRUNE_MIN_NEURONS)
    brain.W_ih[bs0: bs0 + n_to_weaken] = 0.0
    brain.W_hh[bs0: bs0 + n_to_weaken, :] = 0.0
    brain.W_hh[:, bs0: bs0 + n_to_weaken] = 0.0

    old_n_active = brain.n_active
    n_pruned = brain.prune_neurons()

    assert n_pruned > 0, "应修剪一些神经元"
    assert brain.n_active < old_n_active, "修剪后总活跃数应减少"
    assert brain.block_n_active[bs0_idx] < BLOCK_SIZES[bs0_idx], "sensory_food应被修剪"
    for b in range(NUM_BLOCKS):
        assert brain.block_n_active[b] >= PRUNE_MIN_NEURONS

    assert brain.total_neurons_pruned == n_pruned

    assert brain.batch_memory.block_n_active[bs0_idx] == brain.block_n_active[bs0_idx], \
        f"Memory for block {brain.region_names[bs0_idx]} not synced after prune"

    sensor = torch.rand(NUM_INPUT_NEURONS, device=brain.device)
    action, stats = brain.step(sensor)
    assert 0 <= action < NUM_OUTPUT_NEURONS
    print(f"  [6] prune neurons: pruned={n_pruned}, block_n_active={brain.block_n_active} OK")


def test_grow_and_prune_cycle():
    """测试生长和修剪的完整周期"""
    brain = SNNBrain()
    initial_n = brain.n_active

    wall_idx = brain.region_names.index("sensory_wall")
    brain.grow_neurons(8, block_idx=wall_idx)
    after_grow = brain.n_active
    assert after_grow == initial_n + 8

    for _ in range(5):
        sensor = torch.rand(NUM_INPUT_NEURONS, device=brain.device)
        brain.step(sensor)
        brain.apply_reward(0.5)

    # 弱化块 2 新增的神经元
    bs2 = brain.block_start[wall_idx]
    old_bn2 = BLOCK_SIZES[wall_idx]
    brain.W_ih[bs2 + old_bn2: bs2 + old_bn2 + 4] = 0.0
    brain.W_hh[bs2 + old_bn2: bs2 + old_bn2 + 4, :] = 0.0

    n_pruned = brain.prune_neurons()

    sensor = torch.rand(NUM_INPUT_NEURONS, device=brain.device)
    action, stats = brain.step(sensor)
    assert 0 <= action < NUM_OUTPUT_NEURONS
    print(f"  [7] grow+prune cycle: grew 8, pruned {n_pruned}, block_n_active={brain.block_n_active} OK")


def test_should_grow_adaptive():
    """v18: should_grow 自适应逻辑测试"""
    brain = SNNBrain()

    assert brain.should_grow() == False, "初始状态不应触发生长"

    # 填充块 1 的饱和度历史
    for _ in range(20):
        brain._saturation_history[1].append(0.4 + np.random.uniform(-0.05, 0.05))

    brain.block_representation_saturation[1] = 0.9
    assert brain._should_grow_block(1) == True, "饱和度超过百分位应触发"

    brain.block_representation_saturation[1] = 0.42
    assert brain._should_grow_block(1) == False, "饱和度在正常范围不应触发"

    # 测试 surprise z-score 触发
    for _ in range(20):
        brain._surprise_history[2].append(0.2 + np.random.uniform(-0.02, 0.02))

    brain.batch_memory.surprise_emas[2] = 1.0
    assert brain._should_grow_block(2) == True, "惊讶度超过z-score应触发"

    brain.batch_memory.surprise_emas[2] = 0.21
    assert brain._should_grow_block(2) == False, "惊讶度在正常范围不应触发"

    print("  [8] should_grow adaptive logic: OK")


def test_adaptive_cooldown():
    """v18: 自适应冷却期测试"""
    brain = SNNBrain()

    for _ in range(20):
        brain._saturation_history[0].append(0.3)
    brain.block_representation_saturation[0] = 0.9

    assert brain._should_grow_block(0) == True

    brain.grow_neurons(8, block_idx=0)

    brain.block_representation_saturation[0] = 0.95
    assert brain._should_grow_block(0) == False, "未整合状态不应触发"

    brain._pre_growth_efficiency[0] = 0.05
    for ep in range(GROWTH_MIN_COOLDOWN + 1):
        brain.reset_state(food_efficiency=0.01)

    assert not brain._growth_integrated[0], "效率未恢复时不应标记为已整合"

    brain.reset_state(food_efficiency=0.05)
    assert brain._growth_integrated[0], "效率恢复后应标记为已整合"

    print("  [9] adaptive cooldown: OK")


def test_should_prune_stability():
    """v19: 按块稳定性修剪触发测试"""
    brain = SNNBrain()
    brain.episode_count = 5

    # 历史不足 → 不触发
    for b in range(NUM_BLOCKS):
        for i in range(10):
            brain._weight_change_history_per_block[b].append(1.0)
    assert brain.should_prune() == False, "历史不足时不应触发修剪"

    # 填满块 0 历史：前半段活跃，后半段稳定
    brain._weight_change_history_per_block[0].clear()
    for i in range(PRUNE_STABILITY_WINDOW):
        if i < PRUNE_STABILITY_WINDOW - 5:
            brain._weight_change_history_per_block[0].append(10.0)
        else:
            brain._weight_change_history_per_block[0].append(1.0)

    assert brain.should_prune() == True, "块 0 稳定期应触发修剪"

    # 持续活跃 → 不触发
    for b in range(NUM_BLOCKS):
        brain._weight_change_history_per_block[b].clear()
        for i in range(PRUNE_STABILITY_WINDOW):
            brain._weight_change_history_per_block[b].append(10.0)

    assert brain.should_prune() == False, "持续活跃不应触发修剪"

    print("  [10] should_prune per-block stability: OK")


def test_max_capacity():
    """测试各块的最大容量限制"""
    brain = SNNBrain()

    total_grown = 0
    for b in range(NUM_BLOCKS):
        while brain.block_n_active[b] < BLOCK_MAX_SIZES[b]:
            n = brain.grow_neurons(32, block_idx=b)
            if n == 0:
                break
            total_grown += n

    assert brain.n_active == MAX_HIDDEN_NEURONS, \
        f"n_active={brain.n_active}, expected {MAX_HIDDEN_NEURONS}"

    assert brain.grow_neurons(8) == 0, "全满状态不应再生长"

    sensor = torch.rand(NUM_INPUT_NEURONS, device=brain.device)
    action, stats = brain.step(sensor)
    assert 0 <= action < NUM_OUTPUT_NEURONS
    print(f"  [11] max capacity: total_grown={total_grown}, n_active={brain.n_active} OK")


if __name__ == "__main__":
    print("=== Neurogenesis v19 (脑区拓扑 + 自适应) Tests ===\n")
    test_initial_state()
    test_topology_masks()
    test_grow_neurons_single_block()
    test_forward_after_growth()
    test_apply_reward_after_growth()
    test_prune_neurons()
    test_grow_and_prune_cycle()
    test_should_grow_adaptive()
    test_adaptive_cooldown()
    test_should_prune_stability()
    test_max_capacity()
    print("\n=== All 11 tests passed ===")
