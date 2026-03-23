#!/usr/bin/env python3
"""Phase 2 独立实验 — 无对照组，直接跑脑区拓扑架构

用法:
    python3 experiment_phase2.py --episodes 500 --seed 42
"""
import argparse
import time
import torch
import numpy as np

from config import (
    DEVICE, MAX_STEPS, NUM_EPISODES,
    WORLD_WIDTH, WORLD_HEIGHT,
    BRAIN_REGIONS, REGION_CONNECTIONS,
    NEURONS_PER_GROWTH,
)
from brain import SNNBrain
from world import World
from worm import Worm


def run_experiment(episodes: int, max_steps: int, seed: int):
    """执行 Phase 2 独立实验"""
    torch.manual_seed(seed)
    np.random.seed(seed)

    world = World()
    brain = SNNBrain()
    worm = Worm(world, brain)

    region_names = brain.region_names
    print(f"\n{'='*60}")
    print(f"  Phase 2 独立实验 — {len(BRAIN_REGIONS)} 脑区拓扑架构")
    print(f"{'='*60}")
    print(f"  回合: {episodes} x {max_steps} 最大步")
    print(f"  世界: {WORLD_WIDTH}x{WORLD_HEIGHT}")
    print(f"  脑区: {region_names}")
    print(f"  连接: {len(REGION_CONNECTIONS)} 条")
    print(f"  神经元: {brain.n_active} (max {brain.n_max})")
    print(f"  设备: {DEVICE} | 种子: {seed}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'='*60}\n")

    records = []
    exp_start = time.perf_counter()

    for ep in range(1, episodes + 1):
        world.set_season(ep)
        world.reset()
        worm.reset()

        ep_start = time.perf_counter()

        for step in range(max_steps):
            if not worm.alive:
                break
            worm.step()

        summary = worm.get_episode_summary()
        ep_time = time.perf_counter() - ep_start

        # 神经发生
        grew_msg = ""
        if brain.should_grow():
            for b in range(brain.num_blocks):
                if brain._should_grow_block(b):
                    grown = brain.grow_neurons(NEURONS_PER_GROWTH, block_idx=b)
                    if grown > 0:
                        grew_msg += f" GROW+{grown}"

        # 修剪
        if brain.should_prune():
            pruned = brain.prune_neurons()
            if pruned > 0:
                grew_msg += f" PRUNE-{pruned}"

        records.append({**summary, 'time': ep_time})

        if ep <= 5 or ep % 50 == 0 or ep == episodes:
            blocks_str = ','.join(str(n) for n in brain.block_n_active)
            print(f"  Ep {ep:4d}/{episodes} | "
                  f"{summary.get('steps_survived',0):4d}st | "
                  f"{summary.get('food_eaten',0):2d}f {summary.get('poison_eaten',0):2d}p | "
                  f"eff={summary.get('food_efficiency',0):.4f} | "
                  f"n={brain.n_active} [{blocks_str}] | "
                  f"{ep_time:.1f}s{grew_msg}")

    total_time = time.perf_counter() - exp_start

    print(f"\n{'='*60}")
    print(f"  完成 — {total_time:.1f}s ({total_time/60:.1f}min)")
    print(f"  速度: {total_time/episodes:.2f}s/ep")
    last_50 = records[-min(50, len(records)):]
    avg_eff = np.mean([r.get('food_efficiency', 0) for r in last_50])
    avg_food = np.mean([r.get('food_eaten', 0) for r in last_50])
    print(f"  后50轮平均: eff={avg_eff:.4f}, food={avg_food:.1f}")
    print(f"  最终神经元: {brain.n_active}")
    print(f"{'='*60}")

    return records


def main():
    parser = argparse.ArgumentParser(description='Phase 2 独立实验')
    parser.add_argument('--episodes', type=int, default=NUM_EPISODES)
    parser.add_argument('--max-steps', type=int, default=MAX_STEPS)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    run_experiment(args.episodes, args.max_steps, args.seed)


if __name__ == '__main__':
    main()
