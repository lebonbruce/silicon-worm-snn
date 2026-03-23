"""
main.py — 主仿真循环入口

用法：
  python main.py                          # 默认运行（有显示器时打开窗口）
  python main.py --headless               # 无头模式（Docker / 无显示器）
  python main.py --episodes 100           # 运行 100 个回合
  python main.py --quiet                  # 静默模式（仅打印回合摘要）
  python main.py --save-metrics out.json  # 保存指标数据
"""

import argparse
import sys
import time
import torch

from config import (
    NUM_EPISODES, MAX_STEPS, DEVICE,
    NUM_INPUT_NEURONS, NUM_HIDDEN_NEURONS, NUM_OUTPUT_NEURONS,
)
from world import World
from brain import SNNBrain
from worm import Worm
from renderer import Renderer
from metrics import MetricsRecorder


def print_banner():
    """打印启动横幅"""
    print("\n" + "=" * 60)
    print("🐛 Silicon Worm — Phase 1: 2D Survival with GPU SNN")
    print("=" * 60)
    print(f"  Device:    {DEVICE}")
    print(f"  Neurons:   {NUM_INPUT_NEURONS}(in) + {NUM_HIDDEN_NEURONS}(hidden) + {NUM_OUTPUT_NEURONS}(out)")
    print(f"  Backend:   LIF (no-reset) + e-prop + Gumbel k-WTA")
    if torch.cuda.is_available():
        print(f"  GPU:       {torch.cuda.get_device_name(0)}")
    print("=" * 60 + "\n")


def run_simulation(
    num_episodes: int = NUM_EPISODES,
    max_steps: int = MAX_STEPS,
    headless: bool = False,
    quiet: bool = False,
    save_metrics: str = None,
    seed: int = 42,
):
    """主仿真循环

    Args:
        num_episodes: 总回合数
        max_steps: 每轮最大步数
        headless: 无头模式
        quiet: 静默模式
        save_metrics: 指标保存路径
        seed: 随机种子
    """
    # 初始化
    world = World(seed=seed)
    brain = SNNBrain(device=DEVICE)
    worm = Worm(world, brain)
    renderer = Renderer(headless=headless)
    metrics = MetricsRecorder()

    if not quiet:
        print_banner()

    # 计时
    sim_start = time.time()

    for episode in range(1, num_episodes + 1):
        # 重置世界和虫子（保留大脑权重）
        world.reset()
        worm.reset()

        episode_start = time.time()
        step_info = {}

        for step in range(max_steps):
            if not worm.alive:
                break

            # 执行一步
            step_info = worm.step()

            # 记录指标
            metrics.record_step(step_info)

            # 渲染（有头模式下）
            if not headless:
                should_continue = renderer.render(world, worm, step_info, episode)
                if not should_continue:
                    print("\n👋 用户退出")
                    renderer.close()
                    if save_metrics:
                        metrics.save(save_metrics)
                    return

        # 回合结束
        episode_summary = worm.get_episode_summary()
        metrics.end_episode(episode_summary)

        episode_time = time.time() - episode_start

        if not quiet:
            # 打印回合摘要
            s = episode_summary
            alive_icon = "💀" if s["survival_time"] < max_steps else "🏆"
            print(
                f"  Ep {episode:3d}/{num_episodes} │ "
                f"{alive_icon} {s['survival_time']:5d} steps │ "
                f"🟢 {s['food_eaten']:2d} food │ "
                f"🔴 {s['poison_hit']:2d} poison │ "
                f"⚡ {s['food_efficiency']:.4f} eff │ "
                f"⏱ {episode_time:.1f}s"
            )

    # 仿真结束
    total_time = time.time() - sim_start

    if not quiet:
        print(f"\n✅ 仿真完成！总耗时: {total_time:.1f}s")
        metrics.print_summary()

    # 保存指标
    if save_metrics:
        metrics.save(save_metrics)
        print(f"📁 指标已保存: {save_metrics}")

    # 生成学习曲线
    curve_path = save_metrics.replace(".json", "_curve.png") if save_metrics else "learning_curve.png"
    metrics.plot_learning_curve(curve_path)

    renderer.close()


def main():
    parser = argparse.ArgumentParser(description="Silicon Worm — Phase 1")
    parser.add_argument("--episodes", type=int, default=NUM_EPISODES,
                        help=f"回合数 (default: {NUM_EPISODES})")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS,
                        help=f"每轮最大步数 (default: {MAX_STEPS})")
    parser.add_argument("--headless", action="store_true",
                        help="无头模式（不打开窗口）")
    parser.add_argument("--quiet", action="store_true",
                        help="静默模式（仅打印摘要）")
    parser.add_argument("--save-metrics", type=str, default=None,
                        help="指标保存路径 (JSON)")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子 (default: 42)")

    args = parser.parse_args()

    run_simulation(
        num_episodes=args.episodes,
        max_steps=args.max_steps,
        headless=args.headless,
        quiet=args.quiet,
        save_metrics=args.save_metrics,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
