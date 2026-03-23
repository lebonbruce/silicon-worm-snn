"""
experiment_compare.py — Phase 1 vs Phase 2 对照实验（v5: 500 轮 × 2 组，季节性环境）

自动化流程：
  1. 用相同随机种子初始化 Phase 1 和 Phase 2 的 World
  2. 分别运行 500 轮仿真（headless 模式）
  3. 保存 output/phase1_metrics.json 和 output/phase2_metrics.json
  4. 生成 8 子图对比学习曲线 output/phase_comparison.png
  5. 输出统计摘要 + Welch t 检验

用法：
  python experiment_compare.py
  python experiment_compare.py --episodes 500 --seed 42
"""

import argparse
import json
import time
import os
import numpy as np
import torch
from pathlib import Path

from config import DEVICE, MAX_STEPS, NUM_INPUT_NEURONS, NUM_HIDDEN_NEURONS, NUM_OUTPUT_NEURONS, MAX_HIDDEN_NEURONS, INITIAL_HIDDEN_NEURONS
from world import World
from worm import Worm

# ═══════════════════════════════════════════════
#  实验参数
# ═══════════════════════════════════════════════
DEFAULT_EPISODES = 500
DEFAULT_SEED = 42
OUTPUT_DIR = Path("/app/output") if os.path.exists("/app") else Path("output")


def run_phase(phase_name: str, brain, num_episodes: int, max_steps: int, seed: int):
    """运行单个 phase 的完整实验

    Args:
        phase_name: "Phase 1" 或 "Phase 2"
        brain: SNNBrainPhase1 或 SNNBrain 实例
        num_episodes: 回合数
        max_steps: 每轮最大步数
        seed: 随机种子（World 用）

    Returns:
        episode_records: 每轮的指标记录列表
    """
    world = World(seed=seed)
    worm = Worm(world, brain)

    episode_records = []
    phase_start = time.time()

    print(f"\n{'='*60}")
    print(f"  🧪 {phase_name} 实验开始 — {num_episodes} 轮")
    print(f"  设备: {DEVICE} | 种子: {seed}")
    from config import TEMPORAL_MODE, SEASON_CYCLE_EPISODES
    if TEMPORAL_MODE:
        print(f"  时序模式: ✅ 启用 | 季节周期: {SEASON_CYCLE_EPISODES} 轮")
    print(f"{'='*60}\n")

    for episode in range(1, num_episodes + 1):
        # v5: 设置当前季节（必须在 reset 之前，使本轮食物初始分布反映季节）
        world.set_season(episode)
        world.reset()
        worm.reset()

        ep_start = time.time()
        step_hidden_rates = []
        step_weight_changes = []
        step_surprises = []

        for step in range(max_steps):
            if not worm.alive:
                break

            step_info = worm.step()
            brain_stats = step_info.get("brain_stats", {})
            step_hidden_rates.append(brain_stats.get("hidden_spike_rate", 0.0))
            step_weight_changes.append(step_info.get("weight_change", 0.0))
            step_surprises.append(brain_stats.get("memory_surprise", 0.0))

        # 回合结束汇总
        summary = worm.get_episode_summary()
        ep_time = time.time() - ep_start

        # v4：获取空间模式统计
        spatial_stats = world.get_spatial_stats()
        hotzone_food_ratio = spatial_stats.get("hotzone_food_ratio", 0.0)

        # v5：获取季节信息
        season_info = world.get_season_info()
        active_hotzones = season_info.get("active_hotzone_indices", [])

        record = {
            **summary,
            "mean_hidden_spike_rate": float(np.mean(step_hidden_rates)) if step_hidden_rates else 0.0,
            "mean_weight_change": float(np.mean(step_weight_changes)) if step_weight_changes else 0.0,
            "mean_memory_surprise": float(np.mean(step_surprises)) if step_surprises else 0.0,
            "poison_rate": summary["poison_hit"] / max(1, summary["survival_time"]),
            "hotzone_food_ratio": hotzone_food_ratio,
            # v5
            "active_hotzones": active_hotzones,
            "num_active_hotzones": len(active_hotzones),
            # v7: auto-growth tracking
            "n_active_neurons": getattr(brain, "n_active", NUM_HIDDEN_NEURONS),
            "total_neurons_born": getattr(brain, "total_neurons_born", 0),
            "total_neurons_pruned": getattr(brain, "total_neurons_pruned", 0),
            # v8: representation saturation
            "representation_saturation": getattr(brain, "representation_saturation", 0.0),
        }
        episode_records.append(record)

        # ── v7: 自动生长/修剪（只对支持该机制的 Phase 2 brain） ──
        growth_msg = ""
        if hasattr(brain, "should_grow") and brain.should_grow():
            n_grown = brain.grow_neurons()
            if n_grown > 0:
                growth_msg = f" | +{n_grown} neurons -> {brain.n_active}"
        if hasattr(brain, "should_prune") and brain.should_prune():
            n_pruned = brain.prune_neurons()
            if n_pruned > 0:
                growth_msg += f" | -{n_pruned} pruned -> {brain.n_active}"

        # 每 20 轮打印一次进度
        if episode % 20 == 0 or episode == 1:
            alive_icon = "dead" if summary["survival_time"] < max_steps else "alive"
            season_str = f"hz{active_hotzones}" if active_hotzones else ""
            n_active_str = f"n={brain.n_active}" if hasattr(brain, "n_active") else ""
            print(
                f"  [{phase_name}] Ep {episode:3d}/{num_episodes} | "
                f"{alive_icon} {summary['survival_time']:5d} steps | "
                f"{summary['food_eaten']:2d} food | "
                f"{summary['poison_hit']:2d} poison | "
                f"{summary['food_efficiency']:.4f} eff | "
                f"{season_str} | {n_active_str}{growth_msg} | "
                f"{ep_time:.1f}s"
            )
        elif growth_msg:
            # 有生长事件时额外打印
            sat = getattr(brain, "representation_saturation", 0.0)
            print(f"  [{phase_name}] Ep {episode:3d} GROWTH{growth_msg} sat={sat:.3f}")

    total_time = time.time() - phase_start
    final_n = brain.n_active if hasattr(brain, "n_active") else NUM_HIDDEN_NEURONS
    born = brain.total_neurons_born if hasattr(brain, "total_neurons_born") else 0
    pruned = brain.total_neurons_pruned if hasattr(brain, "total_neurons_pruned") else 0
    print(f"\n  {phase_name} done! {total_time:.1f}s | final n_active={final_n} born={born} pruned={pruned}")

    return episode_records


def save_metrics(records: list, filepath: Path):
    """保存指标到 JSON"""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"  📁 保存: {filepath}")


def statistical_comparison(p1_records: list, p2_records: list, metric_key: str, label: str):
    """对某个指标进行前后期 + 跨组 Welch t 检验

    Returns:
        summary_dict: 统计结果字典
    """
    from scipy import stats as sp_stats

    p1_vals = [r[metric_key] for r in p1_records]
    p2_vals = [r[metric_key] for r in p2_records]
    n = len(p1_vals)

    # 取后 20% 对比
    tail_n = max(1, n // 5)

    p1_early = p1_vals[:tail_n]
    p1_late = p1_vals[-tail_n:]
    p2_early = p2_vals[:tail_n]
    p2_late = p2_vals[-tail_n:]

    # Phase 内纵向对比（前 vs 后）
    _, p1_pval = sp_stats.ttest_ind(p1_early, p1_late, equal_var=False)
    _, p2_pval = sp_stats.ttest_ind(p2_early, p2_late, equal_var=False)

    # Phase 间横向对比（后期 P1 vs 后期 P2）
    _, cross_pval = sp_stats.ttest_ind(p1_late, p2_late, equal_var=False)

    result = {
        "metric": label,
        "p1_early_mean": float(np.mean(p1_early)),
        "p1_late_mean": float(np.mean(p1_late)),
        "p1_improvement": float(np.mean(p1_late)) / max(1e-9, float(np.mean(p1_early))),
        "p1_self_pval": float(p1_pval),
        "p2_early_mean": float(np.mean(p2_early)),
        "p2_late_mean": float(np.mean(p2_late)),
        "p2_improvement": float(np.mean(p2_late)) / max(1e-9, float(np.mean(p2_early))),
        "p2_self_pval": float(p2_pval),
        "cross_late_pval": float(cross_pval),
    }
    return result


def plot_comparison(p1_records: list, p2_records: list, save_path: Path):
    """生成 6 子图对比学习曲线"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    episodes = range(1, len(p1_records) + 1)
    window = 10  # 滑动平均窗口

    def moving_average(data, w):
        if len(data) < w:
            return list(range(1, len(data) + 1)), data
        kernel = np.ones(w) / w
        ma = np.convolve(data, kernel, mode="valid")
        x = list(range(w, len(data) + 1))
        return x, ma

    # 提取数据
    p1_survival = [r["survival_time"] for r in p1_records]
    p2_survival = [r["survival_time"] for r in p2_records]
    p1_food_eff = [r["food_efficiency"] for r in p1_records]
    p2_food_eff = [r["food_efficiency"] for r in p2_records]
    p1_poison_rate = [r["poison_rate"] for r in p1_records]
    p2_poison_rate = [r["poison_rate"] for r in p2_records]
    p1_spike = [r["mean_hidden_spike_rate"] for r in p1_records]
    p2_spike = [r["mean_hidden_spike_rate"] for r in p2_records]
    p1_weight = [r["mean_weight_change"] for r in p1_records]
    p2_weight = [r["mean_weight_change"] for r in p2_records]
    p2_surprise = [r["mean_memory_surprise"] for r in p2_records]

    # v4：新增热区觅食比例数据
    p1_hotzone = [r.get("hotzone_food_ratio", 0.0) for r in p1_records]
    p2_hotzone = [r.get("hotzone_food_ratio", 0.0) for r in p2_records]

    # v7: neuron count data
    p1_n_active = [r.get("n_active_neurons", NUM_HIDDEN_NEURONS) for r in p1_records]
    p2_n_active = [r.get("n_active_neurons", NUM_HIDDEN_NEURONS) for r in p2_records]

    fig, axes = plt.subplots(5, 2, figsize=(16, 30))
    fig.suptitle(
        f"Silicon Worm v7 — Phase 1 vs Phase 2 (Auto-Growth, {len(p1_records)} Episodes)",
        fontsize=18, fontweight="bold", y=0.98
    )

    colors = {"p1": "#3498db", "p2": "#e74c3c", "p1_ma": "#1a5276", "p2_ma": "#922b21"}

    def plot_metric(ax, p1_data, p2_data, ylabel, title):
        """标准化的对比子图绘制"""
        ax.plot(episodes, p1_data, color=colors["p1"], alpha=0.25, linewidth=0.8)
        ax.plot(episodes, p2_data, color=colors["p2"], alpha=0.25, linewidth=0.8)

        x1, ma1 = moving_average(p1_data, window)
        x2, ma2 = moving_average(p2_data, window)
        ax.plot(x1, ma1, color=colors["p1_ma"], linewidth=2.5, label=f"Phase 1 (MA{window})")
        ax.plot(x2, ma2, color=colors["p2_ma"], linewidth=2.5, label=f"Phase 2 (MA{window})")

        ax.set_xlabel("Episode", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(loc="best", fontsize=11)
        ax.grid(True, alpha=0.3)

    # 子图 1: 存活时间
    plot_metric(axes[0, 0], p1_survival, p2_survival,
                "Survival Time (steps)", "① Survival Time")

    # 子图 2: 食物效率
    plot_metric(axes[0, 1], p1_food_eff, p2_food_eff,
                "Food / Step", "② Food Efficiency")

    # 子图 3: 毒物命中率
    plot_metric(axes[1, 0], p1_poison_rate, p2_poison_rate,
                "Poison / Step", "③ Poison Hit Rate")

    # 子图 4: 隐藏层脉冲率
    plot_metric(axes[1, 1], p1_spike, p2_spike,
                "Mean Hidden Spike Rate", "④ Hidden Layer Activity")

    # 子图 5: 权重变化量
    plot_metric(axes[2, 0], p1_weight, p2_weight,
                "Mean |ΔW|", "⑤ Weight Update Magnitude")

    # 子图 6: Phase 2 记忆惊讶度（独占）
    ax = axes[2, 1]
    ax.plot(episodes, p2_surprise, color=colors["p2"], alpha=0.25, linewidth=0.8)
    x_s, ma_s = moving_average(p2_surprise, window)
    ax.plot(x_s, ma_s, color=colors["p2_ma"], linewidth=2.5, label=f"Phase 2 Memory Surprise (MA{window})")
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel("Memory Surprise (EMA)", fontsize=12)
    ax.set_title("⑥ Phase 2 — Memory Surprise", fontsize=14, fontweight="bold")
    ax.legend(loc="best", fontsize=11)
    ax.grid(True, alpha=0.3)

    # 子图 7: 热区觅食比例（v4 新增）
    plot_metric(axes[3, 0], p1_hotzone, p2_hotzone,
                "Hotzone Food Ratio", "⑦ Hotzone Food Ratio (Spatial Memory)")

    # 子图 8: v5 季节性时间线（热区旺季/淡季窗口标注）
    ax8 = axes[3, 1]
    from config import TEMPORAL_MODE as _TM, SEASON_CYCLE_EPISODES as _SCE, NUM_FOOD_HOTZONES as _NFH
    if _TM:
        cycle = _SCE
        n_zones = _NFH
        offset = cycle / max(1, n_zones)
        peak_dur = cycle * 0.4
        colors_hz = ['#2ecc71', '#e67e22', '#9b59b6']
        for i in range(min(n_zones, 3)):
            for cyc_start in range(0, len(p1_records), cycle):
                for ep in range(cycle):
                    phase = (ep + 1 + i * offset) % cycle
                    if phase < peak_dur:
                        ax8.axvspan(
                            cyc_start + ep + 1, cyc_start + ep + 2,
                            alpha=0.15, color=colors_hz[i],
                            label=f'Hz{i} 旺季' if cyc_start == 0 and ep == 0 else None
                        )
        # 叠加热区觅食比例
        x1, ma1 = moving_average(p1_hotzone, window)
        x2, ma2 = moving_average(p2_hotzone, window)
        ax8.plot(x1, ma1, color=colors["p1_ma"], linewidth=2, label=f'Phase 1 (MA{window})')
        ax8.plot(x2, ma2, color=colors["p2_ma"], linewidth=2, label=f'Phase 2 (MA{window})')
        ax8.set_xlabel("Episode", fontsize=12)
        ax8.set_ylabel("Hotzone Food Ratio", fontsize=12)
        ax8.set_title("⑧ Seasonal Foraging Pattern", fontsize=14, fontweight="bold")
        handles, labels = ax8.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax8.legend(by_label.values(), by_label.keys(), loc='best', fontsize=9)
        ax8.grid(True, alpha=0.3)
    else:
        ax8.text(0.5, 0.5,
                 "Temporal Mode Disabled",
                 ha='center', va='center', fontsize=14,
                 transform=ax8.transAxes)
        ax8.set_title("⑧ Experiment Info", fontsize=14, fontweight="bold")
        ax8.axis('off')

    # ── Row 5: v7 Auto-Growth ──
    # Subplot 9: Neuron count over time
    plot_metric(axes[4, 0], p1_n_active, p2_n_active,
                "Active Neurons", "⑨ Active Neuron Count (Auto-Growth)")

    # Subplot 10: cumulative born vs pruned (Phase 2 only)
    ax10 = axes[4, 1]
    p2_born = [r.get("total_neurons_born", 0) for r in p2_records]
    p2_pruned = [r.get("total_neurons_pruned", 0) for r in p2_records]
    ax10.plot(episodes, p2_born, color="#27ae60", linewidth=2, label="Cumulative Born")
    ax10.plot(episodes, p2_pruned, color="#c0392b", linewidth=2, label="Cumulative Pruned")
    ax10.fill_between(list(episodes), p2_born, alpha=0.15, color="#27ae60")
    ax10.fill_between(list(episodes), p2_pruned, alpha=0.15, color="#c0392b")
    ax10.set_xlabel("Episode", fontsize=12)
    ax10.set_ylabel("Cumulative Count", fontsize=12)
    ax10.set_title("⑩ Phase 2 — Neurogenesis vs Pruning", fontsize=14, fontweight="bold")
    ax10.legend(loc="best", fontsize=11)
    ax10.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n📊 对比学习曲线已保存: {save_path}")


def print_statistical_summary(p1_records: list, p2_records: list):
    """打印统计摘要"""
    print(f"\n{'='*80}")
    print(f"  📈 统计摘要 — Phase 1 vs Phase 2 (Welch t-test)")
    print(f"{'='*80}\n")

    metrics = [
        ("survival_time", "存活时间"),
        ("food_efficiency", "食物效率"),
        ("poison_rate", "毒物命中率"),
        ("hotzone_food_ratio", "热区觅食比例"),
        ("mean_hidden_spike_rate", "隐藏层脉冲率"),
        ("mean_weight_change", "权重变化量"),
    ]

    for key, label in metrics:
        result = statistical_comparison(p1_records, p2_records, key, label)
        sig_self_p1 = "***" if result["p1_self_pval"] < 0.001 else ("**" if result["p1_self_pval"] < 0.01 else ("*" if result["p1_self_pval"] < 0.05 else "n.s."))
        sig_self_p2 = "***" if result["p2_self_pval"] < 0.001 else ("**" if result["p2_self_pval"] < 0.01 else ("*" if result["p2_self_pval"] < 0.05 else "n.s."))
        sig_cross = "***" if result["cross_late_pval"] < 0.001 else ("**" if result["cross_late_pval"] < 0.01 else ("*" if result["cross_late_pval"] < 0.05 else "n.s."))

        print(f"  [{label}]")
        print(f"    Phase 1: {result['p1_early_mean']:.4f} → {result['p1_late_mean']:.4f} "
              f"({result['p1_improvement']:.2f}x) p={result['p1_self_pval']:.4f} {sig_self_p1}")
        print(f"    Phase 2: {result['p2_early_mean']:.4f} → {result['p2_late_mean']:.4f} "
              f"({result['p2_improvement']:.2f}x) p={result['p2_self_pval']:.4f} {sig_self_p2}")
        print(f"    跨组后期: p={result['cross_late_pval']:.4f} {sig_cross}")
        print()

    print(f"{'='*80}")
    print(f"  显著性: *** p<0.001, ** p<0.01, * p<0.05, n.s. 不显著")
    print(f"{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(description="Phase 1 vs Phase 2 对照实验")
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES,
                        help=f"每组回合数 (default: {DEFAULT_EPISODES})")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS,
                        help=f"每轮最大步数 (default: {MAX_STEPS})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"随机种子 (default: {DEFAULT_SEED})")
    args = parser.parse_args()

    print("\n" + "═" * 60)
    print("  🧬 Silicon Worm v5 — Phase 1 vs Phase 2 对照实验（季节性空间模式）")
    print("═" * 60)
    print(f"  每组: {args.episodes} 轮 × {args.max_steps} 最大步")
    print(f"  设备: {DEVICE}")
    print(f"  种子: {args.seed}")
    from config import (
        SPATIAL_MODE, NUM_FOOD_HOTZONES, FOOD_HOTZONE_RADIUS,
        TEMPORAL_MODE, SEASON_CYCLE_EPISODES,
    )
    print(f"  空间模式: {'✅ 启用' if SPATIAL_MODE else '❌ 关闭'}")
    if SPATIAL_MODE:
        print(f"  食物热区: {NUM_FOOD_HOTZONES} 个 × 半径 {FOOD_HOTZONE_RADIUS} 格")
    print(f"  时序模式: {'✅ 启用' if TEMPORAL_MODE else '❌ 关闭'}")
    if TEMPORAL_MODE:
        print(f"  季节周期: {SEASON_CYCLE_EPISODES} 轮")
    if torch.cuda.is_available():
        print(f"  GPU:  {torch.cuda.get_device_name(0)}")
    print("═" * 60)

    total_start = time.time()

    # ── Phase 1 实验 ──
    # 必须每次新建 brain 确保公平（随机种子控制 World，但 brain 初始化有自己的随机性）
    torch.manual_seed(args.seed)
    from brain_phase1 import SNNBrainPhase1
    brain_p1 = SNNBrainPhase1(device=DEVICE)
    p1_records = run_phase("Phase 1", brain_p1, args.episodes, args.max_steps, args.seed)

    # ── Phase 2 实验 ──
    torch.manual_seed(args.seed)
    from brain import SNNBrain
    brain_p2 = SNNBrain(device=DEVICE)
    p2_records = run_phase("Phase 2", brain_p2, args.episodes, args.max_steps, args.seed)

    # ── 保存数据 ──
    save_metrics(p1_records, OUTPUT_DIR / "phase1_metrics.json")
    save_metrics(p2_records, OUTPUT_DIR / "phase2_metrics.json")

    # ── 生成对比曲线图 ──
    plot_comparison(p1_records, p2_records, OUTPUT_DIR / "phase_comparison.png")

    # ── 统计分析 ──
    print_statistical_summary(p1_records, p2_records)

    total_time = time.time() - total_start
    print(f"  🏁 实验总耗时: {total_time:.1f}s ({total_time/60:.1f}min)")


if __name__ == "__main__":
    main()
