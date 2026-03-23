"""
metrics.py — 指标记录与学习曲线可视化

记录每步和每回合的关键指标，生成 matplotlib 学习曲线图。
"""

import json
import numpy as np
from typing import List, Dict, Optional
from pathlib import Path


class MetricsRecorder:
    """实验指标记录器"""

    def __init__(self):
        # 每回合统计
        self.episode_data: List[Dict] = []

        # 当前回合的步级数据
        self._current_episode_steps: List[Dict] = []

    def record_step(self, step_info: dict) -> None:
        """记录一个时间步的数据"""
        self._current_episode_steps.append({
            "energy": step_info.get("energy", 0),
            "reward": step_info.get("reward", 0),
            "action": step_info.get("action", -1),
            "ate_food": step_info.get("ate_food", False),
            "hit_poison": step_info.get("hit_poison", False),
            "input_spike_rate": step_info.get("brain_stats", {}).get("input_spike_rate", 0),
            "hidden_spike_rate": step_info.get("brain_stats", {}).get("hidden_spike_rate", 0),
            "output_spike_rate": step_info.get("brain_stats", {}).get("output_spike_rate", 0),
            "weight_change": step_info.get("weight_change", 0),
        })

    def end_episode(self, episode_summary: dict) -> None:
        """结束一个回合，汇总该回合数据"""
        # 从步级数据中提取聚合指标
        steps = self._current_episode_steps
        if steps:
            mean_hidden_rate = np.mean([s["hidden_spike_rate"] for s in steps])
            mean_weight_change = np.mean([s["weight_change"] for s in steps])
        else:
            mean_hidden_rate = 0.0
            mean_weight_change = 0.0

        record = {
            **episode_summary,
            "mean_hidden_spike_rate": float(mean_hidden_rate),
            "mean_weight_change": float(mean_weight_change),
        }
        self.episode_data.append(record)

        # 清空步级数据
        self._current_episode_steps = []

    def save(self, filepath: str) -> None:
        """保存所有回合数据到 JSON 文件"""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.episode_data, f, indent=2, ensure_ascii=False)

    def plot_learning_curve(self, save_path: str) -> None:
        """绘制 4 子图学习曲线"""
        # 延迟导入，无头模式下切换 backend
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if not self.episode_data:
            return

        episodes = range(1, len(self.episode_data) + 1)
        survival = [d["survival_time"] for d in self.episode_data]
        food_eff = [d["food_efficiency"] for d in self.episode_data]
        spike_rate = [d["mean_hidden_spike_rate"] for d in self.episode_data]
        weight_chg = [d["mean_weight_change"] for d in self.episode_data]

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("Virtual Worm — Learning Curve", fontsize=16, fontweight="bold")

        # 子图 1: 存活时间
        ax = axes[0, 0]
        ax.plot(episodes, survival, "b-", alpha=0.5, linewidth=1)
        if len(survival) >= 5:
            # 滑动平均
            window = min(5, len(survival))
            ma = np.convolve(survival, np.ones(window)/window, mode="valid")
            ax.plot(range(window, len(survival)+1), ma, "b-", linewidth=2, label=f"MA({window})")
            ax.legend()
        ax.set_xlabel("Episode")
        ax.set_ylabel("Survival Time (steps)")
        ax.set_title("Survival Time per Episode")
        ax.grid(True, alpha=0.3)

        # 子图 2: 食物效率
        ax = axes[0, 1]
        ax.plot(episodes, food_eff, "g-", alpha=0.5, linewidth=1)
        if len(food_eff) >= 5:
            window = min(5, len(food_eff))
            ma = np.convolve(food_eff, np.ones(window)/window, mode="valid")
            ax.plot(range(window, len(food_eff)+1), ma, "g-", linewidth=2, label=f"MA({window})")
            ax.legend()
        ax.set_xlabel("Episode")
        ax.set_ylabel("Food Efficiency (food/step)")
        ax.set_title("Food Efficiency per Episode")
        ax.grid(True, alpha=0.3)

        # 子图 3: 脉冲率
        ax = axes[1, 0]
        ax.plot(episodes, spike_rate, "r-", alpha=0.7, linewidth=1.5)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Mean Hidden Spike Rate")
        ax.set_title("Hidden Layer Activity")
        ax.grid(True, alpha=0.3)

        # 子图 4: 权重变化量
        ax = axes[1, 1]
        ax.plot(episodes, weight_chg, "m-", alpha=0.7, linewidth=1.5)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Mean Weight Change")
        ax.set_title("Weight Update Magnitude")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"📊 学习曲线已保存: {save_path}")

    def print_summary(self) -> None:
        """打印全局摘要"""
        if not self.episode_data:
            print("无数据可用")
            return

        n = len(self.episode_data)
        survivals = [d["survival_time"] for d in self.episode_data]

        # 前 10 轮 vs 后 10 轮对比
        n_compare = min(10, n // 2)
        if n_compare >= 2:
            early = np.mean(survivals[:n_compare])
            late = np.mean(survivals[-n_compare:])
            improvement = late / max(1, early)
            print(f"\n{'='*60}")
            print(f"📈 学习效果对比:")
            print(f"   前 {n_compare} 轮平均存活: {early:.1f} 步")
            print(f"   后 {n_compare} 轮平均存活: {late:.1f} 步")
            print(f"   提升倍数: {improvement:.2f}x")
            print(f"{'='*60}\n")
