"""
experiment_cloze.py — Cloze 填空任务 Phase 1 vs Phase 2 对照实验

用法:
  docker exec qasr-shell python3 experiment_cloze.py --episodes 100 --seed 42

核心验证:
  1. SNN 能否通过 e-prop 在线学习字符级 cloze 填空？
  2. Phase 2 (Memory+DistRPE) 是否优于 Phase 1 (flat)?
  3. top-1/top-5 准确率是否随训练提升？
"""

import argparse
import json
import os
import time
import sys

import torch
import numpy as np

# ── 动态配置 I/O 维度（必须在 import brain 之前！）──
CLOZE_EMBEDDING_DIM = 32
CLOZE_CONTEXT_WINDOW = 5
CLOZE_STEPS_PER_SAMPLE = 8  # 每个样本给 SNN 8 步积累时间

import config
# 覆盖 config 中的 I/O 维度
config.NUM_INPUT_NEURONS = CLOZE_CONTEXT_WINDOW * CLOZE_EMBEDDING_DIM  # 160
config.NUM_OUTPUT_NEURONS = CLOZE_EMBEDDING_DIM  # 32
# 调整 MAX_STEPS — 每个 episode 处理 N 个样本
config.MAX_STEPS_PER_EPISODE = 200  # 200步 / 8步每样本 = 25 个样本

# 关闭空间/时序模式（cloze 世界不需要）
config.SPATIAL_MODE = False
config.TEMPORAL_MODE = False

# ── Bug 3 修复：Phase 2 脑区 sensor_indices 必须与 cloze 输入维度对齐 ──
# 原始 BRAIN_REGIONS 硬编码了 sensor_indices=list(range(0,24)) 等，
# 在 cloze 的 160 维输入下会导致 _w_ih_mask 全零：SNN 接收不到任何输入信号。
# 修复策略：
#   - thalamus 接收全部 160 维 context embedding（类比：接收所有感觉通道）
#   - 其他区域（sensory_food/poison/wall）不直接接传感器，保持空列表
#     信号从 thalamus 流向下级脑区，维持 4 层前馈+反馈拓扑
# 注意：block sizes 也同步调整以适配 cloze 任务（避免过大的 Phase2 网络减慢速度）
_CLOZE_N_INPUT = config.NUM_INPUT_NEURONS  # 160
config.BRAIN_REGIONS = [
    # LAYER 0: 丘脑（接收全部 cloze context embedding）
    {"name": "thalamus",       "sensor_indices": list(range(_CLOZE_N_INPUT)), "size": 48,  "max_size": 64,  "kwta_ratio": 0.30},
    # LAYER 1: 感觉皮层（不直接接传感器；通过丘脑中继）
    {"name": "sensory_food",   "sensor_indices": [],                          "size": 32,  "max_size": 48,  "kwta_ratio": 0.20},
    {"name": "sensory_poison", "sensor_indices": [],                          "size": 32,  "max_size": 48,  "kwta_ratio": 0.20},
    {"name": "sensory_wall",   "sensor_indices": [],                          "size": 32,  "max_size": 48,  "kwta_ratio": 0.20},
    # LAYER 2: 联合皮层（整合多路信号）
    {"name": "association",    "sensor_indices": [],                          "size": 64,  "max_size": 96,  "kwta_ratio": 0.15},
    # LAYER 3: 运动皮层（连接输出 embedding）
    {"name": "motor",          "sensor_indices": [],                          "size": 32,  "max_size": 48,  "kwta_ratio": 0.25, "output": True},
]
# 重新派生块大小等依赖属性（和 config.py 末尾的派生逻辑保持一致）
config.NUM_BLOCKS = len(config.BRAIN_REGIONS)
config.BLOCK_SIZES = [r["size"] for r in config.BRAIN_REGIONS]
config.BLOCK_MAX_SIZES = [r["max_size"] for r in config.BRAIN_REGIONS]
config.NUM_HIDDEN_NEURONS = sum(config.BLOCK_SIZES)
config.MAX_HIDDEN_NEURONS = sum(config.BLOCK_MAX_SIZES)
config.INITIAL_HIDDEN_NEURONS = config.NUM_HIDDEN_NEURONS
config.BLOCK_SIZE = max(config.BLOCK_SIZES)
config.BLOCK_MAX_SIZE = max(config.BLOCK_MAX_SIZES)

# Phase 1 适配（k-WTA k 值）
config.KWTA_K = max(5, config.NUM_HIDDEN_NEURONS // 8)

from world_cloze import ClozeWorld
from worm_cloze import ClozeWorm


def run_phase(phase_name: str, episodes: int, seed: int,
              device: str) -> list:
    """运行单个 phase 的实验

    Args:
        phase_name: "phase1" 或 "phase2"
        episodes: 训练回合数
        seed: 随机种子
        device: "cuda" 或 "cpu"

    Returns:
        metrics: 每回合的指标列表
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # 创建 cloze 世界
    world = ClozeWorld(
        embedding_dim=CLOZE_EMBEDDING_DIM,
        context_window=CLOZE_CONTEXT_WINDOW,
        steps_per_sample=CLOZE_STEPS_PER_SAMPLE,
        seed=seed,
    )

    # 创建大脑
    # 注意：config 的 I/O 维度已在模块顶部被覆盖（Line 26-40）
    # 这里的 lazy import 会让 brain 模块在首次 import 时读到新值。
    # 但 Phase 2 运行时 brain_phase1 已经被 import 过了，
    # 所以每次都 reload 确保 brain 模块重新读取 config 属性。
    import importlib

    if phase_name == "phase1":
        import brain_phase1 as bp1_mod
        importlib.reload(bp1_mod)
        BrainClass = bp1_mod.SNNBrainPhase1
    else:
        import brain as bp2_mod
        importlib.reload(bp2_mod)
        BrainClass = bp2_mod.SNNBrain

    brain = BrainClass(device=device)

    # 创建 agent
    worm = ClozeWorm(world, brain)

    metrics = []
    total_start = time.time()

    for ep in range(1, episodes + 1):
        ep_start = time.time()
        worm.reset()

        # 运行一个 episode
        for step_i in range(config.MAX_STEPS_PER_EPISODE):
            info = worm.step()

        # 收集统计
        summary = worm.get_episode_summary()
        ep_time = time.time() - ep_start

        # 记录指标
        record = {
            "episode": ep,
            "top1_accuracy": summary["top1_accuracy"],
            "top5_accuracy": summary["top5_accuracy"],
            "avg_similarity": summary["avg_similarity"],
            "samples_seen": summary["samples_seen"],
            "correct": summary["food_eaten"],
            "wrong": summary["poison_hit"],
            "total_reward": summary["total_reward"],
            "time": ep_time,
        }
        metrics.append(record)

        # 获取大脑统计
        n_active = getattr(brain, "n_active", config.NUM_HIDDEN_NEURONS)

        # 打印进度
        if ep == 1 or ep % 10 == 0 or ep == episodes:
            print(
                f"  [{phase_name}] Ep {ep:4d}/{episodes} | "
                f"top1={summary['top1_accuracy']:.3f} "
                f"top5={summary['top5_accuracy']:.3f} "
                f"sim={summary['avg_similarity']:.3f} | "
                f"correct={summary['food_eaten']} "
                f"wrong={summary['poison_hit']} | "
                f"n={n_active} | "
                f"{ep_time:.1f}s",
                flush=True,
            )

    total_time = time.time() - total_start
    print(
        f"\n  {phase_name} done! {total_time:.1f}s | "
        f"final n_active={getattr(brain, 'n_active', '?')}"
    )

    return metrics


def analyze_and_print(p1_metrics: list, p2_metrics: list) -> None:
    """分析并打印对比结果"""
    from scipy.stats import ttest_ind

    def get_values(metrics, key, start=None, end=None):
        subset = metrics[start:end]
        return [m[key] for m in subset]

    n = len(p1_metrics)
    split = max(1, n // 5)  # 前 20% vs 后 20%

    print("\n" + "=" * 60)
    print("  Cloze 填空对照实验结果")
    print("=" * 60)

    for key, label in [
        ("top1_accuracy", "Top-1 准确率"),
        ("top5_accuracy", "Top-5 准确率"),
        ("avg_similarity", "平均余弦相似度"),
    ]:
        p1_early = get_values(p1_metrics, key, 0, split)
        p1_late = get_values(p1_metrics, key, -split, None)
        p2_early = get_values(p2_metrics, key, 0, split)
        p2_late = get_values(p2_metrics, key, -split, None)

        # 自我提升检验
        _, p1_self_p = ttest_ind(p1_early, p1_late, equal_var=False)
        _, p2_self_p = ttest_ind(p2_early, p2_late, equal_var=False)

        # 跨组比较
        _, cross_p = ttest_ind(p1_late, p2_late, equal_var=False)

        def sig(p):
            if p < 0.001:
                return "***"
            elif p < 0.01:
                return "**"
            elif p < 0.05:
                return "*"
            return "n.s."

        print(f"\n  [{label}]")
        print(
            f"    Phase 1: {np.mean(p1_early):.4f} → "
            f"{np.mean(p1_late):.4f} "
            f"({np.mean(p1_late)/max(0.0001, np.mean(p1_early)):.2f}x) "
            f"p={p1_self_p:.4f} {sig(p1_self_p)}"
        )
        print(
            f"    Phase 2: {np.mean(p2_early):.4f} → "
            f"{np.mean(p2_late):.4f} "
            f"({np.mean(p2_late)/max(0.0001, np.mean(p2_early)):.2f}x) "
            f"p={p2_self_p:.4f} {sig(p2_self_p)}"
        )
        print(
            f"    跨组后期: p={cross_p:.4f} {sig(cross_p)}"
        )

    print("\n" + "=" * 60)
    print(
        f"  显著性: *** p<0.001, ** p<0.01, * p<0.05, n.s. 不显著"
    )
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Cloze 填空 Phase 1 vs Phase 2 对照实验"
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("  🧠 SNN Cloze 填空实验 — Phase 1 vs Phase 2")
    print("=" * 60)
    print(f"  每组: {args.episodes} 轮 × {config.MAX_STEPS_PER_EPISODE} 步")
    print(f"  词表: {ClozeWorld(CLOZE_EMBEDDING_DIM, CLOZE_CONTEXT_WINDOW).corpus.VOCAB_SIZE} chars")
    print(f"  Embedding: {CLOZE_EMBEDDING_DIM} 维")
    print(f"  上下文窗口: {CLOZE_CONTEXT_WINDOW} chars")
    print(f"  每样本步数: {CLOZE_STEPS_PER_SAMPLE}")
    print(f"  输入神经元: {config.NUM_INPUT_NEURONS}")
    print(f"  输出神经元: {config.NUM_OUTPUT_NEURONS}")
    print(f"  设备: {device}")
    print(f"  种子: {args.seed}")
    gpu_name = (
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"
    )
    print(f"  GPU: {gpu_name}")
    print("=" * 60)

    # Phase 1
    print(f"\n{'='*60}")
    print(f"  🧪 Phase 1 实验开始 — {args.episodes} 轮")
    print(f"{'='*60}\n")

    p1_metrics = run_phase("phase1", args.episodes, args.seed, device)

    # 保存 Phase 1 结果
    os.makedirs("/app/output", exist_ok=True)
    with open("/app/output/cloze_phase1_metrics.json", "w") as f:
        json.dump(p1_metrics, f)

    # Phase 2
    print(f"\n{'='*60}")
    print(f"  🧪 Phase 2 实验开始 — {args.episodes} 轮")
    print(f"{'='*60}\n")

    p2_metrics = run_phase("phase2", args.episodes, args.seed, device)

    # 保存 Phase 2 结果
    with open("/app/output/cloze_phase2_metrics.json", "w") as f:
        json.dump(p2_metrics, f)

    # 分析
    analyze_and_print(p1_metrics, p2_metrics)

    print(f"\n  📁 保存: /app/output/cloze_phase1_metrics.json")
    print(f"  📁 保存: /app/output/cloze_phase2_metrics.json")


if __name__ == "__main__":
    main()
