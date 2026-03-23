"""
worm_cloze.py — Cloze 填空任务的 Agent

与 worm.py 相同的感知→思考→行动→学习循环，
但适配 embedding 空间 cloze 任务：
  - 输入：context embedding（类比：周围环境传感器读数）
  - 输出：SNN spike pattern → 累积为 predicted embedding
  - 奖励：预测准确度

关键设计：每个 cloze 样本允许多步 SNN spike 积累，
让 SNN 有"导航时间"逐步靠近正确 embedding。
"""

import numpy as np
from config import (
    INTRINSIC_REWARD_ENABLED, INTRINSIC_REWARD_COEFF,
)
from world_cloze import ClozeWorld


class ClozeWorm:
    """Cloze 填空 Agent — 在 embedding 空间中"觅食"的虫子"""

    def __init__(self, world: ClozeWorld, brain):
        """
        Args:
            world: ClozeWorld 实例
            brain: SNNBrain 实例（Phase 1 或 Phase 2，零改动复用）
        """
        self.world = world
        self.brain = brain

        # 位置和状态（兼容接口，cloze 世界不使用物理位置）
        self.x = 0
        self.y = 0
        self.age = 0  # 总步数

        # 轨迹（兼容）
        self.trail = [(0, 0)]

        # 回合统计
        self.food_eaten = 0       # 正确预测次数
        self.poison_hit = 0       # 完全错误（低相似度）次数
        self.wall_hits = 0        # 未使用
        self.total_reward = 0.0
        self.samples_seen = 0     # 本回合见过的样本数
        self.top5_correct = 0     # top-5 正确次数
        self.total_similarity = 0.0

    def reset(self) -> None:
        """重置 agent 状态，保留大脑权重"""
        # 计算上轮效率
        last_efficiency = (
            self.food_eaten / max(1, self.samples_seen)
            if self.samples_seen > 0 else 0.0
        )

        self.x = 0
        self.y = 0
        self.age = 0
        self.trail = [(0, 0)]
        self.food_eaten = 0
        self.poison_hit = 0
        self.wall_hits = 0
        self.total_reward = 0.0
        self.samples_seen = 0
        self.top5_correct = 0
        self.total_similarity = 0.0

        # 稳态+状态重置
        self.brain.apply_homeostasis()
        self.brain.reset_state(food_efficiency=last_efficiency)

        # 重置世界统计
        self.world.reset_stats()

    def step(self) -> dict:
        """执行一步感知→思考→行动→学习循环

        Returns:
            info dict, 兼容 worm.py 的接口
        """
        # 1. 感知：获取 context embedding
        sensor_readings = self.world.get_sensor_readings()

        # 2. 思考：SNN 处理
        action, brain_stats = self.brain.step(sensor_readings)

        # 3. 累积输出：将 spike_output 加到世界的累积预测中
        #    spike_output 是 (num_output,) 的 0/1 向量
        self.world.accumulate_output(self.brain.spike_output)

        # 4. 行动：世界评估（在样本最后一步会给出真正奖励）
        _, _, reward, world_info = self.world.step(self.x, self.y, action)

        # 5. 更新状态
        self.age += 1
        self.total_reward += reward

        # 6. 统计
        if world_info.get("sample_done", False):
            self.samples_seen += 1
            if world_info.get("ate_food", False):
                self.food_eaten += 1
            if world_info.get("hit_poison", False):
                self.poison_hit += 1
            if world_info.get("is_top5", False):
                self.top5_correct += 1
            self.total_similarity += world_info.get("similarity", 0.0)

        # 7. 惊讶探索奖励（Phase 2 独有）
        learning_reward = reward
        if INTRINSIC_REWARD_ENABLED and hasattr(self.brain, "memory"):
            intrinsic = INTRINSIC_REWARD_COEFF * self.brain.memory.surprise_ema
            learning_reward = reward + intrinsic

        # 8. 学习
        weight_change = self.brain.apply_reward(learning_reward)

        info = {
            "alive": self.alive,
            "action": action,
            "action_name": world_info.get("action_name", ""),
            "reward": reward,
            "energy": 100.0,  # 兼容，cloze 世界不消耗能量
            "age": self.age,
            "ate_food": world_info.get("ate_food", False),
            "hit_poison": world_info.get("hit_poison", False),
            "hit_wall": False,
            "weight_change": weight_change,
            "brain_stats": brain_stats,
            "sample_done": world_info.get("sample_done", False),
        }

        return info

    @property
    def alive(self) -> bool:
        """Cloze 世界中 agent 永远存活"""
        return True

    @property
    def energy(self) -> float:
        return 100.0

    def get_episode_summary(self) -> dict:
        """返回当前回合的摘要统计"""
        n = max(1, self.samples_seen)
        return {
            "survival_time": self.age,
            "food_eaten": self.food_eaten,       # = 正确预测数
            "poison_hit": self.poison_hit,       # = 完全错误数
            "wall_hits": 0,
            "total_reward": self.total_reward,
            "food_efficiency": self.food_eaten / n,  # = top-1 准确率
            "final_energy": 100.0,
            # cloze 专有指标
            "samples_seen": self.samples_seen,
            "top1_accuracy": self.food_eaten / n,
            "top5_accuracy": self.top5_correct / n,
            "avg_similarity": self.total_similarity / n,
        }
