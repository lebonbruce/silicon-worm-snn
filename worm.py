"""
worm.py — 虫子身体（感知→决策→行动循环）

连接 World 和 Brain 的桥梁。
"""

import numpy as np
from config import (
    INITIAL_ENERGY, HUNGER_RATE,
    INTRINSIC_REWARD_ENABLED, INTRINSIC_REWARD_COEFF,
)


class Worm:
    """虫子：连接世界和大脑的身体"""

    def __init__(self, world, brain):
        """
        Args:
            world: World 实例
            brain: SNNBrain 实例
        """
        self.world = world
        self.brain = brain

        # 位置和状态
        start_x, start_y = world.get_worm_start_position()
        self.x = start_x
        self.y = start_y
        self.energy = INITIAL_ENERGY
        self.age = 0

        # 轨迹历史（用于可视化）
        self.trail = [(self.x, self.y)]

        # 回合统计
        self.food_eaten = 0
        self.poison_hit = 0
        self.wall_hits = 0
        self.total_reward = 0.0

    def reset(self) -> None:
        """重置虫子位置和能量，但不重置大脑（保留学习到的权重）"""
        # v18: 计算上一轮的食物效率（必须在状态重置之前！）
        last_efficiency = self.food_eaten / max(1, self.age) if self.age > 0 else 0.0

        start_x, start_y = self.world.get_worm_start_position()
        self.x = start_x
        self.y = start_y
        self.energy = INITIAL_ENERGY
        self.age = 0
        self.trail = [(self.x, self.y)]
        self.food_eaten = 0
        self.poison_hit = 0
        self.wall_hits = 0
        self.total_reward = 0.0

        # 稳态可塑性调节（在重置前应用，使用上一轮的放电率统计）
        self.brain.apply_homeostasis()

        # 重置神经元状态（保留权重），传入食物效率用于自适应生长冷却
        self.brain.reset_state(food_efficiency=last_efficiency)

    def step(self) -> dict:
        """执行一个完整的感知→思考→行动→学习循环

        Returns:
            info: 包含 alive, action, reward, ate_food, hit_poison, brain_stats
        """
        # 1. 感知：从世界获取传感器读数
        sensor_readings = self.world.get_sensor_readings(self.x, self.y)

        # 2. 思考：SNN 处理传感器数据，决定动作
        action, brain_stats = self.brain.step(sensor_readings)

        # 3. 行动：在世界中执行动作
        new_x, new_y, reward, world_info = self.world.step(
            self.x, self.y, action
        )

        # 4. 更新位置和能量
        self.x = new_x
        self.y = new_y
        self.energy += reward  # reward 已包含 hunger 消耗
        self.age += 1
        self.total_reward += reward

        # 5. 记录轨迹
        self.trail.append((self.x, self.y))

        # 6. 统计
        if world_info["ate_food"]:
            self.food_eaten += 1
        if world_info["hit_poison"]:
            self.poison_hit += 1
        if world_info["hit_wall"]:
            self.wall_hits += 1

        # 7. v13: 惊讶驱动探索奖励（Phase 2 独有）
        # Memory 的 surprise_ema 高 → 不熟悉的状态 → 正奖励 → 鼓励探索
        # Phase 1 无 memory 属性，自然跳过
        learning_reward = reward
        if INTRINSIC_REWARD_ENABLED and hasattr(self.brain, "memory"):
            intrinsic = INTRINSIC_REWARD_COEFF * self.brain.memory.surprise_ema
            learning_reward = reward + intrinsic

        # 8. 学习：将奖惩信号传给大脑（含探索奖励）
        weight_change = self.brain.apply_reward(learning_reward)

        # 8. 汇总信息
        info = {
            "alive": self.alive,
            "action": action,
            "action_name": world_info["action_name"],
            "reward": reward,
            "energy": self.energy,
            "age": self.age,
            "ate_food": world_info["ate_food"],
            "hit_poison": world_info["hit_poison"],
            "hit_wall": world_info["hit_wall"],
            "weight_change": weight_change,
            "brain_stats": brain_stats,
        }

        return info

    @property
    def alive(self) -> bool:
        """虫子是否存活"""
        return self.energy > 0

    def get_episode_summary(self) -> dict:
        """返回当前回合的摘要统计"""
        return {
            "survival_time": self.age,
            "food_eaten": self.food_eaten,
            "poison_hit": self.poison_hit,
            "wall_hits": self.wall_hits,
            "total_reward": self.total_reward,
            "food_efficiency": (
                self.food_eaten / max(1, self.age)
            ),
            "final_energy": self.energy,
        }
