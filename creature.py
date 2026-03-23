"""
creature.py — 水生生物体 (v14)

替代 worm.py，连接 ContinuousWorld 和 Brain 的桥梁。
身体状态包含连续物理量：位置 (x,y)、速度 (vx,vy)、朝向 θ。

核心差异 vs Worm：
  - 动作不是离散方向（0/1/2/3），而是从 4 个输出神经元脉冲率
    解码为连续推力 + 转向力矩
  - 位置/速度是 float，由牛顿力学更新
  - 传感器需要朝向角 θ（Worm 不需要）
"""

import numpy as np
from config import (
    CONT_INITIAL_ENERGY, CONT_HUNGER_RATE,
    INTRINSIC_REWARD_ENABLED, INTRINSIC_REWARD_COEFF,
    CONT_MAX_THRUST, CONT_MAX_TORQUE, CONT_BASAL_THRUST,
    SPIKE_HISTORY_WINDOW, NUM_OUTPUT_NEURONS,
)


class Creature:
    """水生生物体：连接连续世界和 SNN 大脑的身体

    动作解码逻辑：
      Brain 输出 4 个神经元的脉冲率（通过 output_spike_history 窗口统计）：
        neuron 0 (原"上") → 加速（前进推力）
        neuron 1 (原"右") → 右转力矩
        neuron 2 (原"下") → 减速（制动）
        neuron 3 (原"左") → 左转力矩

      净推力 = (rate[0] - rate[2]) × MAX_THRUST
      净转向 = (rate[1] - rate[3]) × MAX_TORQUE

    这样 brain.py 无需任何修改——同样的 4 个输出神经元，
    只是解释方式从离散方向变为连续推力/转向。
    """

    def __init__(self, world, brain):
        """
        Args:
            world: ContinuousWorld 实例
            brain: SNNBrain 或 SNNBrainPhase1 实例
        """
        self.world = world
        self.brain = brain

        # 物理状态
        start_x, start_y, start_theta = world.get_creature_start_position()
        self.x = start_x
        self.y = start_y
        self.vx = 0.0
        self.vy = 0.0
        self.theta = start_theta

        # 能量
        self.energy = CONT_INITIAL_ENERGY
        self.age = 0

        # 轨迹历史（用于可视化和路径效率计算）
        self.trail = [(self.x, self.y)]

        # 回合统计
        self.food_eaten = 0
        self.poison_hit = 0
        self.wall_hits = 0
        self.total_reward = 0.0
        self.total_distance = 0.0  # 累计移动距离

    def reset(self) -> None:
        """重置生物体状态（保留大脑学习权重）"""
        start_x, start_y, start_theta = self.world.get_creature_start_position()
        self.x = start_x
        self.y = start_y
        self.vx = 0.0
        self.vy = 0.0
        self.theta = start_theta
        self.energy = CONT_INITIAL_ENERGY
        self.age = 0
        self.trail = [(self.x, self.y)]
        self.food_eaten = 0
        self.poison_hit = 0
        self.wall_hits = 0
        self.total_reward = 0.0
        self.total_distance = 0.0

        # 大脑状态重置（保留权重）
        self.brain.apply_homeostasis()
        self.brain.reset_state()

    def _decode_action(self) -> tuple:
        """从 brain 的输出脉冲历史解码连续动作

        使用 output_spike_history 窗口内的脉冲率（与离散动作选择使用同一数据）。

        基础推力（仿生 CPG）：
          水生生物有中枢模式发生器 (CPG) 产生基线游泳运动，
          即使无感觉输入也会前进。Brain 的 SNN 输出在此基础上
          调制速度和方向——neuron 0 加速，neuron 2 减速/制动。

        Returns:
            (thrust, torque): 连续推力和转向力矩
        """
        # 获取脉冲率 — 直接访问 brain 的 output_spike_history
        spike_counts = self.brain.output_spike_history.sum(dim=0)  # (4,)
        # 归一化到 [0, 1] 范围的脉冲率
        total_possible = SPIKE_HISTORY_WINDOW
        rates = (spike_counts / max(1.0, float(total_possible))).cpu().numpy()

        # 净推力 = 基础推力 + brain 调制
        # neuron 0（加速）- neuron 2（减速），调制范围 [-MAX, +MAX]
        brain_thrust = float(rates[0] - rates[2]) * CONT_MAX_THRUST
        net_thrust = CONT_BASAL_THRUST + brain_thrust

        # 净转向：neuron 1（右转）- neuron 3（左转）
        net_torque = float(rates[1] - rates[3]) * CONT_MAX_TORQUE

        return net_thrust, net_torque

    def step(self) -> dict:
        """执行一个完整的感知→思考→行动→学习循环

        Returns:
            info: 包含 alive, reward, ate_food, hit_poison, brain_stats 等
        """
        # 1. 感知：从连续世界获取传感器读数（需要朝向角）
        sensor_readings = self.world.get_sensor_readings(self.x, self.y, self.theta)

        # 2. 思考：SNN 处理传感器数据
        #    brain.step() 返回 (action_int, stats)，但我们不用 action_int
        #    而是直接从 output_spike_history 解码连续动作
        _action_int, brain_stats = self.brain.step(sensor_readings)

        # 3. 解码连续动作
        thrust, torque = self._decode_action()

        # 4. 行动：在连续世界中执行物理模拟
        new_x, new_y, new_vx, new_vy, new_theta, reward, world_info = self.world.step(
            self.x, self.y, self.vx, self.vy, self.theta,
            thrust, torque,
        )

        # 5. 累计移动距离
        dx = new_x - self.x
        dy = new_y - self.y
        self.total_distance += np.sqrt(dx * dx + dy * dy)

        # 6. 更新物理状态
        self.x = new_x
        self.y = new_y
        self.vx = new_vx
        self.vy = new_vy
        self.theta = new_theta
        self.energy += reward
        self.age += 1
        self.total_reward += reward

        # 7. 记录轨迹
        self.trail.append((self.x, self.y))

        # 8. 统计
        if world_info["ate_food"]:
            self.food_eaten += 1
        if world_info["hit_poison"]:
            self.poison_hit += 1
        if world_info.get("hit_wall", False):
            self.wall_hits += 1

        # 9. 惊讶驱动探索奖励（Phase 2 独有）
        learning_reward = reward
        if INTRINSIC_REWARD_ENABLED and hasattr(self.brain, "memory"):
            intrinsic = INTRINSIC_REWARD_COEFF * self.brain.memory.surprise_ema
            learning_reward = reward + intrinsic

        # 10. 学习：将奖惩信号传给大脑
        weight_change = self.brain.apply_reward(learning_reward)

        # 11. 汇总信息
        info = {
            "alive": self.alive,
            "action_thrust": thrust,
            "action_torque": torque,
            "reward": reward,
            "energy": self.energy,
            "age": self.age,
            "ate_food": world_info["ate_food"],
            "hit_poison": world_info["hit_poison"],
            "hit_wall": world_info.get("hit_wall", False),
            "weight_change": weight_change,
            "brain_stats": brain_stats,
            "position": (self.x, self.y),
            "velocity": (self.vx, self.vy),
            "heading": self.theta,
        }

        return info

    @property
    def alive(self) -> bool:
        """生物体是否存活"""
        return self.energy > 0

    def get_episode_summary(self) -> dict:
        """返回当前回合的摘要统计"""
        # 导航路径效率：从起点到终点的直线距离 / 实际行走距离
        start = self.trail[0] if self.trail else (0, 0)
        end = self.trail[-1] if self.trail else (0, 0)
        straight_dist = np.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
        path_efficiency = straight_dist / max(1.0, self.total_distance)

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
            "total_distance": self.total_distance,
            "path_efficiency": path_efficiency,
        }
