"""
vector_world.py — GPU 批量化 2D 网格世界（v16 性能优化：环境向量化）

核心思想：N 个独立的 10×10 世界在 GPU 上并行运行，
所有传感器扫描和 step 操作都是批量张量操作，
消除 Python 循环，让 GPU 真正饱和。

设计约束：
  - 接口与 world.py 功能等价，但所有操作都是批量的
  - 不使用空间模式/时序模式（v13 已关闭），保持简洁
  - grid 类型：0=空, 1=食物, 2=毒物, 3=墙壁
"""

import torch
from config import (
    DEVICE, WORLD_WIDTH, WORLD_HEIGHT, NUM_FOOD, NUM_POISON,
    FOOD_ENERGY, POISON_DAMAGE, HUNGER_RATE, WALL_PENALTY,
    NUM_SENSOR_DIRECTIONS, SENSOR_RANGE, SENSOR_CHANNELS,
    REWARD_SHAPING_ENABLED, REWARD_SHAPING_GAMMA, REWARD_SHAPING_SCALE,
    INITIAL_ENERGY,
)

# 网格单元类型常量
EMPTY = 0
FOOD = 1
POISON = 2
WALL = 3

# 8 方向偏移 (dx, dy): N, NE, E, SE, S, SW, W, NW
_DIR_OFFSETS = torch.tensor([
    [0, -1], [1, -1], [1, 0], [1, 1],
    [0, 1], [-1, 1], [-1, 0], [-1, -1],
], dtype=torch.long)

# 动作偏移 (dx, dy): 上, 右, 下, 左
_ACTION_OFFSETS = torch.tensor([
    [0, -1], [1, 0], [0, 1], [-1, 0],
], dtype=torch.long)


class VectorWorld:
    """GPU 批量化 2D 网格世界

    同时运行 N 个独立的 10×10 网格世界，
    所有操作（传感器扫描、步进、食物刷新）都是并行张量操作。

    Args:
        batch_size: 并行环境数量
        device:     GPU 设备
        seed:       随机种子
    """

    def __init__(self, batch_size: int = 32, device=DEVICE, seed: int = 42):
        self.N = batch_size
        self.W = WORLD_WIDTH
        self.H = WORLD_HEIGHT
        self.device = device

        # 随机数生成器
        self.rng = torch.Generator(device=device)
        self.rng.manual_seed(seed)

        # ── 预计算传感器扫描方向偏移（常量，放 GPU 上） ──
        # dir_offsets: (8, 2) — 8 个方向的单步偏移
        self.dir_offsets = _DIR_OFFSETS.to(device)
        # action_offsets: (4, 2) — 4 个动作的单步偏移
        self.action_offsets = _ACTION_OFFSETS.to(device)

        # ── 预计算传感器射线坐标偏移 ──
        # 每条射线有 SENSOR_RANGE 步，共 8 方向
        # ray_deltas: (8, SENSOR_RANGE, 2) — 每方向每步的 (dx, dy) 偏移
        steps = torch.arange(1, SENSOR_RANGE + 1, device=device)  # (R,)
        # 广播: (8, 1, 2) * (1, R, 1) → (8, R, 2)
        self.ray_deltas = self.dir_offsets.unsqueeze(1) * steps.unsqueeze(0).unsqueeze(2)

        # ── 状态张量 ──
        # grid: (N, W, H) — 每个环境的网格
        self.grid = torch.zeros(self.N, self.W, self.H, dtype=torch.long, device=device)
        # worm_pos: (N, 2) — 每个虫子的 (x, y) 坐标
        self.worm_pos = torch.zeros(self.N, 2, dtype=torch.long, device=device)
        # energy: (N,) — 每个虫子的能量
        self.energy = torch.full((self.N,), INITIAL_ENERGY, dtype=torch.float32, device=device)
        # alive: (N,) — 每个虫子是否存活
        self.alive = torch.ones(self.N, dtype=torch.bool, device=device)
        # age: (N,) — 每个虫子的年龄
        self.age = torch.zeros(self.N, dtype=torch.long, device=device)

        # ── 统计 ──
        self.food_eaten = torch.zeros(self.N, dtype=torch.long, device=device)
        self.poison_hit = torch.zeros(self.N, dtype=torch.long, device=device)

        # ── 食物潜力缓存（reward shaping） ──
        self.prev_food_potential = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.has_prev_potential = torch.zeros(self.N, dtype=torch.bool, device=device)

        # ── 初始化所有环境 ──
        self.reset_all()

    def reset_all(self) -> None:
        """重置所有 N 个环境"""
        self._reset_envs(torch.arange(self.N, device=self.device))

    def _reset_envs(self, env_indices: torch.Tensor) -> None:
        """重置指定环境子集

        Args:
            env_indices: (M,) 需要重置的环境索引列表
        """
        M = env_indices.shape[0]
        if M == 0:
            return

        # 1. 清空网格
        self.grid[env_indices] = EMPTY

        # 2. 四周加墙
        self.grid[env_indices, 0, :] = WALL
        self.grid[env_indices, -1, :] = WALL
        self.grid[env_indices, :, 0] = WALL
        self.grid[env_indices, :, -1] = WALL

        # 3. 放置食物和毒物
        self._spawn_items_batch(env_indices, FOOD, NUM_FOOD)
        self._spawn_items_batch(env_indices, POISON, NUM_POISON)

        # 4. 重置虫子位置到中心
        self.worm_pos[env_indices, 0] = self.W // 2
        self.worm_pos[env_indices, 1] = self.H // 2

        # 5. 重置状态
        self.energy[env_indices] = INITIAL_ENERGY
        self.alive[env_indices] = True
        self.age[env_indices] = 0
        self.food_eaten[env_indices] = 0
        self.poison_hit[env_indices] = 0
        self.has_prev_potential[env_indices] = False

    def _spawn_items_batch(self, env_indices: torch.Tensor, item_type: int, count: int) -> None:
        """在指定环境中随机放置物品

        简化版（均匀随机），不使用空间模式。
        在 10×10 的小世界中，内部 8×8=64 个格子，放 8+4=12 个物品。

        Args:
            env_indices: (M,) 环境索引
            item_type:  FOOD 或 POISON
            count:      每个环境放多少个
        """
        M = env_indices.shape[0]
        # 内部可用坐标（排除墙壁）
        inner_x = torch.arange(1, self.W - 1, device=self.device)
        inner_y = torch.arange(1, self.H - 1, device=self.device)
        # 所有内部坐标: (inner_count, 2)
        gx, gy = torch.meshgrid(inner_x, inner_y, indexing='ij')
        all_inner = torch.stack([gx.flatten(), gy.flatten()], dim=1)  # ((W-2)*(H-2), 2)
        n_inner = all_inner.shape[0]

        for _ in range(count):
            # 为每个环境生成随机索引（打乱选择第一个空位）
            rand_perm = torch.randint(
                0, n_inner, (M,), device=self.device, generator=self.rng
            )
            for attempt in range(n_inner):
                idx = (rand_perm + attempt) % n_inner  # (M,)
                coords = all_inner[idx]  # (M, 2)
                cx = coords[:, 0]
                cy = coords[:, 1]
                # 检查该位置是否为空
                cell_vals = self.grid[env_indices, cx, cy]
                is_empty = (cell_vals == EMPTY)
                # 放置物品（只在空位上放）
                if is_empty.any():
                    place_envs = env_indices[is_empty]
                    place_x = cx[is_empty]
                    place_y = cy[is_empty]
                    self.grid[place_envs, place_x, place_y] = item_type
                    # 标记已放置的环境，更新 rand_perm 让未放置的继续
                    if is_empty.all():
                        break
                    rand_perm = rand_perm + 1

    def get_sensor_readings(self) -> torch.Tensor:
        """批量传感器扫描（全 GPU 向量化）

        对 N 个虫子同时执行 8 方向 × SENSOR_RANGE 步的射线扫描。
        每个方向返回 3 通道：最近食物距离、最近毒物距离、最近墙壁距离。

        Returns:
            (N, 24) 张量，值域 [0, 1]，float32
        """
        N = self.N
        R = SENSOR_RANGE
        D = NUM_SENSOR_DIRECTIONS  # 8

        # 计算所有扫描坐标：(N, 8, R, 2)
        # worm_pos: (N, 1, 1, 2) + ray_deltas: (1, 8, R, 2) → (N, 8, R, 2)
        scan_coords = self.worm_pos[:, None, None, :] + self.ray_deltas[None, :, :, :]

        # 边界裁剪（防止越界访问）
        scan_x = scan_coords[:, :, :, 0].clamp(0, self.W - 1)  # (N, 8, R)
        scan_y = scan_coords[:, :, :, 1].clamp(0, self.H - 1)  # (N, 8, R)

        # 越界标记：坐标超出网格范围的视为墙壁
        oob = (
            (scan_coords[:, :, :, 0] < 0) |
            (scan_coords[:, :, :, 0] >= self.W) |
            (scan_coords[:, :, :, 1] < 0) |
            (scan_coords[:, :, :, 1] >= self.H)
        )  # (N, 8, R)

        # 批量查询所有格子类型：grid[(N,), (N,8,R), (N,8,R)]
        batch_idx = torch.arange(N, device=self.device)[:, None, None].expand_as(scan_x)
        cell_types = self.grid[batch_idx, scan_x, scan_y]  # (N, 8, R)

        # 越界位置标记为墙壁
        cell_types = torch.where(oob, torch.full_like(cell_types, WALL), cell_types)

        # 步距归一化: steps 1..R → distances 0/(R) .. (R-1)/R
        step_distances = torch.arange(R, device=self.device, dtype=torch.float32) / R  # (R,)

        # ── 计算每方向 3 通道最近距离 ──
        # 食物：第一个 FOOD 的距离，没有则 1.0
        is_food = (cell_types == FOOD)  # (N, 8, R)
        # 毒物
        is_poison = (cell_types == POISON)  # (N, 8, R)
        # 墙壁（含越界）
        is_wall = (cell_types == WALL)  # (N, 8, R)

        # 找第一个匹配位置的距离：
        # 用掩码替换非匹配位置为大值，然后取 min
        big = torch.tensor(1.0, device=self.device)

        # 食物距离：(N, 8)
        food_dists_all = torch.where(is_food, step_distances[None, None, :], big)
        food_dist, _ = food_dists_all.min(dim=2)  # (N, 8)

        # 毒物距离：(N, 8)
        poison_dists_all = torch.where(is_poison, step_distances[None, None, :], big)
        poison_dist, _ = poison_dists_all.min(dim=2)  # (N, 8)

        # 墙壁距离：(N, 8)
        wall_dists_all = torch.where(is_wall, step_distances[None, None, :], big)
        wall_dist, _ = wall_dists_all.min(dim=2)  # (N, 8)

        # 墙壁会阻挡视线——在墙壁后方的食物/毒物应不可见
        # food/poison 距离不能小于 wall 距离才有效，否则设为 1.0
        food_dist = torch.where(food_dist <= wall_dist, food_dist, big)
        poison_dist = torch.where(poison_dist <= wall_dist, poison_dist, big)

        # 交织 3 通道：(N, 8, 3) → (N, 24)
        readings = torch.stack([food_dist, poison_dist, wall_dist], dim=2)  # (N, 8, 3)
        return readings.reshape(N, -1)  # (N, 24)

    def step(self, actions: torch.Tensor) -> torch.Tensor:
        """批量执行动作

        Args:
            actions: (N,) int64 张量，每个值 0-3 代表上右下左

        Returns:
            rewards: (N,) float32 张量
        """
        N = self.N

        # 计算新位置
        offsets = self.action_offsets[actions]  # (N, 2)
        new_pos = self.worm_pos + offsets  # (N, 2)
        new_x = new_pos[:, 0]
        new_y = new_pos[:, 1]

        # 基础奖励：饥饿消耗
        rewards = torch.full((N,), -HUNGER_RATE, dtype=torch.float32, device=self.device)

        # ── 碰墙检测 ──
        out_of_bounds = (
            (new_x < 0) | (new_x >= self.W) |
            (new_y < 0) | (new_y >= self.H)
        )
        # 安全索引（越界用 0,0 代替，后续会覆盖）
        safe_x = new_x.clamp(0, self.W - 1)
        safe_y = new_y.clamp(0, self.H - 1)

        batch_idx = torch.arange(N, device=self.device)
        cell_at_new = self.grid[batch_idx, safe_x, safe_y]
        hit_wall = out_of_bounds | (cell_at_new == WALL)

        # 碰墙：留在原地 + 惩罚
        rewards = torch.where(hit_wall, rewards - WALL_PENALTY, rewards)
        # 更新位置（碰墙的不动）
        final_x = torch.where(hit_wall, self.worm_pos[:, 0], new_x)
        final_y = torch.where(hit_wall, self.worm_pos[:, 1], new_y)

        # ── 食物/毒物碰撞（只对未碰墙的有效） ──
        cell_at_final = self.grid[batch_idx, final_x, final_y]

        ate_food = (~hit_wall) & (cell_at_final == FOOD)
        hit_poison = (~hit_wall) & (cell_at_final == POISON)

        rewards = torch.where(ate_food, rewards + FOOD_ENERGY, rewards)
        rewards = torch.where(hit_poison, rewards - POISON_DAMAGE, rewards)

        # 清除被吃/碰到的格子
        clear_mask = ate_food | hit_poison
        self.grid[batch_idx[clear_mask], final_x[clear_mask], final_y[clear_mask]] = EMPTY

        # 统计
        self.food_eaten += ate_food.long()
        self.poison_hit += hit_poison.long()

        # 刷新食物和毒物（被吃/碰到后补充）
        food_envs = batch_idx[ate_food]
        if food_envs.numel() > 0:
            self._spawn_items_batch(food_envs, FOOD, 1)
        poison_envs = batch_idx[hit_poison]
        if poison_envs.numel() > 0:
            self._spawn_items_batch(poison_envs, POISON, 1)

        # ── Reward Shaping (Ng 1999) ──
        if REWARD_SHAPING_ENABLED:
            current_potential = self._food_potential_batch(final_x, final_y)
            shaping = REWARD_SHAPING_GAMMA * current_potential - self.prev_food_potential
            rewards = rewards + torch.where(
                self.has_prev_potential, REWARD_SHAPING_SCALE * shaping,
                torch.zeros_like(shaping)
            )
            self.prev_food_potential = current_potential
            self.has_prev_potential[:] = True

        # ── 更新状态 ──
        self.worm_pos[:, 0] = final_x
        self.worm_pos[:, 1] = final_y
        self.energy += rewards
        self.age += 1
        self.alive = self.energy > 0

        return rewards

    def _food_potential_batch(self, wx: torch.Tensor, wy: torch.Tensor) -> torch.Tensor:
        """批量计算食物潜力函数 Φ(s) = -min_manhattan_distance_to_food

        Args:
            wx, wy: (N,) 虫子坐标

        Returns:
            (N,) 潜力值（负的最近食物曼哈顿距离）
        """
        N = self.N
        # 找每个环境中所有食物位置
        food_mask = (self.grid == FOOD)  # (N, W, H)
        # 生成坐标网格
        gx = torch.arange(self.W, device=self.device)
        gy = torch.arange(self.H, device=self.device)
        grid_x, grid_y = torch.meshgrid(gx, gy, indexing='ij')  # (W, H)

        # 曼哈顿距离: |gx - wx| + |gy - wy| for each env
        dist_x = (grid_x[None, :, :] - wx[:, None, None]).abs()  # (N, W, H)
        dist_y = (grid_y[None, :, :] - wy[:, None, None]).abs()  # (N, W, H)
        manhattan = dist_x + dist_y  # (N, W, H)

        # 非食物位置设为大值
        big_val = float(self.W + self.H)
        manhattan = torch.where(food_mask, manhattan.float(), big_val)

        # 每个环境取最小食物距离
        min_dist, _ = manhattan.reshape(N, -1).min(dim=1)  # (N,)
        return -min_dist

    def auto_reset_dead(self) -> torch.Tensor:
        """自动重置已死亡的环境，返回死亡环境索引

        Returns:
            dead_indices: (M,) 被重置的环境索引
        """
        dead = ~self.alive
        if dead.any():
            dead_indices = torch.where(dead)[0]
            self._reset_envs(dead_indices)
            return dead_indices
        return torch.tensor([], dtype=torch.long, device=self.device)

    def get_batch_summary(self) -> dict:
        """返回所有环境的汇总统计"""
        return {
            "mean_age": self.age.float().mean().item(),
            "mean_energy": self.energy.mean().item(),
            "mean_food_eaten": self.food_eaten.float().mean().item(),
            "mean_poison_hit": self.poison_hit.float().mean().item(),
            "alive_count": self.alive.sum().item(),
            "alive_ratio": self.alive.float().mean().item(),
        }
