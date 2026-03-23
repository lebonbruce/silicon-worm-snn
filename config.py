"""
config.py — 全局配置（零硬编码）

所有超参数集中于此。实验时通过 override 字典覆盖默认值。
"""

import torch

# ═══════════════════════════════════════════════
#  设备配置
# ═══════════════════════════════════════════════

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ═══════════════════════════════════════════════
#  世界参数
# ═══════════════════════════════════════════════

WORLD_WIDTH = 10                    # 网格宽度 (v21: 20→10，回归 v13 验证配置)
WORLD_HEIGHT = 10                   # 网格高度
NUM_FOOD = 8                        # 食物数量 (12.5%密度，v13 验证配置)
NUM_POISON = 3                      # 毒物数量 (食物:毒物 ≈ 2.7:1)
FOOD_ENERGY = 20.0                  # 吃到食物恢复的能量
POISON_DAMAGE = 30.0                # 碰到毒物扣除的能量
HUNGER_RATE = 0.2                   # 每步消耗的能量
INITIAL_ENERGY = 100.0              # 初始能量 (200 步 × 0.2 = 40 基础 + 60 缓冲)
MIN_SPAWN_DISTANCE = 1              # 食物/毒物之间的最小间距
WALL_PENALTY = 0.5                  # 撞墙惩罚

# ═══════════════════════════════════════════════
#  空间模式环境 (v4: 环境复杂化)
#  大脑原理：自然环境中食物/危险不是均匀分布的，
#  而是有空间聚集性（果树丛、捕食者领地）。
#  有记忆的动物能记住「哪里有食物」「哪里危险」，
#  无记忆的只能随机游走碰运气。
# ═══════════════════════════════════════════════
SPATIAL_MODE = True                     # v21.2: 常开，空间聚集性是 Memory 发挥价值的关键
NUM_FOOD_HOTZONES = 2                   # v21.2: 3→2，适配 10×10 地图
FOOD_HOTZONE_RADIUS = 2                 # v21.2: 6→2，适配 10×10 地图
FOOD_HOTZONE_PROBABILITY = 0.85         # 食物在热区内刷新的概率
POISON_STRIP_WIDTH = 1                  # v21.2: 2→1，适配 10×10 地图
POISON_STRIP_PROBABILITY = 0.85         # 毒物在毒物带内刷新的概率

# ═══════════════════════════════════════════════
#  时序模式环境 (v5: 季节性食物热区)
#  大脑原理：自然界食物有季节周期（果实成熟期、迁徙期），
#  有时序记忆的动物能预判"什么时候去哪里觅食"，
#  无记忆的只能对当前状态做反应。
# ═══════════════════════════════════════════════
TEMPORAL_MODE = True                        # v21.2: 常开，季节性食物热区考验时序记忆
SEASON_CYCLE_EPISODES = 50                  # 一个完整"季节"周期的回合数
HOTZONE_SEASON_BOOST = 0.9                  # 旺季热区食物刷新概率（高）
HOTZONE_OFFSEASON_PROBABILITY = 0.2         # 淡季热区食物刷新概率（低）

# ═══════════════════════════════════════════════
#  传感器参数
# ═══════════════════════════════════════════════

NUM_SENSOR_DIRECTIONS = 8           # 8 方向
SENSOR_RANGE = 5                    # 传感器探测范围 (v21: 10→5，10×10世界满覆盖)
SENSOR_CHANNELS = 3                 # 每个方向 3 通道

# ═══════════════════════════════════════════════
#  SNN 大脑参数
# ═══════════════════════════════════════════════

NUM_INPUT_NEURONS = NUM_SENSOR_DIRECTIONS * SENSOR_CHANNELS  # 8 × 3 = 24
NUM_HIDDEN_NEURONS = 128            # 隐藏层神经元数量（GPU 下有余量）
NUM_OUTPUT_NEURONS = 4              # 4 个输出（上、右、下、左）
NUM_TOTAL_NEURONS = NUM_INPUT_NEURONS + NUM_HIDDEN_NEURONS + NUM_OUTPUT_NEURONS  # 156

# LIF 神经元参数（无重置版本，参考 v2 ICLR 2026 设计）
LIF_BETA = 0.85                     # 膜电位衰减系数（0=无记忆，1=完美记忆）
LIF_THRESHOLD = 0.6                 # 脉冲阈值（降低以确保信号穿透隐藏层）
SURROGATE_BETA = 5.0                # 代理梯度的 sigmoid 斜率

# e-prop 学习参数（三因子学习规则）
EPROP_LEARNING_RATE = 0.01          # 权重更新学习率
ELIGIBILITY_DECAY = 0.98            # v21.2: 0.95→0.98，窗口 ~50 SNN步 ≈ 6 行动步，覆盖多步觅食策略
NEUROMODULATOR_SCALE = 1.0          # 神经调质信号缩放

# 奖惩调制
REWARD_FOOD = 1.0                   # 吃到食物的奖励信号
REWARD_POISON = -1.0                # 碰到毒物的惩罚信号
REWARD_DECAY = 0.95                 # 奖励信号的时间衰减

# ═══════════════════════════════════════════════
#  Distributional RPE (Dabney et al. 2020 Nature)
#  大脑原理：VTA 多巴胺神经元群编码奖励分布的不同分位数，
#  而非单一标量 RPE。异质信号使学习更稳定，天然抑制极端事件。
# ═══════════════════════════════════════════════
DIST_RPE_NUM_QUANTILES = 5           # 分位数数量（多巴胺神经元群大小）
DIST_RPE_TAUS = [0.1, 0.3, 0.5, 0.7, 0.9]  # 分位数水平（悲观→乐观）
DIST_RPE_BASELINE_DECAY = 0.99       # 各分位数基线衰减率

# 突触稳态可塑性（Synaptic Scaling, Turrigiano 1998）
# 大脑原理：当神经元放电率偏离目标时，全局缩放突触权重以恢复
TARGET_SPIKE_RATE = 0.05             # 目标隐藏层放电率（5%，大脑皮层稀疏编码的典型值）
HOMEOSTASIS_RATE = 0.01              # 稳态调节步长（慢调节，避免震荡）
HOMEOSTASIS_SCALE_MIN = 0.5          # 最小缩放因子
HOMEOSTASIS_SCALE_MAX = 2.0          # 最大缩放因子

# k-WTA 稀疏化参数
KWTA_K = 25                         # 每步激活的隐藏层神经元数（≈20%）
KWTA_TEMPERATURE = 1.0              # Gumbel-softmax 温度（越低越接近硬选择）

# ═══════════════════════════════════════════════
#  连接参数
# ═══════════════════════════════════════════════

INPUT_HIDDEN_DENSITY = 0.3          # 输入→隐藏层连接密度
HIDDEN_HIDDEN_DENSITY = 0.1         # 隐藏层内部连接密度（稀疏递归）
HIDDEN_OUTPUT_DENSITY = 0.5         # 隐藏→输出层连接密度
INITIAL_WEIGHT_MEAN = 0.5           # 初始权重均值（需足够大以驱动隐藏层放电）
INITIAL_WEIGHT_STD = 0.15           # 初始权重标准差（增加多样性）

# E/I 平衡 (Dale's Law)
EXCITATORY_RATIO = 0.8              # 80% 兴奋性 / 20% 抑制性

# ═══════════════════════════════════════════════
#  仿真参数
# ═══════════════════════════════════════════════

SNN_STEPS_PER_ACTION = 8            # v21.1: 6→8，修复 4 层脑区拓扑信号传播瓶颈
MAX_STEPS = 200                     # 一轮最大步数 (v20: 500→200，快速迭代)
NUM_EPISODES = 50                   # 总回合数
SPIKE_HISTORY_WINDOW = 5            # 输出层脉冲率投票的历史窗口

# ═══════════════════════════════════════════════
#  Titans 记忆层 (Google 2024 — 适配 SNN 场景)
#  参考: v11/src/titans_memory.py + Google Titans 论文
#  大脑原理：海马体 CA1 区通过在线突触修改存储情景记忆，
#  预测误差天然产生惊讶信号驱动注意力分配。
# ═══════════════════════════════════════════════
MEMORY_DIM = 32                     # M 矩阵维度（隐藏层活动的压缩表征）
MEMORY_ONLINE_LR = 0.05             # M 矩阵在线学习率（原 0.3 → 0.05，防止快速过拟合当前轮
                                    # 导致下轮必然高惊讶，见实验分析根因 2）
MEMORY_SURPRISE_DECAY = 0.95        # 惊讶度 EMA 衰减（平滑噪声）
MEMORY_MODULATION_SCALE = 0.3       # 记忆调制隐藏层活动的强度系数（v6: 0.5→0.3，
                                    # 配合加性调制机制——加性比乘性强约10x，需降低 scale 避免过注入）
SURPRISE_FACTOR_MAX = 2.0           # 惊讶度对学习率的最大放大倍数（v6: 1.5→2.0，
                                    # 允许新奇情境下更强学习加速，配合 WEIGHT_UPDATE_CLIP 防爆炸）
WEIGHT_UPDATE_CLIP = 0.1            # 单步权重更新的最大绝对值（防止 Ep6 ΔW=121.79 的爆炸重演，见根因 1）
MEMORY_WARMUP_STEPS = 20            # 记忆调制 warmup 轮数（前 N 轮线性升温，
                                    # 避免 M 未训练时随机预测干扰决策，见根因 3）

# ═══════════════════════════════════════════════
#  v19: 仿生脑区拓扑（图定义）
#
#  核心原则：
#    1. 不同脑区接收不同输入 → 信息不对称 → 功能分化的物理基础
#    2. 层级结构：丘脑 → 感觉 → 联合 → 运动 → 信息逐层抽象
#    3. 只有运动区控制输出 → 迫使脑区合作
#    4. 反馈连接（自上而下）→ 注意力调制 + 传出副本
#    5. 每个脑区根据自身活动/惊讶度决定生长 -> "做多了就长大"
#
#  大脑原理：
#    - 视觉皮层只接收视觉信号，听觉皮层只接收听觉信号
#    - 所有感觉信号先过丘脑（门控/中继），再到皮层
#    - 皮层间有大量自上而下的反馈连接（≥ 前馈）
#    - 只有运动皮层直接控制肌肉，前额叶不能直接动手
#    - 不同区域接收的多巴胺量不同 → 学习强度不同
#
#  拓扑定义为数据，brain.py 代码对拓扑透明。
#  添加新脑区 = 在 BRAIN_REGIONS 加一行 + 在 REGION_CONNECTIONS 加连接。
# ═══════════════════════════════════════════════

# 脑区节点定义（每个脑区独立运作，结构相同但输入/输出不同）
# sensor_indices: 该脑区直接接收的传感器编号（空=不接收原始传感器）
# output: True = 该脑区连接到动作输出层（只有运动区 = True）
BRAIN_REGIONS = [
    # LAYER 0: 丘脑（感觉中继站，接收所有传感器，门控/中继到皮层）
    {"name": "thalamus",       "sensor_indices": list(range(0, 24)), "size": 48,  "max_size": 64,  "kwta_ratio": 0.30},
    # LAYER 1: 感觉皮层（各只接收自己模态 + 丘脑中继）
    {"name": "sensory_food",   "sensor_indices": list(range(0, 8)),   "size": 64,  "max_size": 96,  "kwta_ratio": 0.20},
    {"name": "sensory_poison", "sensor_indices": list(range(8, 16)),  "size": 64,  "max_size": 96,  "kwta_ratio": 0.20},
    {"name": "sensory_wall",   "sensor_indices": list(range(16, 24)), "size": 64,  "max_size": 96,  "kwta_ratio": 0.20},
    # LAYER 2: 联合皮层（整合多感觉模态，无直接传感器）
    {"name": "association",    "sensor_indices": [],                  "size": 128, "max_size": 192, "kwta_ratio": 0.15},
    # LAYER 3: 运动皮层（唯一连接输出）
    {"name": "motor",          "sensor_indices": [],                  "size": 96,  "max_size": 128, "kwta_ratio": 0.25, "output": True},
]

# 有向连接图：(源脑区名, 目标脑区名, 连接密度, 学习率缩放)
# lr_scale: 该路径的学习率在全局 EPROP_LEARNING_RATE 基础上的缩放系数
# 仅列出的路径才有跨区突触连接，未列出的路径权重永久为零
REGION_CONNECTIONS = [
    # === 前馈通路（自下而上，学习率 1.0） ===
    # 丘脑 → 感觉皮层（中继）
    ("thalamus",       "sensory_food",   0.2, 1.0),
    ("thalamus",       "sensory_poison", 0.2, 1.0),
    ("thalamus",       "sensory_wall",   0.2, 1.0),
    # 感觉皮层 → 联合皮层
    ("sensory_food",   "association",    0.3, 1.0),
    ("sensory_poison", "association",    0.3, 1.0),
    ("sensory_wall",   "association",    0.3, 1.0),
    # 联合皮层 → 运动皮层
    ("association",    "motor",          0.3, 1.0),

    # === 反馈通路（自上而下，学习率 0.3 — 反馈可塑性慢于前馈） ===
    # 联合区 → 感觉区（注意力调制）
    ("association",    "sensory_food",   0.1, 0.3),
    ("association",    "sensory_poison", 0.1, 0.3),
    ("association",    "sensory_wall",   0.1, 0.3),
    # 联合区 → 丘脑（丘脑门控）
    ("association",    "thalamus",       0.1, 0.3),
    # 运动区 → 联合区（传出副本）
    ("motor",          "association",    0.1, 0.3),
]

# 派生参数（由 BRAIN_REGIONS 自动计算，不要手动改）
NUM_BLOCKS = len(BRAIN_REGIONS)
BLOCK_SIZES = [r["size"] for r in BRAIN_REGIONS]
BLOCK_MAX_SIZES = [r["max_size"] for r in BRAIN_REGIONS]
INITIAL_HIDDEN_NEURONS = sum(BLOCK_SIZES)                      # 464
MAX_HIDDEN_NEURONS = sum(BLOCK_MAX_SIZES)                      # 672
BLOCK_SIZE = max(BLOCK_SIZES)                                  # 向后兼容
BLOCK_MAX_SIZE = max(BLOCK_MAX_SIZES)                          # 向后兼容

# 块内连接密度（不变，各块共用）
INTRA_BLOCK_DENSITY = HIDDEN_HIDDEN_DENSITY                    # 0.1

NEURONS_PER_GROWTH = 8               # 每次生长激活的新神经元数
PRUNE_WEIGHT_THRESHOLD = 0.001       # 权重 L1 范数低于此值视为"死神经元"
PRUNE_MIN_NEURONS = 24               # 每块修剪后最少保留（适配小块如丘脑 48n）

# ═══════════════════════════════════════════════
#  表征饱和度信号 (v8: 替代 surprise-based 触发)
#  大脑原理：当不同情境下的隐藏层脉冲模式过于相似时，
#  说明当前网络的编码维度不足以区分这些情境——需要更多神经元。
#  这是"用结构换算力"的核心：结构根据编码能力的饱和程度自动扩展。
# ═══════════════════════════════════════════════
SATURATION_WINDOW = 50               # 模式采样窗口大小（存储最近 N 步的脉冲模式）

# ═══════════════════════════════════════════════
#  v18: 自适应神经发生（消除所有硬编码阈值）
#  大脑原理：成体神经发生（Neurogenesis）不是定时闹钟，
#  而是由持续的环境压力信号驱动。海马体 DG 区的新生神经元产生速率
#  受压力激素（皮质醇）和环境丰富度（enrichment）的双向调节。
#  所有阈值从运行时统计数据中自适应推导，不使用人工硬编码。
# ═══════════════════════════════════════════════

# 饱和度触发：从历史分布的百分位自适应推导
# 当块饱和度超过历史第 P 百分位时 → 编码能力异常拥挤 → 触发生长
SATURATION_PERCENTILE = 90           # 百分位阈值（90 = 超过 90% 的历史值才算异常）
SATURATION_HISTORY_LEN = 50          # 维护最近 N 轮饱和度历史用于百分位计算

# 惊讶度触发：从 surprise EMA 的统计分布自适应推导
# 当惊讶度超过历史均值 + Z×σ 时 → 该块遇到全新状况 → 触发生长
# 大脑原理：新颖性检测依赖于与"正常"的相对偏差，不是绝对值
SURPRISE_ZSCORE_THRESHOLD = 2.0      # z-score 阈值（2.0 ≈ 95% 置信区间外的异常值）
SURPRISE_HISTORY_LEN = 100           # 维护最近 N 轮 surprise 历史用于均值/方差计算

# 冷却期：基于生长后性能恢复的自适应机制
# 大脑原理：新生神经元需要数周才能整合入现有回路（Ge et al., 2006 Nature）
# 我们用"生长后性能是否恢复到生长前水平"来判断整合是否完成
GROWTH_RECOVERY_WINDOW = 10          # 生长后观察 N 轮的食物效率，判断新神经元是否已整合
GROWTH_RECOVERY_RATIO = 0.8          # 恢复到生长前水平的 80% 即视为整合完成
GROWTH_MIN_COOLDOWN = 20             # 最短冷却期（物理下界：新连接至少需要一些训练轮次）
GROWTH_MAX_COOLDOWN = 500            # 最长冷却期（防止永不生长的安全阀）

# 修剪触发：基于突触稳定性而非固定间隔
# 大脑原理：突触修剪发生在连接强度长期低于功能阈值时（Huttenlocher, 1979）
# 而非按固定日程表执行。当权重变化量持续低迷 → 网络已稳定 → 修剪弱连接
PRUNE_STABILITY_WINDOW = 30          # 权重变化量检查窗口（最近 N 轮）
PRUNE_STABILITY_RATIO = 0.5          # 近期变化 < 历史均值 × 此值 → 稳定 → 触发修剪

# ═══════════════════════════════════════════════
#  v13.4: L2 权重正则化（防止长期学习的权重漂移）
#  大脑原理：突触权重受稳态约束，不会无限增长/漂移。
#  e-prop 长期运行（300+ 轮）后权重进入损害学习的配置，
#  L2 正则化（weight decay）提供回弹力防止漂移。
# ═══════════════════════════════════════════════
WEIGHT_L2_REGULARIZATION = 0.0001   # 每次权重更新后的 L2 收缩强度
                                     # 0.0001 = 每步权重向 0 收缩 0.01%
                                     # 足以防止 1000+ 轮漂移，不干扰正常学习

# ═══════════════════════════════════════════════
#  v25: 输出层量级控制（修复输出层 100% 饱和问题）
#  根因：原 W_ho 初始化 mean=0.5，经 8 SNN 步累积 v_output=169（阈值 0.6 的 282x）
#  导致 32/32 输出神经元每步全放电，完全丧失对不同输入的判别力。
#  修复：Xavier 初始化 + weight clamp + 输出层 k-WTA
# ═══════════════════════════════════════════════
OUTPUT_WEIGHT_SCALE = 3.0            # W_ho Xavier 初始化的额外缩放因子
                                     # v27: 实测 0.02→v_out=0.009, 0.2→0.12, 1.0→0.35
                                     # 需要 ~3.0 让 v_output 达到 threshold=0.6 附近
                                     # W_ho 非零率仅 7%（_w_ho_mask 只保留 motor 区通路）
                                     # k-WTA 限制最多 8/32 放电，防止饱和
OUTPUT_WEIGHT_CLAMP = 3.0            # W_ho 权重绝对值上界（配合 SCALE=3.0）
OUTPUT_KWTA_RATIO = 0.25             # 输出层 k-WTA 比例（32×0.25=8 个神经元放电）
DELTA_LEARNING_RATE = 0.01           # v28: Delta rule 学习率
                                     # v27 的 0.001 太弱——追不上 L2 衰减
                                     # (1-0.0001)^(2000×8) ≈ 0.20，W_ho 衰减 80%
                                     # 0.01 → 每步更新量 ~1e-4 vs L2 衰减 ~5e-5
                                     # 学习速率 > 衰减速率，输出层不再死掉


# ═══════════════════════════════════════════════
#  渲染参数
# ═══════════════════════════════════════════════

CELL_SIZE = 32                      # 每个网格格子的像素大小 (v13: 16→32，小世界放大显示)
PANEL_WIDTH = 300
WINDOW_WIDTH = WORLD_WIDTH * CELL_SIZE + PANEL_WIDTH
WINDOW_HEIGHT = WORLD_HEIGHT * CELL_SIZE
FPS = 30
TRAIL_LENGTH = 50

# ═══════════════════════════════════════════════
#  v13: 距离梯度奖励 (Reward Shaping, Ng 1999 ICML)
#  potential-based shaping 不改变最优策略，但让每步都有非零 RPE。
#  大脑原理：化学趋向性 (chemotaxis)——“越来越暖”比“随机撞到”学习效率高几个数量级。
# ═══════════════════════════════════════════════
REWARD_SHAPING_ENABLED = True           # v21.2: 重新启用，但 scale 降低到 0.1
REWARD_SHAPING_GAMMA = 0.99             # 折扣因子（potential-based shaping 公式中的 γ）
REWARD_SHAPING_SCALE = 0.1              # v21.2: 0.8→0.1，微弱引导而非支配学习信号

# ═══════════════════════════════════════════════
#  v13: 惊讶驱动探索 (Intrinsic Motivation)
#  Memory 的惊讶度 → 探索奖励，不熟悉的状态 → 正奖励 → 鼓励探索未知。
#  Phase 2 独有（Phase 1 无 Memory，无此能力）。
#  文献：Curiosity-driven exploration (Pathak 2017 ICML)
# ═══════════════════════════════════════════════
INTRINSIC_REWARD_ENABLED = True         # 是否启用惊讶探索奖励
INTRINSIC_REWARD_COEFF = 0.05            # v13.1: 0.5→0.05（0.5 淹没环境信号，严重损害学习）

# ═══════════════════════════════════════════════
#  v14: 连续 2D 水生环境参数
#  brain.py 不改——同一个大脑面对更复杂的世界。
# ═══════════════════════════════════════════════

# ── 世界空间 ──
CONT_WORLD_SIZE = 100.0                 # 连续世界边长（v14.1: 200→100，面积 4x 缩小）
CONT_DT = 1.0                           # 物理模拟时间步长
CONT_DRAG = 0.5                         # 水阻力系数（终端速度 = max_thrust/drag = 10）
CONT_MAX_THRUST = 5.0                   # 最大前进推力
CONT_MAX_TORQUE = 3.0                   # 最大转向力矩（rad/s²）
CONT_MASS = 1.0                         # 生物体质量
CONT_BASAL_THRUST = 2.0                 # 基础游泳推力（仿生 CPG：无信号也游动）

# ── 食物/毒物 ──
CONT_NUM_FOOD = 20                      # 食物数量（v14.1: 12→20，密度 0.2%）
CONT_NUM_POISON = 8                     # 毒物数量（v14.1: 6→8，食物:毒物 = 2.5:1）
CONT_FOOD_ENERGY = 20.0                 # 吃到食物恢复的能量
CONT_POISON_DAMAGE = 30.0               # 碰到毒物扣除的能量
CONT_EAT_RADIUS = 4.0                   # 吃食物/碰毒物的触碰半径（v14.1: 3→4）
CONT_HUNGER_RATE = 0.2                  # 每步饥饿消耗
CONT_INITIAL_ENERGY = 100.0             # 初始能量

# ── 传感器 ──
CONT_SENSOR_RADIUS = 25.0              # 化学梯度感知半径（v14.1: 30→25，100×100 中覆盖 ~20%）
CONT_GRADIENT_DECAY = 25.0             # 梯度场衰减（v14.1: 30→25 配合新传感器半径）
CONT_SENSOR_RAY_STEPS = 6              # 射线采样点数

# ── 物理碰撞 ──
CONT_WALL_RESTITUTION = 0.3            # 碰墙弹性恢复系数
CONT_WALL_PENALTY = 0.5                # 碰墙能量惩罚

# ── 仿真参数 ──
CONT_MAX_STEPS = 500                    # 每轮最大步数

# ── Reward Shaping ──
CONT_REWARD_SHAPING_ENABLED = True      # 距离梯度奖励
CONT_REWARD_SHAPING_GAMMA = 0.99        # 折扣因子
CONT_REWARD_SHAPING_SCALE = 0.3         # 梯度奖励缩放

# ── 部分可观测（v14.2: 让 Memory 有用的关键设计）──
# 大脑原理：真实感觉系统是有噪声的——不是每步都能精确感知所有方向。
# 随机遮蔽部分传感器通道，迫使大脑整合多步不完整观测。
# Phase 1（无记忆）每步独立感知，信息不完整→行为不稳定。
# Phase 2（有记忆）融合历史观测→构建完整环境画面→行为更优。
CONT_SENSOR_DROPOUT = 0.4               # 每步随机遮蔽 40% 传感器通道

# ── 食物热区（v14.2: 空间结构让记忆有价值）──
# 大脑原理：自然环境中食物聚集分布（果树丛、猎物栖息地）。
# 有空间记忆的动物记住"哪里有食物"→迅速返回→效率高。
# 无记忆的只能每次重新搜索。
CONT_SPATIAL_MODE = True                # 启用食物热区
CONT_NUM_HOTZONES = 3                   # 3 个食物热区
CONT_HOTZONE_RADIUS = 20.0             # 热区半径（100×100 中占 ~12%）
CONT_HOTZONE_PROBABILITY = 0.8         # 80% 食物在热区内刷新

# ── 季节循环 (v14.3: 时序环境变化考验灾难性遗忘与泛化) ──
# 大脑原理：环境随季节缓慢变化，食物热区迁移。
# 要求大脑不仅要记住哪里有食物，还要能够根据长期时序线索更新情景记忆。
TEMPORAL_MODE = True                   # 开启动态时序环境
SEASON_CYCLE_EPISODES = 50             # 每隔 50 回合环境热区发生一次整体迁移

# ═══════════════════════════════════════════════
#  v14 T-maze: 延迟选择任务（显式需要工作记忆）
#  大脑原理：动物必须根据早期线索在延迟后做选择。
#  提示在起点给出，到达交叉点时已消散——
#  没有记忆的 Phase 1 只能猜（50%），有 Memory 的 Phase 2 应 >50%。
# ═══════════════════════════════════════════════
TMAZE_CORRIDOR_WIDTH = 10.0             # 通道宽度
TMAZE_CORRIDOR_LENGTH = 50.0            # 主通道长度（从起点到 T 交叉点）
TMAZE_ARM_LENGTH = 30.0                 # T 臂长度
TMAZE_CUE_STRENGTH = 0.8               # 提示信号强度 [0, 1]
TMAZE_CUE_DURATION = 5                  # 提示信号持续步数
TMAZE_REWARD = 30.0                     # 正确选择奖励
TMAZE_WRONG_PENALTY = 5.0              # 错误选择惩罚


