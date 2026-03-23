"""
world_cloze.py — Embedding 空间 Cloze 填空环境

将 2D 觅食世界替换为语义空间中的填空任务：
  - 输入：上下文 token 的 embedding 拼接（类比：传感器读数）
  - 动作：SNN 输出的 spike 模式 → 解码为 predicted embedding（类比：移动方向）
  - 奖励：cosine_similarity(predicted, target) → food/poison 逻辑

设计原则：
  - 与 world.py 保持相同的接口 (get_sensor_readings, step)
  - SNN brain.py 零改动复用
  - 资格迹窗口 = 在语义空间中"导航"到正确答案的多步过程
"""

import torch
import numpy as np
from typing import Tuple, Dict, List

from config import DEVICE


class ClozeCorpus:
    """简易字符级语料库 + cloze 任务生成器

    MVP 阶段使用字符级建模:
      - 词表: 26 小写字母 + 空格 + 句号 = 28 tokens
      - 训练语料: 简单英文句子
      - Cloze 任务: 给定 context_window 个字符, 预测下一个字符
    """

    # 固定词表
    VOCAB = list("abcdefghijklmnopqrstuvwxyz .")
    VOCAB_SIZE = len(VOCAB)  # 28
    CHAR_TO_IDX = {c: i for i, c in enumerate(VOCAB)}

    # 简单训练语料（充分覆盖常见 bigram 和 trigram）
    CORPUS_TEXTS = [
        "the cat sat on the mat.",
        "a dog ran in the park.",
        "she likes to eat fish.",
        "he reads a big red book.",
        "the sun is bright and warm.",
        "birds can fly in the sky.",
        "the fox ran over the hill.",
        "i like to play with cats.",
        "the moon shines at night.",
        "rain falls on the green grass.",
        "he went to the old shop.",
        "she saw a small blue bird.",
        "the wind blows from the west.",
        "fish swim in the deep sea.",
        "we run fast in the cold air.",
        "a tall tree grows by the road.",
        "the boy sits on a big rock.",
        "she sings a song at dawn.",
        "he gave her a red rose.",
        "the boat sails on the lake.",
    ]

    def __init__(self, embedding_dim: int, context_window: int,
                 seed: int = 42):
        """
        Args:
            embedding_dim: embedding 向量维度
            context_window: 上下文窗口大小（字符数）
            seed: 随机种子
        """
        self.embedding_dim = embedding_dim
        self.context_window = context_window
        self.rng = np.random.RandomState(seed)

        # 生成固定的 embedding 矩阵（正交初始化 → 最大化区分度）
        self.embeddings = self._init_embeddings()

        # 预处理语料为 token 索引序列
        self.corpus_indices = self._tokenize_corpus()

        # 生成所有合法的 cloze 样本
        self.samples = self._generate_samples()
        self.sample_idx = 0

        # 打乱顺序
        self.rng.shuffle(self.samples)

    def _init_embeddings(self) -> torch.Tensor:
        """初始化 embedding —— 值域 [0,1]（兼容 brain 的 Bernoulli rate coding）

        brain.step() 内部使用 torch.bernoulli(sensor_readings) 生成输入脉冲，
        因此所有 embedding 值必须在 [0,1] 范围内。

        策略：随机初始化后 sigmoid 映射，确保不同字符间有足够区分度。
        """
        torch.manual_seed(42)  # 固定 embedding 种子，确保跨实验一致
        random_matrix = torch.randn(self.VOCAB_SIZE, self.embedding_dim)
        # sigmoid 将任意实数映射到 (0, 1)
        emb = torch.sigmoid(random_matrix * 2.0).to(DEVICE)  # *2.0 增大方差 → 更分散
        # 预计算行归一化版本（专用于余弦相似度计算）
        # 如果直接用未归一化的 emb 与归一化的 pred 做点积，
        # 结果 != 余弦相似度，得到的数字可能超过 1.0。
        # 预先归一化避免每次计算时重复计算。
        self._emb_normed = emb / (emb.norm(dim=1, keepdim=True) + 1e-8)
        return emb

    def _tokenize_corpus(self) -> List[List[int]]:
        """将文本语料转为 token 索引序列"""
        result = []
        for text in self.CORPUS_TEXTS:
            indices = []
            for ch in text:
                if ch in self.CHAR_TO_IDX:
                    indices.append(self.CHAR_TO_IDX[ch])
            result.append(indices)
        return result

    def _generate_samples(self) -> List[Tuple[List[int], int]]:
        """生成所有 (context, target) 样本对"""
        samples = []
        for seq in self.corpus_indices:
            for i in range(len(seq) - self.context_window):
                context = seq[i:i + self.context_window]
                target = seq[i + self.context_window]
                samples.append((context, target))
        return samples

    def get_next_sample(self) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """获取下一个 cloze 样本

        Returns:
            context_emb: (context_window * embedding_dim,) 拼接的上下文 embedding
            target_emb: (embedding_dim,) 目标 token embedding
            target_idx: 目标 token 的词表索引
        """
        if self.sample_idx >= len(self.samples):
            # 一轮遍历完, 重新打乱
            self.rng.shuffle(self.samples)
            self.sample_idx = 0

        context_indices, target_idx = self.samples[self.sample_idx]
        self.sample_idx += 1

        # 拼接 context embeddings
        context_embs = self.embeddings[context_indices]  # (cw, dim)
        context_flat = context_embs.reshape(-1)  # (cw * dim,)

        target_emb = self.embeddings[target_idx]  # (dim,)

        return context_flat, target_emb, target_idx

    def decode_nearest(self, predicted_emb: torch.Tensor) -> Tuple[int, float]:
        """在词表中找到最近邻 token

        Args:
            predicted_emb: (embedding_dim,) 预测的 embedding

        Returns:
            nearest_idx: 最近邻 token 索引
            similarity: 余弦相似度 [-1, 1]
        """
        # 将预测向量归一化
        pred_norm = predicted_emb / (predicted_emb.norm() + 1e-8)
        # 直接用预计算的归一化 embedding 矩阵做点积，结果就是余弦相似度
        similarities = torch.mv(self._emb_normed, pred_norm)
        nearest_idx = similarities.argmax().item()
        similarity = similarities[nearest_idx].item()
        return nearest_idx, similarity

    @property
    def num_samples(self) -> int:
        return len(self.samples)

    @property
    def input_dim(self) -> int:
        """传感器输入维度 = context_window × embedding_dim"""
        return self.context_window * self.embedding_dim

    @property
    def output_dim(self) -> int:
        """输出维度 = embedding_dim"""
        return self.embedding_dim


class ClozeWorld:
    """Cloze 填空环境 — 与 world.py 同接口

    将语义空间中的 token 预测任务包装为类 觅食 接口:
      - get_sensor_readings() → context embedding (类比: 周围环境传感器)
      - step(action) → reward (类比: 吃到食物或中毒)

    reward 映射:
      - cos_sim > 0.8 (top-1 正确)  → 大正奖励 (+1.0) = "找到食物"
      - cos_sim > 0.5               → 小正奖励 (+0.3) = "接近食物"
      - cos_sim > 0.2               → 零奖励 (0.0)    = "在探索"
      - cos_sim ≤ 0.2               → 负奖励 (-0.5)   = "走向毒物"
    """

    # reward shaping 阈值（类比觅食世界的距离梯度）
    REWARD_CORRECT = 1.0       # 完全正确（top-1 匹配）
    REWARD_CLOSE = 0.3         # 语义接近
    REWARD_NEUTRAL = 0.0       # 无关
    REWARD_WRONG = -0.5        # 语义远离
    THRESHOLD_CORRECT = 0.8    # top-1 正确阈值
    THRESHOLD_CLOSE = 0.5      # 接近阈值
    THRESHOLD_WRONG = 0.2      # 错误阈值

    def __init__(self, embedding_dim: int = 32, context_window: int = 5,
                 steps_per_sample: int = 8, seed: int = 42):
        """
        Args:
            embedding_dim: embedding 向量维度
            context_window: 上下文窗口大小
            steps_per_sample: 每个 cloze 样本允许的 action 步数
                              （SNN 需要多步 spike 积累来"导航"到正确 embedding）
            seed: 随机种子
        """
        self.embedding_dim = embedding_dim
        self.context_window = context_window
        self.steps_per_sample = steps_per_sample

        # 语料库
        self.corpus = ClozeCorpus(embedding_dim, context_window, seed)

        # 当前样本状态
        self.current_context: torch.Tensor = None
        self.current_target_emb: torch.Tensor = None
        self.current_target_idx: int = -1
        self.step_in_sample: int = 0

        # 累积预测 embedding（多步 spike 积累）
        self.accumulated_output = torch.zeros(embedding_dim, device=DEVICE)

        # 统计
        self.total_correct = 0
        self.total_top5 = 0
        self.total_samples = 0
        self.total_similarity = 0.0

        # 加载第一个样本
        self._load_next_sample()

    def _load_next_sample(self) -> None:
        """加载下一个 cloze 样本"""
        self.current_context, self.current_target_emb, self.current_target_idx = \
            self.corpus.get_next_sample()
        self.step_in_sample = 0
        self.accumulated_output.zero_()

    def get_sensor_readings(self, x: int = 0, y: int = 0) -> torch.Tensor:
        """返回当前上下文的 embedding 向量（替代 2D 传感器）

        参数 x, y 仅为兼容接口, 不使用。

        Returns:
            context_embedding: (context_window * embedding_dim,) 传感输入
        """
        return self.current_context

    def step(self, x: int, y: int, action: int
             ) -> Tuple[int, int, float, Dict]:
        """处理一次 SNN 输出, 评估并返回奖励

        在 cloze 世界中, action 是 SNN 的 argmax 输出 (0~output_dim-1)。
        但真正有意义的是整个 output spike pattern, 由 worm_cloze 传入。

        这里的 action 用于兼容接口。真正的 prediction 评估
        在 worm_cloze.py 中通过直接访问 brain 的 spike_output 完成。

        Returns:
            (0, 0, reward, info_dict) — x,y 不变（无物理位置）
        """
        self.step_in_sample += 1

        # 检查是否到达当前样本的最后一步 → 评估并换下一个样本
        sample_done = self.step_in_sample >= self.steps_per_sample

        if sample_done:
            # 评估累积预测
            nearest_idx, similarity = self.corpus.decode_nearest(
                self.accumulated_output
            )

            # 计算 top-5（使用预归一化 embedding 保证 cosine 正确性）
            pred_norm = self.accumulated_output / (
                self.accumulated_output.norm() + 1e-8
            )
            all_sims = torch.mv(self.corpus._emb_normed, pred_norm)
            _, top5_indices = all_sims.topk(5)
            is_top5 = self.current_target_idx in top5_indices.tolist()

            # 映射到奖励
            is_correct = nearest_idx == self.current_target_idx
            if is_correct:
                reward = self.REWARD_CORRECT
            elif similarity > self.THRESHOLD_CLOSE:
                reward = self.REWARD_CLOSE
            elif similarity > self.THRESHOLD_WRONG:
                reward = self.REWARD_NEUTRAL
            else:
                reward = self.REWARD_WRONG

            # 更新统计
            self.total_samples += 1
            self.total_similarity += similarity
            if is_correct:
                self.total_correct += 1
            if is_top5:
                self.total_top5 += 1

            # 构建信息
            info = {
                "ate_food": is_correct,        # 正确 = 找到食物
                "hit_poison": (not is_correct and similarity < self.THRESHOLD_WRONG),
                "hit_wall": False,
                "action_name": f"predict:{self.corpus.VOCAB[nearest_idx]}",
                "sample_done": True,
                "target_char": self.corpus.VOCAB[self.current_target_idx],
                "predicted_char": self.corpus.VOCAB[nearest_idx],
                "similarity": similarity,
                "is_top5": is_top5,
            }

            # 加载下一个样本
            self._load_next_sample()

            return 0, 0, reward, info
        else:
            # 中间步骤 — 提供 shaping reward（距离梯度）
            # 累积输出会在 worm_cloze 中更新
            info = {
                "ate_food": False,
                "hit_poison": False,
                "hit_wall": False,
                "action_name": "accumulating",
                "sample_done": False,
            }
            return 0, 0, 0.0, info

    def accumulate_output(self, spike_output: torch.Tensor) -> None:
        """累积 SNN 输出 spike 到预测 embedding

        每个 SNN step 的 output spike 贡献一部分到最终预测。
        这等价于在 embedding 空间中"逐步导航"。

        Args:
            spike_output: (output_dim,) 本步的输出脉冲
        """
        self.accumulated_output += spike_output

    def get_worm_start_position(self) -> Tuple[int, int]:
        """兼容接口 — cloze 世界无物理位置"""
        return 0, 0

    def get_stats(self) -> Dict:
        """返回当前统计"""
        n = max(1, self.total_samples)
        return {
            "total_samples": self.total_samples,
            "top1_accuracy": self.total_correct / n,
            "top5_accuracy": self.total_top5 / n,
            "avg_similarity": self.total_similarity / n,
        }

    def reset_stats(self) -> None:
        """重置统计（每个 episode 开始时调用）"""
        self.total_correct = 0
        self.total_top5 = 0
        self.total_samples = 0
        self.total_similarity = 0.0

    @property
    def width(self) -> int:
        return 1  # 兼容

    @property
    def height(self) -> int:
        return 1  # 兼容
