"""
experiment_cloze_streaming.py — 流式单遍 Cloze 实验（v24 Phase 2）

核心设计：
  - 每个 cloze 样本只出现一次（单遍/one-pass）
  - 使用 brain_sparse.py 的稀疏连接 SNN
  - 滑动窗口评估（最近 100 样本的移动平均 top-1/top-5）
  - 语料通过 Markov 链无限生成新句子

验证命题：SNN 能否在流式单遍条件下持续提升学习曲线？
"""

import sys
import os
import time
import argparse
import importlib
import json
from collections import deque

import torch
import numpy as np

# ── 动态配置（必须在 import brain 之前） ──
CLOZE_CONTEXT_WINDOW = 5  # 默认值，可通过 --context-window CLI 修改
CLOZE_STEPS_PER_SAMPLE = 8

import config

def _setup_config(embedding_dim: int):
    """根据 embedding 维度和 context window 动态配置网络结构

    v30: 脑区大小按 n_input 比例缩放，确保神经元/输入比合理。
    默认配置 (dim=32, ctx=5): n_input=160, hidden=240
    扩大配置 (dim=64, ctx=15): n_input=960, hidden 按比例扩大
    """
    n_input = CLOZE_CONTEXT_WINDOW * embedding_dim
    config.NUM_INPUT_NEURONS = n_input
    config.NUM_OUTPUT_NEURONS = embedding_dim
    config.MAX_STEPS_PER_EPISODE = 10**9
    config.SPATIAL_MODE = False
    config.TEMPORAL_MODE = False

    # 脑区大小按输入规模缩放（基线: n_input=160 对应 hidden=240）
    scale = max(1.0, n_input / 160.0)
    def s(base):
        return max(16, int(base * scale))

    config.BRAIN_REGIONS = [
        {"name": "thalamus",       "sensor_indices": list(range(n_input)), "size": s(48),  "max_size": s(64),  "kwta_ratio": 0.30},
        {"name": "sensory_food",   "sensor_indices": [],                   "size": s(32),  "max_size": s(48),  "kwta_ratio": 0.20},
        {"name": "sensory_poison", "sensor_indices": [],                   "size": s(32),  "max_size": s(48),  "kwta_ratio": 0.20},
        {"name": "sensory_wall",   "sensor_indices": [],                   "size": s(32),  "max_size": s(48),  "kwta_ratio": 0.20},
        {"name": "association",    "sensor_indices": [],                   "size": s(64),  "max_size": s(96),  "kwta_ratio": 0.15, "output": True},
        {"name": "motor",          "sensor_indices": [],                   "size": s(32),  "max_size": s(48),  "kwta_ratio": 0.25, "output": True},
    ]
    config.NUM_BLOCKS = len(config.BRAIN_REGIONS)
    config.BLOCK_SIZES = [r["size"] for r in config.BRAIN_REGIONS]
    config.BLOCK_MAX_SIZES = [r["max_size"] for r in config.BRAIN_REGIONS]
    config.NUM_HIDDEN_NEURONS = sum(config.BLOCK_SIZES)
    config.MAX_HIDDEN_NEURONS = sum(config.BLOCK_MAX_SIZES)
    config.INITIAL_HIDDEN_NEURONS = config.NUM_HIDDEN_NEURONS
    config.BLOCK_SIZE = max(config.BLOCK_SIZES)
    config.BLOCK_MAX_SIZE = max(config.BLOCK_MAX_SIZES)
    config.KWTA_K = max(5, config.NUM_HIDDEN_NEURONS // 8)


# ══════════════════════════════════════════════════
#  流式语料生成器：基于字符级 Markov 链无限生成
# ══════════════════════════════════════════════════

class MarkovTextGenerator:
    """字符级 Markov 链文本生成器

    从种子语料学习 bigram/trigram 概率分布，
    然后无限生成新句子（每句不同）。

    大脑原理：训练数据不应是固定集合。
    真实世界是非平稳的、持续涌入新信息的流。
    """

    VOCAB = list("abcdefghijklmnopqrstuvwxyz .")
    CHAR_TO_IDX = {c: i for i, c in enumerate(VOCAB)}

    # 种子语料（用于学习统计分布）
    SEED_TEXTS = [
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
        "they walk along the river bank.",
        "my friend has a cute pet.",
        "the star glows in the dark.",
        "an old man fed the ducks.",
        "the girl drew a nice map.",
        "hot tea warms the cold hands.",
        "the king wore a gold crown.",
        "a white owl sits in the tree.",
        "the farm has cows and sheep.",
        "we found a shell on the beach.",
    ]

    def __init__(self, order: int = 3, seed: int = 42):
        self.order = order
        self.rng = np.random.RandomState(seed)
        self.transitions = {}
        self._build_model()

    def _build_model(self):
        for text in self.SEED_TEXTS:
            filtered = ''.join(c for c in text if c in self.CHAR_TO_IDX)
            for i in range(len(filtered) - self.order):
                key = tuple(filtered[i:i + self.order])
                next_char = filtered[i + self.order]
                if key not in self.transitions:
                    self.transitions[key] = []
                self.transitions[key].append(next_char)

    def generate_sentence(self, min_len: int = 10, max_len: int = 40) -> str:
        keys = list(self.transitions.keys())
        if not keys:
            return "the cat sat on the mat."
        start = keys[self.rng.randint(len(keys))]
        result = list(start)
        for _ in range(max_len - self.order):
            key = tuple(result[-self.order:])
            if key in self.transitions:
                candidates = self.transitions[key]
                next_char = candidates[self.rng.randint(len(candidates))]
            else:
                next_char = self.VOCAB[self.rng.randint(len(self.VOCAB))]
            result.append(next_char)
            if next_char == '.' and len(result) >= min_len:
                break
        text = ''.join(result)
        if not text.endswith('.'):
            text += '.'
        return text


class ChineseMarkovTextGenerator:
    """v26: 中文字符级 Markov 链文本生成器"""

    VOCAB = list("我你他她它的地得了是不在有人这中大来上下小子好时天年了到")
    CHAR_TO_IDX = {c: i for i, c in enumerate(VOCAB)}

    SEED_TEXTS = [
        "我在这个大地上",
        "你是一个好人",
        "他来到了这个地",
        "她的孩子不大",
        "天上有大天",
        "我来到了大地",
        "你不在这个地",
        "他是个好子子",
        "她得到了好的",
        "这个人不大好",
        "有人在这个天上",
        "你的子子来了",
        "大子子到了地",
        "她是个好的人",
        "小子子不在了",
        "他到了这个地",
        "年中天大地上",
        "你来到了天上",
        "我不在这个天",
        "这个小子子好",
        "大人到了这地",
        "有他在这个年",
    ]

    def __init__(self, order: int = 2, seed: int = 42):
        self.order = order
        self.rng = np.random.RandomState(seed)
        self.transitions = {}
        self._build_model()

    def _build_model(self):
        for text in self.SEED_TEXTS:
            filtered = ''.join(c for c in text if c in self.CHAR_TO_IDX)
            for i in range(len(filtered) - self.order):
                key = tuple(filtered[i:i + self.order])
                next_char = filtered[i + self.order]
                if key not in self.transitions:
                    self.transitions[key] = []
                self.transitions[key].append(next_char)

    def generate_sentence(self, min_len: int = 6, max_len: int = 15) -> str:
        keys = list(self.transitions.keys())
        if not keys:
            return "我在这个地"
        start = keys[self.rng.randint(len(keys))]
        result = list(start)
        for _ in range(max_len - self.order):
            key = tuple(result[-self.order:])
            if key in self.transitions:
                candidates = self.transitions[key]
                next_char = candidates[self.rng.randint(len(candidates))]
            else:
                next_char = self.VOCAB[self.rng.randint(len(self.VOCAB))]
            result.append(next_char)
            if len(result) >= min_len and self.rng.random() < 0.3:
                break
        return ''.join(result)


class RepetitiveChineseCorpus:
    """v27: 高重复规律性中文语料——让 Memory 有机会学习

    核心设计：
      - 固定 8 条句子循环出现（每条出现 ~1250 次 / 10K 样本）
      - 每条句子有明确的 bigram 规律可学：
        "我在这个大地上" → 看到"在"后面一定是"这"，看到"地"后面一定是"上"
      - Memory 存储 spike pattern → 下次遇到同样的 context → 检索正确答案

    与 MarkovTextGenerator 的区别：
      Markov = 随机生成新句子（模式不可预测）
      Repetitive = 固定句子循环（模式 100% 可预测）
    """

    # 每条句子仅使用 VOCAB_ZH 中的字符，确保无过滤丢失
    SENTENCES = [
        "我在这大地上",
        "你是好人不在了",
        "他来到了这地",
        "她的子不大好的",
        "天上有大人来了",
        "我得到了好的地",
        "你不在这天上",
        "他是好人到了",
    ]

    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)
        self._idx = 0

    def generate_sentence(self, min_len: int = 6, max_len: int = 15) -> str:
        """循环返回固定句子"""
        sentence = self.SENTENCES[self._idx % len(self.SENTENCES)]
        self._idx += 1
        return sentence


class _EmbeddingMixin:
    """共享的 embedding 初始化和解码逻辑"""
    # 英文词汇表
    VOCAB_EN = list("abcdefghijklmnopqrstuvwxyz .")
    # v26: 中文词汇表（30 个常用字）
    VOCAB_ZH = list("我你他她它的地得了是不在有人这中大来上下小子好时天年了到")

    VOCAB = VOCAB_EN  # 默认英文，运行时可切换
    VOCAB_SIZE = len(VOCAB)
    CHAR_TO_IDX = {c: i for i, c in enumerate(VOCAB)}

    @classmethod
    def set_lang(cls, lang: str):
        """切换语言"""
        if lang == 'zh':
            cls.VOCAB = cls.VOCAB_ZH
        else:
            cls.VOCAB = cls.VOCAB_EN
        cls.VOCAB_SIZE = len(cls.VOCAB)
        cls.CHAR_TO_IDX = {c: i for i, c in enumerate(cls.VOCAB)}

    def _init_embeddings(self, embedding_dim):
        """v25 P0-2: QR 正交初始化——token 在 embedding 空间中近似正交

        支持任意 vocab_size：
        - 当 vocab_size <= embedding_dim 时：QR 分解取完全正交向量
        - 当 vocab_size > embedding_dim 时：取 QR 的 Q 矩阵加随机扰动
        """
        self.embedding_dim = embedding_dim
        torch.manual_seed(42)
        if self.VOCAB_SIZE <= embedding_dim:
            random_matrix = torch.randn(embedding_dim, self.VOCAB_SIZE)
            Q, _ = torch.linalg.qr(random_matrix)
            self.embeddings = Q.T[:self.VOCAB_SIZE].to(config.DEVICE)
        else:
            random_matrix = torch.randn(self.VOCAB_SIZE, embedding_dim)
            Q, _ = torch.linalg.qr(random_matrix.T)
            base = Q.T[:embedding_dim]  # (emb_dim, emb_dim) 正交基
            extra = torch.randn(self.VOCAB_SIZE - embedding_dim, embedding_dim) * 0.3
            self.embeddings = torch.cat([base, extra], dim=0).to(config.DEVICE)
        # 归一化
        self.embeddings = self.embeddings / (self.embeddings.norm(dim=1, keepdim=True) + 1e-8)
        self._emb_normed = self.embeddings.clone()

    def _indices_to_sample(self, indices, pos, context_window):
        """将 token 索引序列转为 (context_emb, target_emb, target_idx)"""
        context_indices = indices[pos:pos + context_window]
        target_idx = indices[pos + context_window]
        context_t = torch.tensor(context_indices, dtype=torch.long, device=config.DEVICE)
        context_embs = self.embeddings[context_t]
        context_flat = context_embs.reshape(-1)
        target_emb = self.embeddings[target_idx]
        return context_flat, target_emb, target_idx

    def decode_nearest(self, predicted_emb):
        pred_norm = predicted_emb / (predicted_emb.norm() + 1e-8)
        similarities = torch.mv(self._emb_normed, pred_norm)
        nearest_idx = similarities.argmax().item()
        similarity = similarities[nearest_idx].item()
        return nearest_idx, similarity


class StreamingClozeCorpus(_EmbeddingMixin):
    """流式 Cloze 语料——Markov 生成，每个样本只出现一次"""

    def __init__(self, embedding_dim: int, context_window: int,
                 seed: int = 42):
        self.context_window = context_window
        # v27: 中文使用重复语料（让 Memory 有机会学习固定模式）
        if self.VOCAB == self.VOCAB_ZH:
            self.generator = RepetitiveChineseCorpus(seed=seed)
        else:
            self.generator = MarkovTextGenerator(order=3, seed=seed)
        self._init_embeddings(embedding_dim)
        self._sentence_indices: list = []
        self._pos_in_sentence: int = 0
        self.total_generated = 0

    def get_next_sample(self):
        while self._pos_in_sentence + self.context_window >= len(self._sentence_indices):
            sentence = self.generator.generate_sentence()
            self._sentence_indices = [
                self.CHAR_TO_IDX[c] for c in sentence if c in self.CHAR_TO_IDX
            ]
            self._pos_in_sentence = 0
        pos = self._pos_in_sentence
        result = self._indices_to_sample(self._sentence_indices, pos, self.context_window)
        self._pos_in_sentence += 1
        self.total_generated += 1
        return result


class FileTextCorpus(_EmbeddingMixin):
    """从文本文件流式读取的 Cloze 语料——每行一个句子，单遍读取

    支持 TB 级别语料：不预加载全文件，逐行流式读取。
    """

    def __init__(self, filepath: str, embedding_dim: int,
                 context_window: int):
        self.filepath = filepath
        self.context_window = context_window
        self._init_embeddings(embedding_dim)

        self._file = open(filepath, 'r', encoding='utf-8')
        self._sentence_indices: list = []
        self._pos_in_sentence: int = 0
        self.total_generated = 0
        self.lines_read = 0

        # 预读文件大小
        import os
        self.file_size = os.path.getsize(filepath)
        print(f"  [FileTextCorpus] 打开文件: {filepath} ({self.file_size/1024/1024:.1f} MB)")

    def _read_next_line(self) -> str:
        """读取下一行（到末尾后重新打开循环读取）"""
        line = self._file.readline()
        if not line:  # EOF
            self._file.seek(0)
            line = self._file.readline()
            if not line:  # 空文件
                return "the cat sat on the mat."
        self.lines_read += 1
        return line.strip().lower()

    def get_next_sample(self):
        while self._pos_in_sentence + self.context_window >= len(self._sentence_indices):
            text = self._read_next_line()
            self._sentence_indices = [
                self.CHAR_TO_IDX[c] for c in text if c in self.CHAR_TO_IDX
            ]
            self._pos_in_sentence = 0
        pos = self._pos_in_sentence
        result = self._indices_to_sample(self._sentence_indices, pos, self.context_window)
        self._pos_in_sentence += 1
        self.total_generated += 1
        return result

    def __del__(self):
        if hasattr(self, '_file') and self._file:
            self._file.close()


# ══════════════════════════════════════════════════
#  流式实验主循环
# ══════════════════════════════════════════════════

def run_streaming(total_samples: int, seed: int, device: str,
                  use_sparse: bool = True,
                  corpus_path: str = None) -> list:
    """流式单遍 Cloze 实验

    Args:
        total_samples: 总样本数
        seed: 随机种子
        device: 计算设备
        use_sparse: 是否使用稀疏 brain
        corpus_path: 真实语料文件路径（None 则使用 Markov 生成）

    Returns:
        metrics: 每 EVAL_INTERVAL 个样本的评估记录
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # 创建语料（真实文件 or Markov 生成）
    if corpus_path:
        corpus = FileTextCorpus(
            corpus_path, config.NUM_OUTPUT_NEURONS, CLOZE_CONTEXT_WINDOW,
        )
        print(f"  语料模式: 真实文件 ({corpus_path})")
    else:
        corpus = StreamingClozeCorpus(
            config.NUM_OUTPUT_NEURONS, CLOZE_CONTEXT_WINDOW, seed=seed
        )
        print(f"  语料模式: Markov 生成")

    # 创建 brain
    if use_sparse:
        import brain_sparse as bm
        importlib.reload(bm)
        brain = bm.SNNBrainSparse(device=device)
        brain_label = "sparse"
    else:
        import brain as bm
        importlib.reload(bm)
        brain = bm.SNNBrain(device=device)
        brain_label = "dense"

    # 滑动窗口统计
    WINDOW_SIZE = 100
    EVAL_INTERVAL = 50  # 每 50 样本报告一次
    window_correct = deque(maxlen=WINDOW_SIZE)
    window_top5 = deque(maxlen=WINDOW_SIZE)
    window_sim = deque(maxlen=WINDOW_SIZE)

    metrics = []
    t0 = time.perf_counter()

    print(f"\n  [{brain_label}] 流式实验开始: {total_samples} 样本, seed={seed}")

    for sample_i in range(total_samples):
        # 获取新样本
        context_emb, target_emb, target_idx = corpus.get_next_sample()

        # 重置累积输出
        accumulated_snn = torch.zeros(config.NUM_OUTPUT_NEURONS, device=device)
        accumulated_mem = torch.zeros(config.NUM_OUTPUT_NEURONS, device=device)

        # SNN 处理：8 步累积
        for step_j in range(CLOZE_STEPS_PER_SAMPLE):
            action, stats = brain.step(context_emb)
            # v28: 用连续膜电位代替二值 spike
            # spike_output 是 0/1 量化值，丢失了 embedding 空间的方向信息
            # v_output 是连续值，保留了"每个输出维度该多强"的梯度信息
            accumulated_snn += brain.v_output.detach()
            # Phase 3: Memory-Direct 预测
            if hasattr(brain, 'memory_prediction'):
                accumulated_mem += brain.memory_prediction

        # v28: 自适应 α-融合——Memory 的权重由其实际表现决定
        # v27 的固定时间表在 400 样本后让 Memory 占 85%，但此时 Memory 没学到有效模式
        # → 85% 预测来源是垃圾 → 学习信号全乱 → 崩溃
        # 新策略：Memory 只有展示出实际能力（高 sim）时才增加权重
        mem_quality = sum(window_sim) / max(1, len(window_sim)) if len(window_sim) > 0 else 0.0
        alpha = max(0.3, 1.0 - 0.7 * max(0.0, mem_quality))
        if accumulated_mem.abs().sum() > 0:
            final_pred = alpha * accumulated_snn + (1 - alpha) * accumulated_mem
        else:
            final_pred = accumulated_snn

        # 评估
        nearest_idx, sim = corpus.decode_nearest(final_pred)
        is_correct = (nearest_idx == target_idx)

        # top-5
        pred_norm = final_pred / (final_pred.norm() + 1e-8)
        all_sims = torch.mv(corpus._emb_normed, pred_norm)
        _, top5_indices = all_sims.topk(5)
        is_top5 = target_idx in top5_indices.tolist()

        # v27 混合架构：delta rule 管输出层，e-prop 管隐藏层
        # 现在 SCALE=3.0 输出层能放电了，delta rule 有真实梯度信号
        if use_sparse and hasattr(brain, 'apply_output_delta'):
            brain.apply_output_delta(target_emb)

        # v29: 联想记忆——让 Memory 记住 context→target 映射
        # "用记忆换智商"核心：Memory 不再只学好/坏，而是学"答案是什么"
        if use_sparse and hasattr(brain, 'learn_memory_target'):
            brain.learn_memory_target(target_emb)

        # e-prop reward（隐藏层 W_ih/W_hh 学习）
        if is_correct:
            reward = 1.0
        elif is_top5:
            # v27: top-5 部分正奖励，让网络知道“方向对了但还不够准”
            reward = 0.3 + 0.4 * max(0, sim)
        elif sim > 0:
            # 正 similarity 但没进 top-5：微弱正奖励
            reward = 0.1 * sim
        else:
            reward = -0.1

        brain.apply_reward(reward)

        # 滑动窗口
        window_correct.append(1 if is_correct else 0)
        window_top5.append(1 if is_top5 else 0)
        window_sim.append(sim)

        # 定期报告
        if (sample_i + 1) % EVAL_INTERVAL == 0:
            win_top1 = sum(window_correct) / len(window_correct)
            win_top5 = sum(window_top5) / len(window_top5)
            win_sim = sum(window_sim) / len(window_sim)
            elapsed = time.perf_counter() - t0
            rate = (sample_i + 1) / elapsed

            n_active = stats.get("n_active_neurons", 0)
            nnz = stats.get("synapse_nnz", 0)

            record = {
                "sample": sample_i + 1,
                "window_top1": win_top1,
                "window_top5": win_top5,
                "window_sim": win_sim,
                "n_active": n_active,
                "synapse_nnz": nnz,
                "elapsed": elapsed,
            }
            metrics.append(record)

            print(f"  [{brain_label}] #{sample_i+1:5d}/{total_samples} | "
                  f"top1={win_top1:.3f} top5={win_top5:.3f} sim={win_sim:.3f} | "
                  f"n={n_active} nnz={nnz} | {rate:.1f} samp/s")

            # v26: 展示实际补全示例（每 200 样本）
            if (sample_i + 1) % 200 == 0:
                ctx_chars = ''.join([
                    corpus.VOCAB[corpus._sentence_indices[max(0, corpus._pos_in_sentence - CLOZE_CONTEXT_WINDOW + j)]]
                    for j in range(CLOZE_CONTEXT_WINDOW)
                    if (corpus._pos_in_sentence - CLOZE_CONTEXT_WINDOW + j) >= 0
                      and (corpus._pos_in_sentence - CLOZE_CONTEXT_WINDOW + j) < len(corpus._sentence_indices)
                ])
                target_char = corpus.VOCAB[target_idx]
                pred_char = corpus.VOCAB[nearest_idx]
                print(f"    📝 补全示例: [{ctx_chars}] → "
                      f"目标='{target_char}' 预测='{pred_char}' "
                      f"{'\u2705' if is_correct else '\u274c'} sim={sim:.3f}")

        # 神经发生/修剪检查（每 200 样本）
        if use_sparse and (sample_i + 1) % 200 == 0:
            if brain.should_grow():
                grown = brain.grow_neurons()
                if grown > 0:
                    print(f"    🌱 神经发生: +{grown} 神经元 → n={brain.n_active}")
            if brain.should_prune():
                pruned = brain.prune_neurons()
                if pruned > 0:
                    print(f"    ✂️ 修剪: -{pruned} 弱神经元")
            # homeostasis
            brain.apply_homeostasis()

    total_time = time.perf_counter() - t0
    print(f"\n  [{brain_label}] 完成! {total_samples} 样本, {total_time:.1f}s, "
          f"{total_samples/total_time:.1f} samp/s")

    return metrics


# v30: 自回归文本生成
def run_generate(brain, corpus, seed_text, gen_length, temperature=1.0):
    """v30: 自回归生成——预测字符→反馈为输入→重复"""
    context_window = CLOZE_CONTEXT_WINDOW
    vocab = corpus.VOCAB
    char_to_idx = corpus.CHAR_TO_IDX

    filtered_seed = [c for c in seed_text.lower() if c in char_to_idx]
    while len(filtered_seed) < context_window:
        filtered_seed.insert(0, ' ')

    generated = list(filtered_seed)
    generated_chars = []

    print(f"\n  v30 自回归生成 (seed='{seed_text}', length={gen_length})")
    print(f"  {'=' * 50}")

    for step in range(gen_length):
        context_chars = generated[-context_window:]
        context_indices = [char_to_idx[c] for c in context_chars]

        context_t = torch.tensor(context_indices, dtype=torch.long, device=config.DEVICE)
        context_embs = corpus.embeddings[context_t]
        context_flat = context_embs.reshape(-1)

        # v30: 每个生成步之前重置 SNN 隐藏态
        # 不重置会导致膜电位和 trace 饱和 -> 输出固定 -> mode collapse
        # 只清隐藏态，不清权重和 Memory（保留学习成果）
        brain.v_hidden.zero_()
        brain.v_output.zero_()
        brain.trace_hidden.zero_()
        if hasattr(brain, '_modulated_accum'):
            brain._modulated_accum.zero_()
        if hasattr(brain, '_memory_output_accum'):
            brain._memory_output_accum.zero_()

        accumulated_snn = torch.zeros(config.NUM_OUTPUT_NEURONS, device=config.DEVICE)
        accumulated_mem = torch.zeros(config.NUM_OUTPUT_NEURONS, device=config.DEVICE)

        for step_j in range(CLOZE_STEPS_PER_SAMPLE):
            action, stats = brain.step(context_flat)
            accumulated_snn += brain.v_output.detach()
            if hasattr(brain, 'memory_prediction'):
                accumulated_mem += brain.memory_prediction

        # alpha 融合
        if accumulated_mem.abs().sum() > 0:
            alpha = 0.5
            final_pred = alpha * accumulated_snn + (1 - alpha) * accumulated_mem
        else:
            final_pred = accumulated_snn

        pred_norm = final_pred / (final_pred.norm() + 1e-8)
        all_sims = torch.mv(corpus._emb_normed, pred_norm)

        # v30: top-k 采样（避免 greedy 的 mode collapse）
        # temperature=1.0 → softmax 后按概率采样（保留多样性）
        # temperature<1.0 → 更确定性，temperature>1.0 → 更随机
        k = min(5, len(vocab))
        top_k_vals, top_k_idx = all_sims.topk(k)
        probs = torch.softmax(top_k_vals / max(temperature, 0.1), dim=0)
        chosen = torch.multinomial(probs, 1).item()
        predicted_idx = top_k_idx[chosen].item()

        predicted_char = vocab[predicted_idx]
        generated.append(predicted_char)
        generated_chars.append(predicted_char)

    result = ''.join(generated)
    gen_part = ''.join(generated_chars)

    print(f"  seed:      '{seed_text}'")
    print(f"  generated: '{gen_part}'")
    print(f"  full text: '{result}'")
    print(f"  {'=' * 50}")

    # 分析生成质量
    from collections import Counter
    char_freq = Counter(generated_chars)
    print(f"\n  生成分析:")
    print(f"    字符分布 (top 5):")
    for ch, cnt in char_freq.most_common(5):
        pct = cnt / gen_length * 100
        bar = '#' * int(pct / 2)
        print(f"      '{ch}': {cnt:3d} ({pct:5.1f}%) {bar}")

    # 检查英文 bigram
    common_bigrams = ['th', 'he', 'in', 'er', 'an', 'on', 'at', 'en', 'to', 'it',
                      'is', 'or', 'es', 'te', 'of', 'ed', 'ha', 'nd', 're', 'st']
    found = []
    for i in range(len(gen_part) - 1):
        bg = gen_part[i:i+2]
        if bg in common_bigrams:
            found.append(bg)
    unique_bg = list(set(found))
    print(f"    英文 bigram 命中: {len(found)}/{max(1, gen_length-1)}")
    if unique_bg:
        print(f"    发现: {', '.join(unique_bg[:10])}")

    # 重复 trigram（Memory 确定性回忆）
    trigrams = [gen_part[i:i+3] for i in range(len(gen_part)-2)]
    trigram_freq = Counter(trigrams)
    repeated = {k: v for k, v in trigram_freq.items() if v > 1}
    if repeated:
        print(f"    重复 trigram: {dict(list(repeated.items())[:5])}")

    return result


def run_streaming_then_generate(total_samples, seed, device,
                                use_sparse=True, corpus_path=None,
                                seed_text="the ", gen_length=50,
                                temperature=1.0):
    """v30: 训练后生成——复用 brain 和 corpus 对象"""
    torch.manual_seed(seed)
    np.random.seed(seed)

    if corpus_path:
        corpus = FileTextCorpus(
            corpus_path, config.NUM_OUTPUT_NEURONS, CLOZE_CONTEXT_WINDOW,
        )
    else:
        corpus = StreamingClozeCorpus(
            config.NUM_OUTPUT_NEURONS, CLOZE_CONTEXT_WINDOW, seed=seed,
        )

    if use_sparse:
        import brain_sparse as bm
        importlib.reload(bm)
        brain = bm.SNNBrainSparse(device=config.DEVICE)
    else:
        import brain as bm_dense
        importlib.reload(bm_dense)
        brain = bm_dense.SNNBrain(device=config.DEVICE)

    print(f"\n  Phase 1: 训练 {total_samples} 样本...")

    window_sim = deque(maxlen=100)
    for sample_i in range(total_samples):
        context_emb, target_emb, target_idx = corpus.get_next_sample()

        accumulated_snn = torch.zeros(config.NUM_OUTPUT_NEURONS, device=config.DEVICE)
        accumulated_mem = torch.zeros(config.NUM_OUTPUT_NEURONS, device=config.DEVICE)

        for step_j in range(CLOZE_STEPS_PER_SAMPLE):
            action, stats = brain.step(context_emb)
            accumulated_snn += brain.v_output.detach()
            if hasattr(brain, 'memory_prediction'):
                accumulated_mem += brain.memory_prediction

        mem_quality = sum(window_sim) / max(1, len(window_sim)) if len(window_sim) > 0 else 0.0
        alpha = max(0.3, 1.0 - 0.7 * max(0.0, mem_quality))
        if accumulated_mem.abs().sum() > 0:
            final_pred = alpha * accumulated_snn + (1 - alpha) * accumulated_mem
        else:
            final_pred = accumulated_snn

        nearest_idx, sim = corpus.decode_nearest(final_pred)
        is_correct = (nearest_idx == target_idx)
        pred_norm = final_pred / (final_pred.norm() + 1e-8)
        all_sims = torch.mv(corpus._emb_normed, pred_norm)
        _, top5_indices = all_sims.topk(5)
        is_top5 = target_idx in top5_indices.tolist()

        if use_sparse and hasattr(brain, 'apply_output_delta'):
            brain.apply_output_delta(target_emb)
        if use_sparse and hasattr(brain, 'learn_memory_target'):
            brain.learn_memory_target(target_emb)

        if is_correct:
            reward = 1.0
        elif is_top5:
            reward = 0.3 + 0.4 * max(0, sim)
        elif sim > 0:
            reward = 0.1 * sim
        else:
            reward = -0.1
        brain.apply_reward(reward)

        window_sim.append(sim)

        if (sample_i + 1) % 500 == 0:
            avg_sim = sum(window_sim) / len(window_sim)
            n_active = stats.get('n_active_neurons', 0)
            print(f"    #{sample_i+1}/{total_samples} | sim={avg_sim:.3f} | n={n_active}")

        if use_sparse and (sample_i + 1) % 200 == 0:
            if brain.should_grow():
                grown = brain.grow_neurons()
                if grown > 0:
                    print(f"    neurogenesis: +{grown}")

    avg_sim = sum(window_sim) / len(window_sim)
    print(f"  Phase 1 完成! 最终 sim={avg_sim:.3f}")

    print(f"\n  Phase 2: 自回归生成...")
    result = run_generate(brain, corpus, seed_text, gen_length, temperature)
    return result


def main():
    parser = argparse.ArgumentParser(description="流式 Cloze 实验 + 自回归生成 (v30)")
    parser.add_argument("--samples", type=int, default=2000, help="训练样本数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dense", action="store_true", help="使用稠密 brain")
    parser.add_argument("--corpus", type=str, default=None, help="语料文件路径")
    parser.add_argument("--lang", type=str, default="en", choices=["en", "zh"])
    parser.add_argument("--dim", type=int, default=32, help="Embedding 维度")
    parser.add_argument("--context-window", type=int, default=5, help="Context 窗口大小")
    # v30: 生成参数
    parser.add_argument("--generate", action="store_true", help="训练后自回归生成")
    parser.add_argument("--seed-text", type=str, default="the ", help="生成种子文本")
    parser.add_argument("--gen-length", type=int, default=50, help="生成字符数")
    parser.add_argument("--temperature", type=float, default=1.0, help="生成温度")
    args = parser.parse_args()

    _EmbeddingMixin.set_lang(args.lang)
    embedding_dim = args.dim
    # v30: 动态设置 context window
    global CLOZE_CONTEXT_WINDOW
    CLOZE_CONTEXT_WINDOW = args.context_window
    _setup_config(embedding_dim)

    device = config.DEVICE
    print("=" * 60)
    if args.generate:
        print("  v30 流式 Cloze + 自回归生成")
    else:
        print("  流式单遍 Cloze 实验 (v26 Delta Rule)")
    print("=" * 60)
    print(f"  样本数: {args.samples}")
    print(f"  模式: {'稠密' if args.dense else '稀疏 (v24)'}")
    print(f"  语言: {'中文' if args.lang == 'zh' else '英文'} ({_EmbeddingMixin.VOCAB_SIZE} 字符)")
    print(f"  Embedding 维度: {embedding_dim}")
    print(f"  Delta Rule LR={config.DELTA_LEARNING_RATE}")
    if args.generate:
        print(f"  生成: seed='{args.seed_text}' length={args.gen_length} temp={args.temperature}")
    print(f"  设备: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name()}")
    print("=" * 60)

    if args.generate:
        # 训练+生成 一体化
        run_streaming_then_generate(
            args.samples, args.seed, device,
            use_sparse=not args.dense,
            corpus_path=args.corpus,
            seed_text=args.seed_text,
            gen_length=args.gen_length,
            temperature=args.temperature,
        )
    else:
        # 纯训练模式
        metrics = run_streaming(
            args.samples, args.seed, device,
            use_sparse=not args.dense,
            corpus_path=args.corpus,
        )
        os.makedirs("/app/output", exist_ok=True)
        mode = "dense" if args.dense else "sparse"
        lang = args.lang
        out_path = f"/app/output/streaming_{mode}_{lang}_metrics.json"
        with open(out_path, "w") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"\n  结果保存: {out_path}")

        if len(metrics) >= 2:
            first, last = metrics[0], metrics[-1]
            print(f"\n  学习曲线:")
            t1, t1e = first['window_top1'], last['window_top1']
            t5, t5e = first['window_top5'], last['window_top5']
            a1 = '+' if t1e > t1 else ('-' if t1e < t1 else '=')
            a5 = '+' if t5e > t5 else ('-' if t5e < t5 else '=')
            print(f"    top-1: {t1:.3f} -> {t1e:.3f} ({a1})")
            print(f"    top-5: {t5:.3f} -> {t5e:.3f} ({a5})")
            print(f"    随机基线: {1.0/_EmbeddingMixin.VOCAB_SIZE:.3f}")


if __name__ == "__main__":
    main()
