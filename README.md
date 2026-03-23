# 🧠 Silicon Worm — A Personal SNN Experiment

> *English below / 中文在上方*

---

## 中文

这是我的个人研究项目，探索**脉冲神经网络（SNN）能否通过生物启发的学习规则自主涌现行为和记忆能力**。

不是要做 LLM，不是要做世界模型，就是纯粹的好奇心驱动——让几百个 LIF 神经元在 2D 世界里自己学会觅食，然后看它们能不能再学点语言。

### 核心思路

- **用结构换算力**：稀疏连接 O(n×k) + 脑区模块化，不堆参数
- **用记忆换智商**：Titans Memory 做情景记忆，让 SNN "记住"而不是"学会"
- 神经元不够用了就自动长（神经发生），不手调大小

### 目前验证了什么

| 实验 | 结论 |
|------|------|
| 2D 觅食 (RL) | 4/5 seeds p<0.001，统计显著好于随机 |
| 自适应神经发生 | 128 → 264 神经元自然生长，基于表征饱和度触发 |
| Titans Memory 接通 | Memory 信号通路建立后 sim 从 0 跳到 0.93 |
| 稀疏架构 | 95%+ 显存节省，理论可扩展到百万级 |
| 字符级 cloze 任务 | sim=0.48，比随机基线高，但准确率还很低 |
| 自回归文本生成 | 能输出字符序列，有 Memory 驱动的重复模式 |

### 诚实说

字符级语言任务的结果很弱——一个简单 LSTM 在这个任务上秒杀它。SNN 在这里没有竞争力，这个项目的价值在于在线学习机制和神经发生的工程实现，不在于语言任务本身。

---

## English

A personal side project exploring **whether a spiking neural network (SNN) can develop behavior and memory through biologically-inspired learning — without being told what to do**.

Not trying to compete with LLMs. Not claiming to build AGI. Just curious whether a few hundred LIF neurons can learn to forage in a 2D grid, and maybe pick up some character-level patterns along the way.

### Core Ideas

- **Structure over parameters**: Sparse O(n×k) connectivity + modular brain regions instead of scaling compute
- **Memory over intelligence**: Titans-style associative memory for episodic recall — the network *remembers* rather than *learns everything from scratch*
- **Adaptive neurogenesis**: New neurons grow automatically when existing ones saturate — network size is not a hyperparameter

### What Actually Works

| Experiment | Result |
|------------|--------|
| 2D foraging (RL) | 4/5 seeds p<0.001 vs random, statistically significant |
| Adaptive neurogenesis | 128 → 264 neurons, triggered by representation saturation |
| Titans Memory integration | sim jumps from 0 → 0.93 when memory pathway establishes |
| Sparse architecture | 95%+ VRAM savings vs dense, O(n×k) connections |
| Character-level cloze | sim=0.48, above random baseline, but top-1 accuracy is low |
| Autoregressive generation | Generates character sequences with Memory-driven repetition patterns |

### Honest Assessment

The language results are weak — a small LSTM would destroy this on cloze tasks. SNN doesn't have a competitive advantage here. The interesting parts are the online learning mechanism, associative memory integration, and neurogenesis — not the language performance itself.

---

## Architecture

```
Input (context embedding)
       │
  ┌────▼────┐
  │Thalamus │  ← receives raw input
  └────┬────┘
       │ sparse connections (25% density)
  ┌────▼──────────────────────┐
  │  Brain Regions (modular)  │
  │  sensory / association /  │
  │  motor                    │
  └────┬──────────────────────┘
       │          ▲
  ┌────▼────┐     │ reward
  │ Output  │  ←──┘  (e-prop + delta rule)
  └─────────┘
       │
  ┌────▼──────────┐
  │ Titans Memory │  ← key→value associative recall
  └───────────────┘
```

**Learning rules**: LIF neurons + e-prop (hidden layers) + delta rule (output) + distributional RPE

---

## Quick Start

### Requirements

- Docker + NVIDIA GPU (CUDA)
- Or: Python 3.10+, PyTorch 2.x, see `requirements.txt`

### Run in Docker (recommended)

```bash
docker-compose up -d
# Foraging experiment
docker exec qasr-shell python3 main.py
# Character-level language experiment
docker exec qasr-shell python3 experiment_cloze_streaming.py --samples 2000 --lang en --dim 32
# Autoregressive text generation
docker exec qasr-shell python3 experiment_cloze_streaming.py --generate --samples 2000 --seed-text "the cat " --gen-length 100
```

### Run locally

```bash
pip install -r requirements.txt
python experiment_cloze_streaming.py --samples 2000 --lang en --dim 32
```

---

## Project Structure

```
brain_sparse.py          ← main SNN: LIF + e-prop + sparse connections + neurogenesis
brain.py                 ← dense SNN (reference implementation)
synapse_graph.py         ← sparse synapse graph O(n×k)
config.py                ← all hyperparameters
world.py                 ← 2D foraging environment
experiment_cloze_streaming.py  ← character-level language learning + text generation
main.py                  ← foraging experiment entry point
requirements.txt
Dockerfile / docker-compose.yml
```

---

## Status

🔬 **Active personal research** — updating occasionally when I have time.

Things I want to try next:
- [ ] Fix the scale-invariant collapse issue (v28 patch breaks at >500 neurons)
- [ ] Run on SHD (Spiking Heidelberg Digits) for a real benchmark comparison
- [ ] Neuromorphic chip deployment (Intel Loihi)

---

## License

MIT — do whatever you want with it.

---

*Built with PyTorch. Runs on a single laptop GPU. Probably has bugs.*
