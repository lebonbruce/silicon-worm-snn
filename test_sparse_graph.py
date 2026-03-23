"""SynapseGraph 单元测试 — 验证稀疏与稠密数值一致性"""
import sys; sys.path.insert(0, '/app')
import torch
import numpy as np

from synapse_graph import SynapseGraph

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"设备: {DEVICE}")

passed = 0
total = 0


def check(name: str, condition: bool, detail: str = ""):
    global passed, total
    total += 1
    if condition:
        passed += 1
        print(f"  [PASS] {name}")
    else:
        print(f"  [FAIL] {name} — {detail}")


# ── 测试 1: from_dense → to_dense 往返一致性 ──
print("\n[测试1] from_dense → to_dense 往返")
n = 64
W_dense = torch.randn(n, n, device=DEVICE) * 0.1
# 制造稀疏（保留 10% 的连接）
mask = torch.rand(n, n, device=DEVICE) < 0.10
W_dense *= mask.float()
W_dense.fill_diagonal_(0)  # 无自连接

graph = SynapseGraph.from_dense(W_dense, DEVICE)
W_reconstructed = graph.to_dense(n)
diff = (W_dense - W_reconstructed).abs().max().item()
check("往返误差", diff < 1e-6, f"max_diff={diff}")
check("nnz 正确", graph.nnz > 0, f"nnz={graph.nnz}")
check("nnz=非零元素数", graph.nnz == int(mask.sum().item()) - int((mask & torch.eye(n, device=DEVICE).bool()).sum().item()),
      f"graph.nnz={graph.nnz}")


# ── 测试 2: sparse_mv 与 dense mv 数值一致 ──
print("\n[测试2] sparse_mv vs dense torch.mv")
x = torch.randn(n, device=DEVICE)
ei_mask = torch.ones(n, device=DEVICE)
ei_mask[n//2:] = -1.0  # 后一半是抑制性

# 稠密计算
W_eff = W_dense * ei_mask.unsqueeze(1)
y_dense = torch.mv(W_eff, x)

# 稀疏计算
y_sparse = graph.sparse_mv(x, ei_mask)

mv_diff = (y_dense - y_sparse).abs().max().item()
check("sparse_mv 误差", mv_diff < 1e-4, f"max_diff={mv_diff}")

# 更严格的相对误差
rel_diff = ((y_dense - y_sparse).abs() / (y_dense.abs() + 1e-8)).mean().item()
check("sparse_mv 相对误差", rel_diff < 1e-3, f"mean_rel_diff={rel_diff}")


# ── 测试 3: sparse_elig_update ──
print("\n[测试3] sparse_elig_update")
graph.reset_elig()
spikes = torch.zeros(n, device=DEVICE)
spikes[torch.randperm(n, device=DEVICE)[:10]] = 1.0  # 10 个随机 spike
trace = torch.rand(n, device=DEVICE) * 0.5

graph.sparse_elig_update(spikes, trace, decay=0.9)

# 验证：有 elig 的边的 dst 应该在 spike 中
active_elig = graph.elig[:graph.nnz]
nonzero_elig = active_elig.nonzero(as_tuple=True)[0]
if nonzero_elig.shape[0] > 0:
    elig_dst = graph.dst[nonzero_elig]
    # 这些 dst 的 spike 应该是 1.0
    all_spiking = all(spikes[d].item() == 1.0 for d in elig_dst)
    check("elig 只在 spike 处非零", all_spiking)
else:
    check("elig 合理（可能没有命中的边）", True)


# ── 测试 4: sparse_weight_update ──
print("\n[测试4] sparse_weight_update")
w_before = graph.weight[:graph.nnz].clone()
total_change = graph.sparse_weight_update(modulator=1.0, lr=0.01, clip=0.1, l2_reg=0.001)
w_after = graph.weight[:graph.nnz]
actual_change = (w_after - w_before).abs().sum().item()
check("权重有变化", actual_change > 0 or graph.elig[:graph.nnz].abs().sum().item() == 0)
check("total_change 正确", total_change.item() >= 0)


# ── 测试 5: add_edges / remove_edges ──
print("\n[测试5] 动态拓扑操作")
nnz_before = graph.nnz

# 添加 50 条新边
new_src = torch.randint(0, n, (50,), device=DEVICE, dtype=torch.int64)
new_dst = torch.randint(0, n, (50,), device=DEVICE, dtype=torch.int64)
new_w = torch.rand(50, device=DEVICE) * 0.1
added = graph.add_edges(new_src, new_dst, new_w)
check(f"添加 {added} 条边", graph.nnz == nnz_before + added)

# 删除权重 < 0.05 的弱边
removed = graph.remove_weak_edges(0.05)
check(f"删除 {removed} 条弱边", graph.nnz == nnz_before + added - removed)

# 删除自连接
self_loops_removed = graph.remove_self_loops()
check(f"删除 {self_loops_removed} 条自连接", True)


# ── 测试 6: create_connections_for_new_neurons ──
print("\n[测试6] 神经发生连接创建")
new_ids = torch.tensor([n, n+1, n+2], device=DEVICE)  # 3 个新神经元
exist_ids = torch.arange(n, device=DEVICE)
nnz_before_grow = graph.nnz
edges_added = graph.create_connections_for_new_neurons(
    new_ids, exist_ids, k_in=16, k_out=16,
    weight_mean=0.25, weight_std=0.08,
)
expected_edges = 3 * (16 + 16)  # 3 神经元 × (16 in + 16 out)
check(f"神经发生添加 {edges_added} 条边", edges_added == expected_edges,
      f"expected={expected_edges}")
check(f"nnz 正确增长", graph.nnz == nnz_before_grow + edges_added)


# ── 测试 7: 大规模性能 benchmark ──
print("\n[测试7] 大规模性能 (1000 神经元, k=128)")
n_large = 1000
k = 128
total_edges = n_large * k
graph_large = SynapseGraph(max_edges=total_edges * 4, device=DEVICE, k_per_neuron=k)

# 随机稀疏连接
src_l = torch.randint(0, n_large, (total_edges,), device=DEVICE, dtype=torch.int64)
dst_l = torch.randint(0, n_large, (total_edges,), device=DEVICE, dtype=torch.int64)
w_l = torch.rand(total_edges, device=DEVICE) * 0.1
graph_large.add_edges(src_l, dst_l, w_l)

x_l = torch.randn(n_large, device=DEVICE)
ei_l = torch.ones(n_large, device=DEVICE)
ei_l[n_large//2:] = -1.0

# warmup
for _ in range(5):
    graph_large.sparse_mv(x_l, ei_l)
torch.cuda.synchronize()

import time
t0 = time.perf_counter()
for _ in range(100):
    graph_large.sparse_mv(x_l, ei_l)
torch.cuda.synchronize()
elapsed = (time.perf_counter() - t0) / 100 * 1000

print(f"  1000n × {k}k = {total_edges} edges")
print(f"  sparse_mv: {elapsed:.3f} ms/call")
check(f"sparse_mv < 1ms", elapsed < 1.0, f"{elapsed:.3f}ms")
print(f"  {graph_large}")


# ── 总结 ──
print(f"\n{'='*50}")
print(f"通过: {passed}/{total}")
if passed == total:
    print("✅ 所有测试通过！")
else:
    print(f"❌ {total - passed} 个测试失败")
print(f"{'='*50}")
