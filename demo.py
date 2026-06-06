"""
最小费用最大流（Minimum Cost Maximum Flow）求解器
严格使用邻接矩阵 + Floyd-Warshall 算法实现
基于"伴随网络"概念，物理图状态与寻路距离图严格分离
"""

import copy
from collections import deque

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# === matplotlib 中文与负号显示配置 ===
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

INF = float('inf')


def min_cost_max_flow(C, B, vs, vt, node_labels):
    """
    Successive Shortest Path 算法求解最小费用最大流。

    参数:
        C: 容量矩阵 (N×N)，无边处为 0
        B: 初始单位费用矩阵 (N×N)，无边处为 INF
        vs: 源点索引
        vt: 汇点索引

    返回:
        (max_flow, min_cost): 最大流和最小总费用
    """
    N = len(C)

    # === 三个独立的物理矩阵（绝对物理流量视角） ===
    # C: Capacity  — 容量矩阵（输入，只读）
    # B: Base Cost — 初始单位费用矩阵（输入，只读）
    # F: Flow      — 物理流量矩阵，所有元素永远 >= 0，不需要反对称性
    F = [[0] * N for _ in range(N)]

    total_flow = 0      # 累计总流量
    total_cost = 0      # 累计总费用
    iteration = 0
    history = []        # 每次迭代的快照，用于绘图回放

    print("=" * 70)
    print("  最小费用最大流 (Minimum Cost Maximum Flow)")
    print("  算法: Successive Shortest Path + Floyd-Warshall")
    print("=" * 70)
    print(f"\n  节点数: {N},  源点 vs={vs},  汇点 vt={vt}\n")

    while True:
        iteration += 1

        # ============================================================
        # 步骤 1: 动态构造临时费用矩阵 W (寻路距离图)
        # W 纯粹用于本次寻路，不包含流量信息，仅包含费用信息
        # ============================================================
        W = [[INF] * N for _ in range(N)]
        for i in range(N):
            W[i][i] = 0

        for u in range(N):
            for v in range(N):
                if C[u][v] > 0:                     # 原图中存在物理边
                    if F[u][v] < C[u][v]:           # 正向边：尚未满载，可继续增流
                        W[u][v] = B[u][v]
                    if F[u][v] > 0:                 # 反向边：已有流量，可退流（反悔）
                        W[v][u] = -B[u][v]

        # ============================================================
        # 步骤 2: Floyd-Warshall 算法 + 路径重构矩阵 Next
        # ============================================================
        dist = [row[:] for row in W]                # 最短距离矩阵
        Next = [[-1] * N for _ in range(N)]          # 路径重构矩阵

        for i in range(N):
            for j in range(N):
                if dist[i][j] < INF and i != j:
                    Next[i][j] = j

        for k in range(N):
            for i in range(N):
                if dist[i][k] == INF:
                    continue
                for j in range(N):
                    if dist[k][j] == INF:
                        continue
                    if dist[i][k] + dist[k][j] < dist[i][j]:
                        dist[i][j] = dist[i][k] + dist[k][j]
                        Next[i][j] = Next[i][k]

        # ============================================================
        # 步骤 3: 结束条件判断
        # ============================================================
        if dist[vs][vt] == INF:
            print("-" * 70)
            print(f"  无法再找到从 vs 到 vt 的增广路，算法结束。\n")
            break

        # 利用 Next 矩阵还原完整路径
        path = []
        curr = vs
        while curr != vt:
            path.append(curr)
            curr = Next[curr][vt]
            if curr == -1:                          # 安全保护
                break
        path.append(vt)

        # ============================================================
        # 步骤 4: 计算瓶颈流量 delta_f
        # 在物理矩阵 C 和 F 上寻找本次增广的瓶颈
        # ============================================================
        delta_f = INF
        for i in range(len(path) - 1):
            x, y = path[i], path[i + 1]
            if C[x][y] > 0:
                # 原图正向边：剩余容量 = C[x][y] - F[x][y]
                remaining = C[x][y] - F[x][y]
                delta_f = min(delta_f, remaining)
            elif C[y][x] > 0:
                # 原图反向边：可退流容量 = F[y][x]
                available = F[y][x]
                delta_f = min(delta_f, available)

        if delta_f == INF or delta_f <= 0:
            print("  瓶颈流量为 0，算法结束。\n")
            break

        # ============================================================
        # ★ 快照记录：在更新 F 之前保存当前状态用于可视化
        # ============================================================
        snapshot = {
            'F_before': copy.deepcopy(F),
            'W':         copy.deepcopy(W),
            'path':      list(path),
            'delta_f':   delta_f,
            'unit_cost': dist[vs][vt],
            'iteration': iteration,
        }
        history.append(snapshot)

        # ============================================================
        # 步骤 5: 更新物理流量矩阵 F
        # ============================================================
        for i in range(len(path) - 1):
            x, y = path[i], path[i + 1]
            if C[x][y] > 0:
                # 正向边：顺水推舟
                F[x][y] += delta_f
                total_cost += delta_f * B[x][y]
            elif C[y][x] > 0:
                # 反向边：发生退流
                F[y][x] -= delta_f
                total_cost -= delta_f * B[y][x]

        total_flow += delta_f

        # ============================================================
        # 步骤 6: 迭代日志打印
        # ============================================================
        path_str = " -> ".join([node_labels.get(node, f"v{node}") for node in path])

        print(f"  --- 迭代 {iteration} ---")
        print(f"  最短增广链:       {path_str}")
        print(f"  单位运输费用:     {dist[vs][vt]}")
        print(f"  瓶颈流量 delta:   {delta_f}")
        print(f"  累计总流量:       {total_flow}")
        print(f"  累计总费用:       {total_cost}")
        print()

    print("=" * 70)
    print(f"  最终结果:  最大流 = {total_flow},  最小费用 = {total_cost}")
    print("=" * 70)

    return total_flow, total_cost, history


# ═══════════════════════════════════════════════════════════════════════
#  全景可视化绘图函数
# ═══════════════════════════════════════════════════════════════════════

def _arc_label_pos(pos, u, v, rad):
    """
    计算弧形边 (u→v) 在弧线中段上方的标签放置坐标。

    参数:
        pos: 节点坐标字典 {node: (x, y)}
        u, v: 边的起止节点
        rad: arc3 的弧度半径参数

    返回:
        (x, y): 弧形中段偏离弦的近似坐标
    """
    x1, y1 = pos[u]
    x2, y2 = pos[v]
    # 弦中点
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    # 弦向量 → 左法向量（顺时针旋转 90°）
    dx, dy = x2 - x1, y2 - y1
    length = np.hypot(dx, dy)
    if length < 1e-6:
        return mx, my
    perp_x, perp_y = -dy / length, dx / length
    # arc3 的弧顶偏离约为 0.5 * rad * chord_length
    offset = 0.5 * rad * length
    return mx + offset * perp_x, my + offset * perp_y


def plot_full_history(C, B, history, vs, vt, node_labels):
    """
    绘制每次迭代的全景连环画长图：左列为物理图状态，右列为费用网络W图。

    参数:
        C:           容量矩阵 (N×N)
        B:           初始单位费用矩阵 (N×N)
        history:     每次迭代的快照列表，每个快照包含:
                     F_before, W, path, delta_f, unit_cost, iteration
        vs, vt:      源点 & 汇点索引
        node_labels: idx -> name 映射
    """
    N = len(C)
    num_iter = len(history)

    # ── 1. 创建画布 ──
    fig, axes = plt.subplots(num_iter, 2, figsize=(14, 5.5 * num_iter))
    # 兼容只有1次迭代时 axes 是1-D的情况
    if num_iter == 1:
        axes = axes.reshape(1, 2)

    fig.suptitle('最小费用最大流 — 迭代全景图', fontsize=18, fontweight='bold', y=0.98)

    # ── 2. 全局坐标 pos：基于原图 BFS 分层，强制 vt 层级最大 ──
    layer = {}          # node -> layer 编号
    visited = set()

    # 从 vs 做 BFS
    q = deque()
    q.append(vs)
    visited.add(vs)
    layer[vs] = 0

    while q:
        u = q.popleft()
        for v in range(N):
            if C[u][v] > 0 and v not in visited:
                visited.add(v)
                layer[v] = layer[u] + 1
                q.append(v)

    # 确保所有节点都有层级，且 vt 层级最大
    max_layer = max(layer.values()) if layer else 0
    for v in range(N):
        if v not in layer:
            max_layer += 1
            layer[v] = max_layer
    # 强制 vt 在最右层
    layer[vt] = max(layer.values()) + 1

    # 手动计算分层坐标（左到右排布，source 在左，sink 在右）
    pos = {}
    # 按 layer 分组
    layers = {}
    for node, lvl in layer.items():
        layers.setdefault(lvl, []).append(node)
    sorted_layers = sorted(layers.keys())
    for lvl in sorted_layers:
        nodes_in_layer = layers[lvl]
        n_nodes = len(nodes_in_layer)
        for idx, node in enumerate(nodes_in_layer):
            # x: 层号越大越靠右
            x = lvl * 2.5
            # y: 垂直居中分布
            y = (idx - (n_nodes - 1) / 2) * 1.8
            pos[node] = (x, y)

    # ── 3. 逐行绘制 ──
    for row_idx, snap in enumerate(history):
        F_before = snap['F_before']
        W        = snap['W']
        path     = snap['path']
        delta_f  = snap['delta_f']
        unit_cost = snap['unit_cost']
        it       = snap['iteration']

        ax_left  = axes[row_idx][0]
        ax_right = axes[row_idx][1]

        # ----- 左图：物理图状态 -----
        G_left = nx.DiGraph()
        for u in range(N):
            for v in range(N):
                if C[u][v] > 0:
                    G_left.add_edge(u, v)

        # 根据 F_before 区分粗细与颜色
        edge_colors_left = []
        edge_widths_left  = []
        for u, v in G_left.edges():
            if F_before[u][v] > 0:
                edge_colors_left.append('#d62728')   # 深红粗线：有流量
                edge_widths_left.append(2.5)
            else:
                edge_colors_left.append('#aaaaaa')   # 浅灰细线：空边
                edge_widths_left.append(1.2) #调整粗细

        nx.draw_networkx_nodes(
            G_left, pos, ax=ax_left,
            node_size=700, node_color='#5dade2',
            edgecolors='#2c3e50', linewidths=1.5
        )
        nx.draw_networkx_edges(
            G_left, pos, ax=ax_left,
            width=edge_widths_left, edge_color=edge_colors_left,
            arrows=True, arrowsize=18, arrowstyle='->',
            connectionstyle='arc3,rad=0.08'
        )

        # 左图边标签：(容量, 费用, 当前流量) — 带白色底色防遮挡
        edge_labels_left = {}
        for u, v in G_left.edges():
            cap_str = '∞' if C[u][v] >= 99999 else str(C[u][v])
            edge_labels_left[(u, v)] = f'({cap_str}, {B[u][v]}, {F_before[u][v]})'
        nx.draw_networkx_edge_labels(
            G_left, pos, ax=ax_left,
            edge_labels=edge_labels_left,
            font_size=7, font_color='#2c3e50',
            label_pos=0.5,
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                      edgecolor='#cccccc', alpha=0.85)
        )

        # 节点标签
        nx.draw_networkx_labels(
            G_left, pos, ax=ax_left,
            labels={i: node_labels.get(i, f'v{i}') for i in range(N)},
            font_size=9, font_weight='bold'
        )

        ax_left.set_title(
            f'迭代 {it} — 物理图状态（更新前）',
            fontsize=12, fontweight='bold'
        )
        ax_left.axis('off')

        # ----- 右图：费用网络图 W -----
        G_right = nx.DiGraph()
        for u in range(N):
            for v in range(N):
                if W[u][v] != INF and u != v:
                    G_right.add_edge(u, v)

        # 默认边：弧线 + 箭头，防遮挡
        nx.draw_networkx_nodes(
            G_right, pos, ax=ax_right,
            node_size=700, node_color='#f9e79f',
            edgecolors='#2c3e50', linewidths=1.5
        )
        if G_right.number_of_edges() > 0:
            nx.draw_networkx_edges(
                G_right, pos, ax=ax_right,
                width=1.2, edge_color='#7f8c8d',
                arrows=True, arrowsize=18, arrowstyle='->',
                connectionstyle='arc3,rad=0.15'
            )

        # 红色高亮增广链
        path_edges = [(path[i], path[i + 1]) for i in range(len(path) - 1)
                      if W[path[i]][path[i + 1]] != INF]
        if path_edges:
            nx.draw_networkx_edges(
                G_right, pos, ax=ax_right,
                edgelist=path_edges,
                width=3.0, edge_color='#e74c3c',
                arrows=True, arrowsize=22, arrowstyle='->',
                connectionstyle='arc3,rad=0.15'
            )

        # 右图边标签：手动标在弧线中段上方，加粗 + 白底防遮挡
        for u, v in G_right.edges():
            label = str(W[u][v])
            rad = 0.15
            lx, ly = _arc_label_pos(pos, u, v, rad)
            # 确定这条边是正向(u→v 且 v→u 也存在)还是单向
            is_bidir = G_right.has_edge(v, u)
            if is_bidir:
                # 双向边：将内向弧标签向外偏移更多
                offset_y = 0.25
            else:
                offset_y = 0.15
            # 在弧线偏离方向上再偏移一点
            ax_right.annotate(
                label,
                xy=(lx, ly), xytext=(lx, ly + offset_y),
                fontsize=9, fontweight='bold', color='#1a1a2e',
                ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                          edgecolor='#cccccc', alpha=0.9),
                zorder=10,
            )

        # 节点标签
        nx.draw_networkx_labels(
            G_right, pos, ax=ax_right,
            labels={i: node_labels.get(i, f'v{i}') for i in range(N)},
            font_size=9, font_weight='bold'
        )

        ax_right.set_title(
            f'迭代 {it} — 费用网络 W\n'
            f'压入流量 δ={delta_f}   单位费用={unit_cost}',
            fontsize=12, fontweight='bold'
        )
        ax_right.axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    output_path = 'iteration_history.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n迭代全景图已保存至: {output_path}")
    # 尝试展示图片窗口（交互环境下生效）
    try:
        plt.show(block=False)
        plt.pause(0.5)
    except Exception:
        pass
    plt.close(fig)


import json

def load_and_solve_from_json(json_file_path):
    """
    读取结构化 JSON 文件并自动构建矩阵进行求解
    """
    # 1. 读取 JSON 数据
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"正在加载网络模型: {data.get('graph_name', '未命名')}")

    # 2. 建立 节点名 <-> 索引 的双向映射字典
    nodes = data['nodes']
    N = len(nodes)
    name_to_index = {name: i for i, name in enumerate(nodes)}
    index_to_name = {i: name for i, name in enumerate(nodes)}  # 传给算法的 node_labels

    # 获取起点和终点的索引
    vs = name_to_index[data['start_node']]
    vt = name_to_index[data['end_node']]

    # 3. 初始化空白矩阵
    INF = float('inf')
    C = [[0] * N for _ in range(N)]
    B = [[INF] * N for _ in range(N)]

    # 4. 填充边数据
    for edge in data['edges']:
        u = name_to_index[edge['from']]
        v = name_to_index[edge['to']]
        C[u][v] = edge['capacity']
        B[u][v] = edge['cost']

    # 5. 调用算法求解
    max_flow, min_cost, history = min_cost_max_flow(C, B, vs, vt, index_to_name)

    # 6. 绘制迭代全景图
    if history:
        plot_full_history(C, B, history, vs, vt, index_to_name)

    return max_flow, min_cost

if __name__ == "__main__":
    # 执行同级目录下的 network_model.json
    load_and_solve_from_json("network_model.json")
