"""
最小费用最大流（Minimum Cost Maximum Flow）求解器
严格使用邻接矩阵 + Floyd-Warshall 算法实现
基于"伴随网络"概念，物理图状态与寻路距离图严格分离
"""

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

    return total_flow, total_cost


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
    max_flow, min_cost = min_cost_max_flow(C, B, vs, vt, index_to_name)

    return max_flow, min_cost

if __name__ == "__main__":
    # 执行同级目录下的 network_model.json
    load_and_solve_from_json("network_model.json")
