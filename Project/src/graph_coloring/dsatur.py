import time


def dsatur_coloring(G, verbose=True):
    """
    Giải bài toán tô màu đồ thị bằng thuật toán DSATUR.
    
    DSATUR (Degree of SATURation) là thuật toán heuristic greedy:
    ưu tiên tô đỉnh có mức bão hòa cao nhất trước.
    
    Args:
        G: nx.Graph - đồ thị xung đột
        verbose: bool - in thông tin tiến trình
        
    Returns:
        dict: {
            'coloring': dict{node: color},
            'num_colors': int,
            'time': float
        }
    """
    start_time = time.time()
    
    n = G.number_of_nodes()
    nodes = list(G.nodes())
    
    if n == 0:
        return {
            'coloring': {},
            'num_colors': 0,
            'time': 0.0
        }
    
    # --- Bước 1: Khởi tạo ---
    coloring = {}                         # {node: color}
    dsat = {v: 0 for v in nodes}          # Mức bão hòa (số màu khác nhau ở hàng xóm)
    degree = {v: G.degree(v) for v in nodes}  # Bậc gốc
    uncolored = set(nodes)                # Tập đỉnh chưa tô
    neighbor_colors = {v: set() for v in nodes}  # Tập màu hàng xóm đã dùng
    
    if verbose:
        print(f"[DSATUR] Bắt đầu trên đồ thị {n} đỉnh, {G.number_of_edges()} cạnh")
    
    # --- Bước 2-6: Lặp ---
    while uncolored:
        # Bước 3: Chọn đỉnh v chưa tô có DSat cao nhất
        # Nếu bằng nhau, chọn đỉnh có Degree cao nhất
        v = max(uncolored, key=lambda u: (dsat[u], degree[u]))
        
        # Bước 4: Tô màu nhỏ nhất chưa dùng bởi hàng xóm
        color = 1
        while color in neighbor_colors[v]:
            color += 1
        
        coloring[v] = color
        uncolored.remove(v)
        
        # Bước 5: Cập nhật DSat cho các đỉnh kề chưa tô
        for neighbor in G.neighbors(v):
            if neighbor in uncolored:
                if color not in neighbor_colors[neighbor]:
                    neighbor_colors[neighbor].add(color)
                    dsat[neighbor] = len(neighbor_colors[neighbor])
    
    num_colors = max(coloring.values()) if coloring else 0
    elapsed = time.time() - start_time
    
    if verbose:
        print(f"[DSATUR] Kết thúc: {num_colors} màu")
        print(f"[DSATUR] Thời gian: {elapsed:.4f}s")
    
    return {
        'coloring': coloring,
        'num_colors': num_colors,
        'time': elapsed
    }
