import time
import networkx as nx


def branch_and_bound_coloring(G, time_limit=300, verbose=True):
    """
    Giải bài toán tô màu đồ thị bằng thuật toán Nhánh Cận.
    
    Tìm chromatic number chính xác (hoặc xấp xỉ tốt nhất trong time_limit).
    
    Args:
        G: nx.Graph - đồ thị xung đột
        time_limit: float - giới hạn thời gian (giây), mặc định 300s
        verbose: bool - in thông tin tiến trình
        
    Returns:
        dict: {
            'coloring': dict{node: color},
            'num_colors': int,
            'time': float,
            'optimal': bool (True nếu tìm được lời giải tối ưu),
            'nodes_explored': int
        }
    """
    n = G.number_of_nodes()
    nodes = list(G.nodes())
    
    if n == 0:
        return {
            'coloring': {},
            'num_colors': 0,
            'time': 0.0,
            'optimal': True,
            'nodes_explored': 0
        }
    
    # Sắp xếp đỉnh theo bậc giảm dần để cắt nhánh hiệu quả hơn
    nodes_sorted = sorted(nodes, key=lambda v: G.degree(v), reverse=True)
    node_to_order = {node: idx for idx, node in enumerate(nodes_sorted)}
    
    # Xây adjacency list theo thứ tự mới
    adj = {}
    for idx, node in enumerate(nodes_sorted):
        adj[idx] = []
        for neighbor in G.neighbors(node):
            neighbor_idx = node_to_order[neighbor]
            adj[idx].append(neighbor_idx)
    
    # Biến trạng thái (dùng list để có thể thay đổi trong nested function)
    best_colors = [n + 1]  # Số màu tốt nhất (tối đa là n màu)
    best_coloring = [None]
    current_coloring = [0] * n  # Mảng lưu màu của các đỉnh (0 = chưa tô)
    nodes_explored = [0]
    timed_out = [False]
    
    start_time = time.time()
    
    def is_safe(v, color):
        """Kiểm tra đỉnh kề có cùng màu không."""
        for neighbor in adj[v]:
            if current_coloring[neighbor] == color:
                return False
        return True
    
    def branch_and_bound(v, num_colors_used):
        """
        Đệ quy Nhánh Cận.
        
        Args:
            v: chỉ số đỉnh hiện tại (0..n-1)
            num_colors_used: số màu đã sử dụng đến thời điểm hiện tại
        """
        nodes_explored[0] += 1
        
        # Kiểm tra timeout
        if time.time() - start_time > time_limit:
            timed_out[0] = True
            return
        
        # 1. Điều kiện dừng: Đã tô màu hết các đỉnh
        if v >= n:
            if num_colors_used < best_colors[0]:
                best_colors[0] = num_colors_used
                best_coloring[0] = dict(zip(nodes_sorted, current_coloring[:]))
                if verbose:
                    elapsed = time.time() - start_time
                    print(f"  [B&B] Tìm thấy lời giải {num_colors_used} màu "
                          f"(t={elapsed:.2f}s, nodes={nodes_explored[0]})")
            return
        
        # 2. Nhánh cận (Bound): Nếu số màu hiện tại >= tốt nhất, bỏ qua
        if num_colors_used >= best_colors[0]:
            return
        
        # 3. Nhánh (Branch): Thử các màu khả dụng cho đỉnh v
        # Thử màu từ 1 đến min(num_colors_used + 1, best_colors - 1)
        max_color_to_try = min(num_colors_used + 1, best_colors[0] - 1)
        
        for color in range(1, max_color_to_try + 1):
            if timed_out[0]:
                return
                
            if is_safe(v, color):
                current_coloring[v] = color
                
                new_colors_used = max(num_colors_used, color)
                branch_and_bound(v + 1, new_colors_used)
                
                # Quay lui (Backtrack)
                current_coloring[v] = 0
    
    if verbose:
        print(f"[B&B] Bắt đầu Nhánh Cận trên đồ thị {n} đỉnh, {G.number_of_edges()} cạnh")
        print(f"[B&B] Giới hạn thời gian: {time_limit}s")
    
    # Chạy thuật toán
    branch_and_bound(0, 0)
    
    elapsed = time.time() - start_time
    
    # Nếu không tìm được lời giải (timeout ngay từ đầu), dùng greedy
    if best_coloring[0] is None:
        coloring = nx.coloring.greedy_color(G, strategy='largest_first')
        # Chuyển sang 1-indexed
        coloring = {node: color + 1 for node, color in coloring.items()}
        num_colors = max(coloring.values()) if coloring else 0
        best_coloring[0] = coloring
        best_colors[0] = num_colors
    
    if verbose:
        status = "TỐI ƯU" if not timed_out[0] else "TIMEOUT"
        print(f"[B&B] Kết thúc: {best_colors[0]} màu ({status})")
        print(f"[B&B] Thời gian: {elapsed:.2f}s, Nodes explored: {nodes_explored[0]}")
    
    return {
        'coloring': best_coloring[0],
        'num_colors': best_colors[0],
        'time': elapsed,
        'optimal': not timed_out[0],
        'nodes_explored': nodes_explored[0]
    }


def branch_and_bound_coloring_subgraph(G, max_nodes=40, time_limit=300, verbose=True):
    """
    Chạy B&B trên đồ thị con (cho đồ thị lớn).
    
    Chọn max_nodes đỉnh có bậc cao nhất để tạo đồ thị con,
    sau đó chạy B&B trên đồ thị con đó.
    
    Args:
        G: nx.Graph
        max_nodes: int - số đỉnh tối đa cho đồ thị con
        time_limit: float - giới hạn thời gian
        verbose: bool
        
    Returns:
        dict: kết quả tương tự branch_and_bound_coloring, thêm 'is_subgraph'
    """
    n = G.number_of_nodes()
    
    if n <= max_nodes:
        result = branch_and_bound_coloring(G, time_limit=time_limit, verbose=verbose)
        result['is_subgraph'] = False
        result['subgraph_nodes'] = n
        return result
    
    if verbose:
        print(f"[B&B] Đồ thị quá lớn ({n} đỉnh), chọn {max_nodes} đỉnh có bậc cao nhất")
    
    # Chọn đỉnh có bậc cao nhất
    nodes_by_degree = sorted(G.nodes(), key=lambda v: G.degree(v), reverse=True)
    selected_nodes = nodes_by_degree[:max_nodes]
    
    subgraph = G.subgraph(selected_nodes).copy()
    
    result = branch_and_bound_coloring(subgraph, time_limit=time_limit, verbose=verbose)
    result['is_subgraph'] = True
    result['subgraph_nodes'] = max_nodes
    
    return result
