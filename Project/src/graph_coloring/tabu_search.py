import time
import random
import networkx as nx


def tabu_search_coloring(G, k=None, max_iter=10000, tabu_tenure=None,
                          max_k_attempts=None, seed=None, verbose=True):
    """
    Giải bài toán tô màu đồ thị bằng Tabu Search.
    
    Tìm k-coloring hợp lệ với k nhỏ nhất có thể.
    
    Args:
        G: nx.Graph - đồ thị xung đột
        k: int - upper bound ban đầu (mặc định: Δ(G) + 1)
        max_iter: int - số iteration tối đa cho mỗi giá trị k
        tabu_tenure: int - thời gian cấm trong tabu list (mặc định: tự tính)
        max_k_attempts: int - số lần giảm k tối đa (None = thử đến khi thất bại)
        seed: int - seed cho random (để tái lập kết quả)
        verbose: bool
        
    Returns:
        dict: {
            'coloring': dict{node: color},
            'num_colors': int,
            'time': float,
            'history': list - lịch sử f(S) theo iteration,
            'iterations_per_k': dict{k: iterations_used}
        }
    """
    if seed is not None:
        random.seed(seed)
    
    start_time = time.time()
    
    n = G.number_of_nodes()
    nodes = list(G.nodes())
    
    if n == 0:
        return {
            'coloring': {},
            'num_colors': 0,
            'time': 0.0,
            'history': [],
            'iterations_per_k': {}
        }
    
    # Xây adjacency list
    adj = {v: list(G.neighbors(v)) for v in nodes}
    
    # --- Bước 1: k ← upperBound(G) ---
    if k is None:
        # Δ(G) + 1
        k = max(dict(G.degree()).values()) + 1
    
    if verbose:
        print(f"[Tabu] Bắt đầu trên đồ thị {n} đỉnh, {G.number_of_edges()} cạnh")
        print(f"[Tabu] Upper bound k = {k}")
    
    best_overall_coloring = None
    best_overall_k = k + 1
    overall_history = []
    iterations_per_k = {}
    
    # --- Vòng ngoài: giảm k dần ---
    k_attempts = 0
    while k >= 1:
        if max_k_attempts is not None and k_attempts >= max_k_attempts:
            break
        k_attempts += 1
        
        if verbose:
            print(f"\n[Tabu] Thử k = {k}...")
        
        # Tính tabu tenure cho k hiện tại
        if tabu_tenure is None:
            # Heuristic phổ biến: tenure ≈ α * n + random
            current_tenure = max(7, int(0.6 * n) + random.randint(0, 10))
        else:
            current_tenure = tabu_tenure
        
        # --- initialColoring(G, k): Random coloring with k colors ---
        color = {v: random.randint(1, k) for v in nodes}
        
        # --- Tính f(S): số cặp đỉnh kề cùng màu (clashes) ---
        def count_conflicts(coloring):
            conflicts = 0
            for u in nodes:
                for v in adj[u]:
                    if u < v and coloring[u] == coloring[v]:
                        conflicts += 1
            return conflicts
        
        def compute_node_conflicts(v, coloring):
            """Đếm số xung đột tại đỉnh v."""
            return sum(1 for u in adj[v] if coloring[u] == coloring[v])
        
        current_conflicts = count_conflicts(color)
        best_conflicts = current_conflicts
        best_k_coloring = color.copy()
        
        # Tabu list: {(vertex, old_color): expiration_iteration}
        tabu_list = {}
        
        history_k = []
        
        # --- Vòng trong ---
        iteration = 0
        while current_conflicts > 0 and iteration < max_iter:
            best_move = None
            best_delta = float('inf')
            
            # Duyệt các đỉnh có xung đột
            conflict_vertices = [v for v in nodes if compute_node_conflicts(v, color) > 0]
            
            for v in conflict_vertices:
                current_color = color[v]
                
                # Tính số xung đột hiện tại của v
                current_v_conflicts = compute_node_conflicts(v, color)
                
                for new_color in range(1, k + 1):
                    if new_color == current_color:
                        continue
                    
                    # Tính delta penalty
                    # Số xung đột mới nếu đổi v sang new_color
                    new_v_conflicts = sum(1 for u in adj[v] if color[u] == new_color)
                    delta = new_v_conflicts - current_v_conflicts
                    
                    # Kiểm tra tabu
                    is_tabu = (v, new_color) in tabu_list and tabu_list[(v, new_color)] > iteration
                    
                    # Aspiration: cho phép phá tabu nếu tốt hơn best_known
                    aspiration_met = (current_conflicts + delta) < best_conflicts
                    
                    if (not is_tabu) or aspiration_met:
                        if delta < best_delta:
                            best_delta = delta
                            best_move = (v, current_color, new_color)
            
            if best_move is None:
                break
            
            # Apply move
            v, old_color, new_color = best_move
            color[v] = new_color
            current_conflicts += best_delta
            
            # Thêm vào tabu list: cấm đổi v về old_color
            tabu_list[(v, old_color)] = iteration + current_tenure
            
            # Cập nhật best
            if current_conflicts < best_conflicts:
                best_conflicts = current_conflicts
                best_k_coloring = color.copy()
            
            history_k.append(current_conflicts)
            iteration += 1
        
        iterations_per_k[k] = iteration
        overall_history.extend(history_k)
        
        # Kiểm tra kết quả
        if best_conflicts == 0:
            if verbose:
                print(f"[Tabu] Tìm được {k}-coloring hợp lệ! "
                      f"(iter={iteration})")
            best_overall_coloring = best_k_coloring.copy()
            best_overall_k = k
            k -= 1  # Thử giảm k
        else:
            if verbose:
                print(f"[Tabu] Không tìm được {k}-coloring "
                      f"(best_conflicts={best_conflicts}, iter={iteration})")
            break  # Không thể giảm thêm
    
    elapsed = time.time() - start_time
    
    # Nếu không tìm được lời giải nào, dùng greedy
    if best_overall_coloring is None:
        coloring_greedy = nx.coloring.greedy_color(G, strategy='largest_first')
        best_overall_coloring = {node: c + 1 for node, c in coloring_greedy.items()}
        best_overall_k = max(best_overall_coloring.values())
        if verbose:
            print(f"[Tabu] Fallback: dùng Greedy với {best_overall_k} màu")
    
    if verbose:
        print(f"\n[Tabu] Kết quả cuối: {best_overall_k} màu")
        print(f"[Tabu] Thời gian: {elapsed:.2f}s")
    
    return {
        'coloring': best_overall_coloring,
        'num_colors': best_overall_k,
        'time': elapsed,
        'history': overall_history,
        'iterations_per_k': iterations_per_k
    }
