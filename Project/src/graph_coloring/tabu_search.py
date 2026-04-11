import time
import random
import networkx as nx


def tabu_search_coloring(G, k=None, max_iter=10000, tabu_tenure=None,
                          max_k_attempts=None, seed=None, verbose=True,
                          time_limit=120):
    """
    Giải bài toán tô màu đồ thị bằng Tabu Search (phiên bản tối ưu).
    
    Sử dụng gamma matrix để đánh giá move trong O(1) thay vì O(degree).
    Dựa theo kỹ thuật của Hertz & de Werra, Galinier & Hao.
    
    Args:
        G: nx.Graph - đồ thị xung đột
        k: int - upper bound ban đầu (mặc định: dùng greedy để ước lượng)
        max_iter: int - số iteration tối đa cho mỗi giá trị k
        tabu_tenure: int - thời gian cấm trong tabu list (mặc định: tự tính)
        max_k_attempts: int - số lần giảm k tối đa (None = thử đến khi thất bại)
        seed: int - seed cho random (để tái lập kết quả)
        verbose: bool
        time_limit: float - giới hạn thời gian tổng (giây), mặc định 120s
        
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
    
    # === Ánh xạ node labels → indices liên tục 0..n-1 ===
    # Giúp dùng list thay vì dict → nhanh hơn nhiều
    node_to_idx = {v: i for i, v in enumerate(nodes)}
    idx_to_node = nodes  # nodes[i] = original node label
    
    # Xây adjacency list dùng indices
    adj = [[] for _ in range(n)]
    for u, v in G.edges():
        ui, vi = node_to_idx[u], node_to_idx[v]
        adj[ui].append(vi)
        adj[vi].append(ui)
    
    # Precompute degree
    degree = [len(adj[i]) for i in range(n)]
    
    # === Bước 1: Tính upper bound k bằng greedy (DSATUR-like) ===
    if k is None:
        greedy_coloring = nx.coloring.greedy_color(G, strategy='DSATUR')
        k = max(greedy_coloring.values()) + 1  # greedy trả về 0-indexed
    
    if verbose:
        print(f"[Tabu] Bắt đầu trên đồ thị {n} đỉnh, {G.number_of_edges()} cạnh")
        print(f"[Tabu] Upper bound k = {k}")
    
    best_overall_coloring = None
    best_overall_k = k + 1
    overall_history = []
    iterations_per_k = {}
    
    # === Vòng ngoài: giảm k dần ===
    k_attempts = 0
    while k >= 1:
        # Kiểm tra time limit tổng
        if time.time() - start_time > time_limit:
            if verbose:
                print(f"[Tabu] Hết thời gian tổng ({time_limit}s)")
            break
            
        if max_k_attempts is not None and k_attempts >= max_k_attempts:
            break
        k_attempts += 1
        
        if verbose:
            print(f"\n[Tabu] Thử k = {k}...")
        
        # Tính tabu tenure cho k hiện tại
        if tabu_tenure is None:
            # Heuristic: tenure ∝ n nhưng không quá lớn
            current_tenure = max(7, int(0.6 * n) + random.randint(0, 10))
        else:
            current_tenure = tabu_tenure
        
        # === Khởi tạo coloring ngẫu nhiên với k màu ===
        # (0-indexed colors: 0, 1, ..., k-1)
        color = [random.randint(0, k - 1) for _ in range(n)]
        
        # === Xây gamma matrix ===
        # gamma[v][c] = số láng giềng của v có màu c
        # Dùng list of lists thay vì numpy để tránh overhead chuyển đổi
        gamma = [[0] * k for _ in range(n)]
        for v in range(n):
            for u in adj[v]:
                gamma[v][color[u]] += 1
        
        # Tính số conflicts ban đầu
        # conflict tại v = gamma[v][color[v]] (số láng giềng cùng màu)
        # Tổng conflicts = sum(gamma[v][color[v]]) / 2 (mỗi cạnh đếm 2 lần)
        current_conflicts = 0
        for v in range(n):
            current_conflicts += gamma[v][color[v]]
        current_conflicts //= 2
        
        best_conflicts = current_conflicts
        best_k_color = color[:]
        
        # Tabu matrix: tabu[v][c] = iteration mà (v, c) hết bị cấm
        # Cấm đổi v về màu c cho đến iteration tabu[v][c]
        tabu = [[0] * k for _ in range(n)]
        
        history_k = []
        
        # Thời gian cho mỗi k (giới hạn phụ)
        k_time_limit = min(time_limit / 2, time_limit - (time.time() - start_time))
        k_start = time.time()
        
        # === Vòng trong: Tabu Search ===
        iteration = 0
        while current_conflicts > 0 and iteration < max_iter:
            # Kiểm tra time limit
            if iteration % 100 == 0:  # Chỉ check mỗi 100 iter để giảm overhead
                elapsed_k = time.time() - k_start
                if elapsed_k > k_time_limit:
                    if verbose:
                        print(f"  [Tabu] Hết thời gian cho k={k} ({elapsed_k:.1f}s)")
                    break
            
            best_move_v = -1
            best_move_c = -1
            best_delta = float('inf')
            
            # === Duyệt tất cả đỉnh có xung đột ===
            # Chỉ xét đỉnh v mà gamma[v][color[v]] > 0
            for v in range(n):
                v_color = color[v]
                v_conflicts = gamma[v][v_color]
                
                if v_conflicts == 0:
                    continue  # Đỉnh không có xung đột → bỏ qua
                
                # Thử tất cả màu khác
                for c in range(k):
                    if c == v_color:
                        continue
                    
                    # Delta = (conflicts mới của v) - (conflicts cũ của v)
                    # = gamma[v][c] - gamma[v][v_color]
                    # Đây là thay đổi NET trên tổng conflicts
                    # (vì mỗi cạnh xung đột được đếm 2 lần nhưng 
                    #  delta tính từ góc nhìn 1 đỉnh → chia 2 đã tính sẵn)
                    delta = gamma[v][c] - v_conflicts
                    
                    # Kiểm tra tabu
                    is_tabu = tabu[v][c] > iteration
                    
                    # Aspiration criterion: cho phép phá tabu nếu cải thiện best
                    if is_tabu and not (current_conflicts + delta < best_conflicts):
                        continue
                    
                    if delta < best_delta:
                        best_delta = delta
                        best_move_v = v
                        best_move_c = c
            
            if best_move_v == -1:
                break  # Không tìm được move nào
            
            # === Áp dụng move: đổi màu best_move_v → best_move_c ===
            v = best_move_v
            old_color = color[v]
            new_color = best_move_c
            
            # Cập nhật gamma matrix cho tất cả láng giềng của v
            for u in adj[v]:
                gamma[u][old_color] -= 1
                gamma[u][new_color] += 1
            
            # Cập nhật coloring
            color[v] = new_color
            
            # Cập nhật conflicts
            current_conflicts += best_delta
            
            # Thêm vào tabu: cấm đổi v về old_color
            tabu[v][old_color] = iteration + current_tenure
            
            # Cập nhật best
            if current_conflicts < best_conflicts:
                best_conflicts = current_conflicts
                best_k_color = color[:]
            
            history_k.append(current_conflicts)
            iteration += 1
        
        iterations_per_k[k] = iteration
        overall_history.extend(history_k)
        
        # Kiểm tra kết quả
        if best_conflicts == 0:
            if verbose:
                print(f"[Tabu] Tìm được {k}-coloring hợp lệ! "
                      f"(iter={iteration}, t={time.time()-k_start:.2f}s)")
            # Chuyển về 1-indexed và node labels gốc
            best_overall_coloring = {idx_to_node[i]: best_k_color[i] + 1 
                                      for i in range(n)}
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
