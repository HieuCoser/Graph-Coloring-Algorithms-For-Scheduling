import time
import random
import numpy as np
from ..graph_coloring.dsatur import dsatur_coloring
from .branch_and_bound import compute_proximity_cost


def tabu_search_scheduling(G, conflict_matrix, exam_list, total_students,
                            num_timeslots=None, max_iter=5000, tabu_tenure=None,
                            patience=300, seed=None, verbose=True,
                            time_limit=None):
    """
    Lập lịch thi bằng Tabu Search, tối thiểu proximity cost.
    
    Bước 1: Khởi tạo lịch khả thi bằng DSATUR
    Bước 2: Tabu Search cải thiện proximity cost
    
    Args:
        G: nx.Graph
        conflict_matrix: np.ndarray
        exam_list: list
        total_students: int
        num_timeslots: int - số slot (mặc định: dùng kết quả DSATUR)
        max_iter: int
        tabu_tenure: int
        seed: int
        verbose: bool
        time_limit: float - giới hạn thời gian chạy (giây), None = không giới hạn
        
    Returns:
        dict: {
            'schedule': dict{node: timeslot},
            'num_timeslots': int,
            'proximity_cost': float,
            'time': float,
            'history': list - proximity cost theo iteration,
            'initial_cost': float
        }
    """
    if seed is not None:
        random.seed(seed)
    
    start_time = time.time()
    n = G.number_of_nodes()
    nodes = list(G.nodes())
    
    if verbose:
        print("=" * 50)
        print("TABU SEARCH - LẬP LỊCH THI")
        print("=" * 50)
        
    # === Ánh xạ node labels → indices liên tục 0..n-1 ===
    # Sử dụng kỹ thuật mảng O(1) từ bài toán graph_coloring
    node_to_idx = {v: i for i, v in enumerate(nodes)}
    idx_to_node = nodes
    
    adj_idx = [[] for _ in range(n)]
    conflict_weights = [[] for _ in range(n)]
    
    for u, v in G.edges():
        ui, vi = node_to_idx[u], node_to_idx[v]
        adj_idx[ui].append(vi)
        adj_idx[vi].append(ui)
        
        if u < len(conflict_matrix) and v < len(conflict_matrix):
            cij = conflict_matrix[u][v]
        else:
            cij = 0
            
        conflict_weights[ui].append(cij)
        conflict_weights[vi].append(cij)
    
    # Bước 1: Khởi tạo lịch khả thi bằng DSATUR
    dsatur_result = dsatur_coloring(G, verbose=False)
    schedule_dict = dsatur_result['coloring']
    
    if num_timeslots is None:
        num_timeslots = dsatur_result['num_colors']
    
    if verbose:
        print(f"[Tabu Scheduling] Khởi tạo DSATUR: {num_timeslots} slots")
    
    # Chuyển đổi schedule sang mảng 0..n-1 
    schedule_arr = [0] * n
    for node, slot in schedule_dict.items():
        schedule_arr[node_to_idx[node]] = slot
        
    # Tính proximity cost ban đầu (dùng schedule dạng dict gốc)
    current_cost = compute_proximity_cost(
        schedule_dict, conflict_matrix, exam_list, total_students
    )
    best_cost = current_cost
    best_schedule_arr = schedule_arr[:]
    initial_cost = current_cost
    
    if verbose:
        print(f"[Tabu Scheduling] Proximity cost ban đầu: {current_cost:.4f}")
    
    # Tabu matrix: tabu_matrix[v_idx][slot] = vòng lặp hết hạn
    tabu_matrix = [[0] * (num_timeslots + 1) for _ in range(n)]
    history = [current_cost]
    no_improve = 0
    nodes_idx = list(range(n))
    
    # Bước 2: Tabu Search
    for iteration in range(max_iter):
        # Kiểm tra giới hạn thời gian
        if time_limit is not None:
            elapsed_so_far = time.time() - start_time
            if elapsed_so_far >= time_limit:
                if verbose:
                    print(f"  [Time limit] Dừng tại iter {iteration} do hết thời gian ({elapsed_so_far:.2f}s >= {time_limit:.2f}s)")
                break
        
        best_move = None
        best_delta = float('inf')
        
        # Shuffle các đỉnh (chỉ sử dụng mảng chỉ số)
        random.shuffle(nodes_idx)
        
        # Duyệt các đỉnh, thử đổi timeslot
        for v_idx in nodes_idx:
            current_slot = schedule_arr[v_idx]
            
            for new_slot in range(1, num_timeslots + 1):
                if new_slot == current_slot:
                    continue
                
                # Kiểm tra ràng buộc cứng: không xung đột (sử dụng list hàng xóm đã map)
                conflict_found = False
                for u_idx in adj_idx[v_idx]:
                    if schedule_arr[u_idx] == new_slot:
                        conflict_found = True
                        break
                
                if conflict_found:
                    continue
                
                # Tính delta proximity cost
                delta = _compute_delta_proximity(
                    v_idx, current_slot, new_slot, schedule_arr, 
                    adj_idx, conflict_weights, total_students
                )
                
                # Kiểm tra tabu O(1)
                is_tabu = tabu_matrix[v_idx][new_slot] > iteration
                
                # Aspiration: phá tabu nếu tốt hơn best
                aspiration = (current_cost + delta) < best_cost
                
                if (not is_tabu) or aspiration:
                    if delta < best_delta:
                        best_delta = delta
                        best_move = (v_idx, current_slot, new_slot)
        
        if best_move is None:
            if verbose and iteration % 500 == 0:
                print(f"  [iter {iteration}] Không tìm được move khả thi")
            break
        
        # Apply move
        v_idx, old_slot, new_slot = best_move
        schedule_arr[v_idx] = new_slot
        current_cost += best_delta
        
        # Cập nhật tabu matrix (Dynamic Tabu Tenure)
        if tabu_tenure is None:
            current_tenure = random.randint(10, max(20, int(0.1 * n)))
        else:
            current_tenure = tabu_tenure
        tabu_matrix[v_idx][old_slot] = iteration + current_tenure
        
        # Cập nhật best
        if current_cost < best_cost - 1e-6:  # Sai số tính toán dấu phẩy động
            best_cost = current_cost
            best_schedule_arr = schedule_arr[:]
            no_improve = 0
        else:
            no_improve += 1
        
        history.append(current_cost)
        
        if verbose and (iteration + 1) % 500 == 0:
            print(f"  [iter {iteration + 1}] Cost: {current_cost:.4f} "
                  f"(best: {best_cost:.4f})")
                  
        if no_improve >= patience:
            if verbose:
                print(f"  [Early stopping] Dừng sớm tại iter {iteration + 1} do không cải thiện sau {patience} vòng.")
            break
    
    elapsed = time.time() - start_time
    
    if verbose:
        improvement = ((initial_cost - best_cost) / initial_cost * 100) if initial_cost > 0 else 0
        print(f"\n[Tabu Scheduling] Kết quả cuối:")
        print(f"  Số timeslots: {num_timeslots}")
        print(f"  Proximity cost: {best_cost:.4f}")
        print(f"  Cải thiện: {improvement:.2f}% so với DSATUR")
        print(f"  Thời gian: {elapsed:.2f}s")
    
    # Phục hồi schedule dạng dict bằng danh sách nodes ban đầu
    best_schedule = {idx_to_node[i]: best_schedule_arr[i] for i in range(n)}
    
    return {
        'schedule': best_schedule,
        'num_timeslots': num_timeslots,
        'proximity_cost': best_cost,
        'time': elapsed,
        'history': history,
        'initial_cost': initial_cost
    }


def _compute_delta_proximity(v_idx, old_slot, new_slot, schedule_arr, 
                              adj_idx, conflict_weights, total_students):
    """
    Tính sự thay đổi proximity cost tiếp cận mảng hóa trong O(1).
    Chỉ duyệt qua các láng giềng kề cạnh thông qua list map và trọng số xung đột.
    """
    delta = 0.0
    
    # Bỏ qua enumerate, chạy i từ 0..len để lấy láng giềng và trọng số
    for i in range(len(adj_idx[v_idx])):
        u_idx = adj_idx[v_idx][i]
        cij = conflict_weights[v_idx][i]
        if cij == 0:
            continue
        
        su = schedule_arr[u_idx]
        
        # Xóa penalty cũ (v ở old_slot)
        old_gap = abs(old_slot - su)
        if old_gap <= 5: # Chỉ <= 5 và >= 1. Chắc chắn old_gap >= 1
            delta -= cij * (1 << (5 - old_gap)) # Shift bit tương đương 2 ** (5 - gap)
        
        # Thêm penalty mới (v ở new_slot)
        new_gap = abs(new_slot - su)
        if new_gap <= 5:
            delta += cij * (1 << (5 - new_gap))
    
    if total_students > 0:
        delta /= total_students
    
    return delta
