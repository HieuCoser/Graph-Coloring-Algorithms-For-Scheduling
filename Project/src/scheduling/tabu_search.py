import time
import random
import numpy as np
from ..graph_coloring.dsatur import dsatur_coloring
from .branch_and_bound import compute_proximity_cost


def tabu_search_scheduling(G, conflict_matrix, exam_list, total_students,
                            num_timeslots=None, max_iter=5000, tabu_tenure=None,
                            patience=300, seed=None, verbose=True):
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
    adj = {v: list(G.neighbors(v)) for v in nodes}
    
    if verbose:
        print("=" * 50)
        print("TABU SEARCH - LẬP LỊCH THI")
        print("=" * 50)
    
    # Bước 1: Khởi tạo lịch khả thi bằng DSATUR
    dsatur_result = dsatur_coloring(G, verbose=False)
    schedule = dsatur_result['coloring'].copy()
    
    if num_timeslots is None:
        num_timeslots = dsatur_result['num_colors']
    
    if verbose:
        print(f"[Tabu Scheduling] Khởi tạo DSATUR: {num_timeslots} slots")
    
    # Tính proximity cost ban đầu
    current_cost = compute_proximity_cost(
        schedule, conflict_matrix, exam_list, total_students
    )
    best_cost = current_cost
    best_schedule = schedule.copy()
    initial_cost = current_cost
    
    if verbose:
        print(f"[Tabu Scheduling] Proximity cost ban đầu: {current_cost:.4f}")
    
    # Tabu list: {(exam, old_slot): expiration_iter}
    tabu_list = {}
    history = [current_cost]
    no_improve = 0
    
    # Bước 2: Tabu Search
    for iteration in range(max_iter):
        best_move = None
        best_delta = float('inf')
        
        # Shuffle các đỉnh để tránh kẹt ở local optima do thứ tự duyệt cố định
        shuffled_nodes = list(nodes)
        random.shuffle(shuffled_nodes)
        
        # Duyệt các đỉnh, thử đổi timeslot
        for v in shuffled_nodes:
            current_slot = schedule[v]
            
            for new_slot in range(1, num_timeslots + 1):
                if new_slot == current_slot:
                    continue
                
                # Kiểm tra ràng buộc cứng: không xung đột
                conflict_found = False
                for u in adj[v]:
                    if schedule[u] == new_slot:
                        conflict_found = True
                        break
                
                if conflict_found:
                    continue
                
                # Tính delta proximity cost
                delta = _compute_delta_proximity(
                    v, current_slot, new_slot, schedule, 
                    conflict_matrix, adj, total_students
                )
                
                # Kiểm tra tabu
                is_tabu = ((v, new_slot) in tabu_list and 
                          tabu_list[(v, new_slot)] > iteration)
                
                # Aspiration: phá tabu nếu tốt hơn best
                aspiration = (current_cost + delta) < best_cost
                
                if (not is_tabu) or aspiration:
                    if delta < best_delta:
                        best_delta = delta
                        best_move = (v, current_slot, new_slot)
        
        if best_move is None:
            if verbose and iteration % 500 == 0:
                print(f"  [iter {iteration}] Không tìm được move khả thi")
            break
        
        # Apply move
        v, old_slot, new_slot = best_move
        schedule[v] = new_slot
        current_cost += best_delta
        
        # Cập nhật tabu list (Dynamic Tabu Tenure)
        if tabu_tenure is None:
            current_tenure = random.randint(10, max(20, int(0.1 * n)))
        else:
            current_tenure = tabu_tenure
        tabu_list[(v, old_slot)] = iteration + current_tenure
        
        # Cập nhật best
        if current_cost < best_cost - 1e-6:  # Sai số tính toán dấu phẩy động
            best_cost = current_cost
            best_schedule = schedule.copy()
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
    
    return {
        'schedule': best_schedule,
        'num_timeslots': num_timeslots,
        'proximity_cost': best_cost,
        'time': elapsed,
        'history': history,
        'initial_cost': initial_cost
    }


def _compute_delta_proximity(v, old_slot, new_slot, schedule, 
                              conflict_matrix, adj, total_students):
    """
    Tính sự thay đổi proximity cost khi đổi đỉnh v từ old_slot → new_slot.
    
    Chỉ cần xét các hàng xóm có xung đột với v.
    """
    delta = 0.0
    
    for u in adj[v]:
        cij = conflict_matrix[v][u] if v < len(conflict_matrix) and u < len(conflict_matrix) else 0
        if cij == 0:
            continue
        
        su = schedule[u]
        
        # Xóa penalty cũ (v ở old_slot)
        old_gap = abs(old_slot - su)
        if 1 <= old_gap <= 5:
            delta -= cij * (2 ** (5 - old_gap))
        
        # Thêm penalty mới (v ở new_slot)
        new_gap = abs(new_slot - su)
        if 1 <= new_gap <= 5:
            delta += cij * (2 ** (5 - new_gap))
    
    if total_students > 0:
        delta /= total_students
    
    return delta
