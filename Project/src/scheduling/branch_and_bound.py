import time
import numpy as np
from ..graph_coloring.branch_and_bound import branch_and_bound_coloring, branch_and_bound_coloring_subgraph


def compute_proximity_cost(coloring, conflict_matrix, exam_list, total_students):
    """
    Tính proximity cost theo công thức Carter.
    
    cost = (1/S) * Σ c_ij * 2^(5 - |s_i - s_j|) 
           cho các cặp (i,j) có |s_i - s_j| <= 5
    
    Args:
        coloring: dict{node_idx: timeslot}
        conflict_matrix: np.ndarray
        exam_list: list
        total_students: int
        
    Returns:
        float: proximity cost
    """
    n = len(exam_list)
    cost = 0.0
    
    for i in range(n):
        for j in range(i + 1, n):
            if conflict_matrix[i][j] > 0:
                si = coloring.get(i, 0)
                sj = coloring.get(j, 0)
                gap = abs(si - sj)
                if 1 <= gap <= 5:
                    cost += conflict_matrix[i][j] * (2 ** (5 - gap))
    
    if total_students > 0:
        cost /= total_students
    
    return cost


def branch_and_bound_scheduling(G, conflict_matrix, exam_list, total_students,
                                 max_nodes=40, time_limit=300, verbose=True):
    """
    Lập lịch thi bằng Nhánh Cận.
    
    Bước 1: Dùng B&B tô màu → gán timeslot = color
    Bước 2: Tính proximity cost
    
    Args:
        G: nx.Graph
        conflict_matrix: np.ndarray
        exam_list: list
        total_students: int
        max_nodes: int - số đỉnh tối đa cho B&B
        time_limit: float
        verbose: bool
        
    Returns:
        dict: {
            'schedule': dict{node: timeslot},
            'num_timeslots': int,
            'proximity_cost': float,
            'time': float,
            'optimal': bool,
            'is_subgraph': bool
        }
    """
    start_time = time.time()
    
    if verbose:
        print("=" * 50)
        print("NHÁNH CẬN - LẬP LỊCH THI")
        print("=" * 50)
    
    # Bước 1: Tô màu bằng B&B
    if G.number_of_nodes() > max_nodes:
        result = branch_and_bound_coloring_subgraph(
            G, max_nodes=max_nodes, time_limit=time_limit, verbose=verbose
        )
    else:
        result = branch_and_bound_coloring(G, time_limit=time_limit, verbose=verbose)
        result['is_subgraph'] = False
    
    schedule = result['coloring']  # color = timeslot
    num_timeslots = result['num_colors']
    
    # Bước 2: Tính proximity cost
    cost = compute_proximity_cost(schedule, conflict_matrix, exam_list, total_students)
    
    elapsed = time.time() - start_time
    
    if verbose:
        print(f"\n[Scheduling B&B] Số timeslots: {num_timeslots}")
        print(f"[Scheduling B&B] Proximity cost: {cost:.4f}")
        print(f"[Scheduling B&B] Thời gian: {elapsed:.2f}s")
    
    return {
        'schedule': schedule,
        'num_timeslots': num_timeslots,
        'proximity_cost': cost,
        'time': elapsed,
        'optimal': result.get('optimal', False),
        'is_subgraph': result.get('is_subgraph', False),
        'nodes_explored': result.get('nodes_explored', 0)
    }
