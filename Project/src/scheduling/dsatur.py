import time
import numpy as np
from ..graph_coloring.dsatur import dsatur_coloring
from .branch_and_bound import compute_proximity_cost


def dsatur_scheduling(G, conflict_matrix, exam_list, total_students, verbose=True):
    """
    Lập lịch thi bằng DSATUR.
    
    Bước 1: DSATUR tô màu → mỗi color = 1 timeslot
    Bước 2: Tính proximity cost
    
    Args:
        G: nx.Graph
        conflict_matrix: np.ndarray
        exam_list: list
        total_students: int
        verbose: bool
        
    Returns:
        dict: {
            'schedule': dict{node: timeslot},
            'num_timeslots': int,
            'proximity_cost': float,
            'time': float
        }
    """
    start_time = time.time()
    
    if verbose:
        print("=" * 50)
        print("DSATUR - LẬP LỊCH THI")
        print("=" * 50)
    
    # Bước 1: Tô màu bằng DSATUR
    result = dsatur_coloring(G, verbose=verbose)
    
    schedule = result['coloring']  # color = timeslot
    num_timeslots = result['num_colors']
    
    # Bước 2: Tính proximity cost
    cost = compute_proximity_cost(schedule, conflict_matrix, exam_list, total_students)
    
    elapsed = time.time() - start_time
    
    if verbose:
        print(f"\n[Scheduling DSATUR] Số timeslots: {num_timeslots}")
        print(f"[Scheduling DSATUR] Proximity cost: {cost:.4f}")
        print(f"[Scheduling DSATUR] Thời gian: {elapsed:.4f}s")
    
    return {
        'schedule': schedule,
        'num_timeslots': num_timeslots,
        'proximity_cost': cost,
        'time': elapsed
    }
