import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

try:
    from ortools.sat.python import cp_model
    ORTOOLS_AVAILABLE = True
except ImportError:
    ORTOOLS_AVAILABLE = False
    print("[Warning] Google OR-Tools chưa được cài đặt. "
          "Chạy: pip install ortools")


def solve_coloring_ortools(G, max_colors=None, time_limit=300, verbose=True):
    """
    Giải bài toán tô màu đồ thị bằng CP-SAT solver.
    
    Tìm chromatic number chính xác (hoặc gần đúng với time_limit).
    
    Args:
        G: nx.Graph
        max_colors: int - upper bound (mặc định: số đỉnh)
        time_limit: float - giới hạn thời gian (giây)
        verbose: bool
        
    Returns:
        dict: {
            'coloring': dict{node: color},
            'num_colors': int,
            'time': float,
            'optimal': bool,
            'status': str
        }
    """
    if not ORTOOLS_AVAILABLE:
        raise ImportError("Google OR-Tools chưa được cài đặt.")
    
    start_time = time.time()
    n = G.number_of_nodes()
    nodes = list(G.nodes())
    
    if max_colors is None:
        max_colors = n
    
    if verbose:
        print(f"[OR-Tools] Bắt đầu tô màu: {n} đỉnh, {G.number_of_edges()} cạnh")
        print(f"[OR-Tools] Max colors: {max_colors}, Time limit: {time_limit}s")
    
    model = cp_model.CpModel()
    
    # Biến: color[v] ∈ {0, 1, ..., max_colors - 1}
    color_vars = {}
    for v in nodes:
        color_vars[v] = model.NewIntVar(0, max_colors - 1, f'color_{v}')
    
    # Ràng buộc: đỉnh kề khác màu
    for u, v in G.edges():
        model.Add(color_vars[u] != color_vars[v])
    
    # Biến mục tiêu: tổng số màu sử dụng
    num_colors_var = model.NewIntVar(1, max_colors, 'num_colors')
    for v in nodes:
        model.Add(color_vars[v] < num_colors_var)
    
    # Tối thiểu số màu
    model.Minimize(num_colors_var)
    
    # Giải
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    
    status = solver.Solve(model)
    
    elapsed = time.time() - start_time
    
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        coloring = {v: solver.Value(color_vars[v]) + 1 for v in nodes}  # 1-indexed
        num_colors = solver.Value(num_colors_var)
        is_optimal = (status == cp_model.OPTIMAL)
        status_str = "OPTIMAL" if is_optimal else "FEASIBLE"
        
        if verbose:
            print(f"[OR-Tools] Kết quả: {num_colors} màu ({status_str})")
            print(f"[OR-Tools] Thời gian: {elapsed:.2f}s")
        
        return {
            'coloring': coloring,
            'num_colors': num_colors,
            'time': elapsed,
            'optimal': is_optimal,
            'status': status_str
        }
    else:
        if verbose:
            print(f"[OR-Tools] Không tìm được lời giải (timeout hoặc infeasible)")
        
        return {
            'coloring': {},
            'num_colors': -1,
            'time': elapsed,
            'optimal': False,
            'status': 'INFEASIBLE/TIMEOUT'
        }


def solve_scheduling_ortools(G, conflict_matrix, exam_list, total_students,
                              num_timeslots=None, time_limit=300, verbose=True):
    """
    Giải bài toán lập lịch thi bằng CP-SAT solver.
    
    Tối thiểu proximity cost với ràng buộc không xung đột.
    
    Args:
        G: nx.Graph
        conflict_matrix: np.ndarray
        exam_list: list
        total_students: int
        num_timeslots: int (mặc định: kết quả tô màu OR-Tools)
        time_limit: float
        verbose: bool
        
    Returns:
        dict tương tự solve_coloring_ortools + proximity_cost
    """
    if not ORTOOLS_AVAILABLE:
        raise ImportError("Google OR-Tools chưa được cài đặt.")
    
    start_time = time.time()
    n = G.number_of_nodes()
    nodes = list(G.nodes())
    
    # Xác định số timeslots
    if num_timeslots is None:
        coloring_result = solve_coloring_ortools(G, time_limit=time_limit // 2, verbose=False)
        num_timeslots = coloring_result['num_colors']
    
    if verbose:
        print(f"[OR-Tools Scheduling] {n} môn thi, {num_timeslots} slots")
    
    model = cp_model.CpModel()
    
    # Biến: slot[v] ∈ {1, 2, ..., num_timeslots}
    slot_vars = {}
    for v in nodes:
        slot_vars[v] = model.NewIntVar(1, num_timeslots, f'slot_{v}')
    
    # Ràng buộc cứng: đỉnh kề khác slot
    for u, v in G.edges():
        model.Add(slot_vars[u] != slot_vars[v])
    
    # Mục tiêu: tối thiểu proximity cost
    # Dùng biến phụ cho |s_i - s_j|
    penalty_terms = []
    
    for i in range(n):
        for j in range(i + 1, n):
            if conflict_matrix[i][j] > 0:
                cij = int(conflict_matrix[i][j])
                
                # |s_i - s_j|
                diff = model.NewIntVar(0, num_timeslots, f'diff_{i}_{j}')
                abs_diff = model.NewIntVar(0, num_timeslots, f'abs_diff_{i}_{j}')
                
                model.Add(diff == slot_vars[i] - slot_vars[j])
                model.AddAbsEquality(abs_diff, diff)
                
                # Penalty cho gap 1..5
                for gap in range(1, 6):
                    weight = cij * (2 ** (5 - gap))
                    is_gap = model.NewBoolVar(f'gap_{i}_{j}_{gap}')
                    model.Add(abs_diff == gap).OnlyEnforceIf(is_gap)
                    model.Add(abs_diff != gap).OnlyEnforceIf(is_gap.Not())
                    
                    penalty_terms.append((weight, is_gap))
    
    # Tối thiểu tổng penalty
    if penalty_terms:
        total_penalty = model.NewIntVar(0, sum(w for w, _ in penalty_terms), 'total_penalty')
        model.Add(total_penalty == sum(w * b for w, b in penalty_terms))
        model.Minimize(total_penalty)
    
    # Giải
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    
    status = solver.Solve(model)
    
    elapsed = time.time() - start_time
    
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        schedule = {v: solver.Value(slot_vars[v]) for v in nodes}
        is_optimal = (status == cp_model.OPTIMAL)
        
        # Tính proximity cost
        from .evaluation import compute_proximity_cost
        cost = compute_proximity_cost(schedule, conflict_matrix, exam_list, total_students)
        
        if verbose:
            status_str = "OPTIMAL" if is_optimal else "FEASIBLE"
            print(f"[OR-Tools Scheduling] Proximity cost: {cost:.4f} ({status_str})")
            print(f"[OR-Tools Scheduling] Thời gian: {elapsed:.2f}s")
        
        return {
            'schedule': schedule,
            'num_timeslots': num_timeslots,
            'proximity_cost': cost,
            'time': elapsed,
            'optimal': is_optimal,
            'status': status_str
        }
    else:
        if verbose:
            print("[OR-Tools Scheduling] Không tìm được lời giải")
        return {
            'schedule': {},
            'num_timeslots': num_timeslots,
            'proximity_cost': float('inf'),
            'time': elapsed,
            'optimal': False,
            'status': 'INFEASIBLE/TIMEOUT'
        }


def compare_with_custom(ortools_result, custom_results, metric='num_colors'):
    """
    So sánh kết quả OR-Tools với các thuật toán tự cài đặt.
    
    Args:
        ortools_result: dict - kết quả OR-Tools
        custom_results: dict{name: result} - kết quả thuật toán tự cài
        metric: str - metric để so sánh
        
    Returns:
        pd.DataFrame
    """
    import pandas as pd
    
    rows = []
    ortools_val = ortools_result.get(metric, 0)
    rows.append({
        'Thuật toán': 'OR-Tools (CP-SAT)',
        metric: ortools_val,
        'Thời gian (s)': f"{ortools_result.get('time', 0):.4f}",
        'Gap vs OR-Tools (%)': '0.00 (baseline)'
    })
    
    for name, result in custom_results.items():
        val = result.get(metric, 0)
        if ortools_val > 0:
            gap = ((val - ortools_val) / ortools_val) * 100
        else:
            gap = 0
        rows.append({
            'Thuật toán': name,
            metric: val,
            'Thời gian (s)': f"{result.get('time', 0):.4f}",
            'Gap vs OR-Tools (%)': f"{gap:.2f}"
        })
    
    return pd.DataFrame(rows)


def visualize_ortools_solution(schedule, exam_list, courses, num_timeslots,
                                title="OR-Tools: Lịch thi"):
    """
    Trực quan hóa lời giải OR-Tools.
    
    Tạo biểu đồ Gantt-style cho lịch thi.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 1. Biểu đồ phân bố môn thi theo slot
    slot_exams = {}
    for node, slot in schedule.items():
        if slot not in slot_exams:
            slot_exams[slot] = []
        slot_exams[slot].append(node)
    
    slots = sorted(slot_exams.keys())
    counts = [len(slot_exams[s]) for s in slots]
    
    axes[0].barh([f"Slot {s}" for s in slots], counts, color='#2196F3', edgecolor='white')
    axes[0].set_xlabel("Số môn thi")
    axes[0].set_title("Phân bố môn thi theo Timeslot", fontsize=12, fontweight='bold')
    
    # 2. Biểu đồ phân bố SV theo slot
    slot_students = np.zeros(num_timeslots)
    for node, slot in schedule.items():
        if node < len(exam_list):
            exam_id = exam_list[node]
            slot_students[slot - 1] += courses.get(exam_id, 0)
    
    axes[1].bar([f"Slot {i+1}" for i in range(num_timeslots)], 
                slot_students, color='#4CAF50', edgecolor='white')
    axes[1].set_xlabel("Timeslot")
    axes[1].set_ylabel("Tổng sinh viên")
    axes[1].set_title("Phân bố sinh viên theo Timeslot", fontsize=12, fontweight='bold')
    axes[1].axhline(y=np.mean(slot_students), color='red', linestyle='--',
                    alpha=0.7, label=f'TB: {np.mean(slot_students):.0f}')
    axes[1].legend()
    
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig
