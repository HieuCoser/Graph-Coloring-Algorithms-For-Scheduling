import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
import seaborn as sns

def count_conflicts(coloring, G):
    """Đếm số cặp đỉnh kề cùng màu (phải = 0 cho lời giải hợp lệ)."""
    conflicts = 0
    for u, v in G.edges():
        if coloring.get(u) == coloring.get(v):
            conflicts += 1
    return conflicts


def is_valid_coloring(coloring, G):
    """Kiểm tra lời giải tô màu có hợp lệ không."""
    return count_conflicts(coloring, G) == 0


def compute_proximity_cost(schedule, conflict_matrix, exam_list, total_students):
    """
    Tính proximity cost theo công thức Carter.
    
    cost = (1/S) * Σ c_ij * 2^(5 - |s_i - s_j|) 
           cho các cặp (i,j) có |s_i - s_j| <= 5
    """
    n = len(exam_list)
    cost = 0.0
    
    for i in range(n):
        for j in range(i + 1, n):
            if conflict_matrix[i][j] > 0:
                si = schedule.get(i, 0)
                sj = schedule.get(j, 0)
                gap = abs(si - sj)
                if 1 <= gap <= 5:
                    cost += conflict_matrix[i][j] * (2 ** (5 - gap))
    
    if total_students > 0:
        cost /= total_students
    
    return cost

def create_coloring_comparison_table(results):
    """
    Tạo bảng so sánh kết quả tô màu.
    
    Args:
        results: dict{algorithm_name: result_dict}
                 Mỗi result_dict cần có: 'num_colors', 'time'
                 
    Returns:
        pd.DataFrame
    """
    rows = []
    for name, result in results.items():
        rows.append({
            'Thuật toán': name,
            'Số màu': result.get('num_colors', '-'),
            'Thời gian (s)': f"{result.get('time', 0):.4f}",
            'Tối ưu': '✓' if result.get('optimal', False) else '-',
            'Ghi chú': result.get('note', '')
        })
    
    return pd.DataFrame(rows)


def create_scheduling_comparison_table(results):
    """
    Tạo bảng so sánh kết quả lập lịch.
    
    Args:
        results: dict{algorithm_name: result_dict}
                 
    Returns:
        pd.DataFrame
    """
    rows = []
    for name, result in results.items():
        rows.append({
            'Thuật toán': name,
            'Số slots': result.get('num_timeslots', '-'),
            'Proximity Cost': f"{result.get('proximity_cost', 0):.4f}",
            'Thời gian (s)': f"{result.get('time', 0):.4f}",
            'Ghi chú': result.get('note', '')
        })
    
    return pd.DataFrame(rows)


def create_full_comparison_table(coloring_results, scheduling_results):
    """
    Tạo bảng so sánh tổng hợp cả tô màu và lập lịch.
    
    Returns:
        pd.DataFrame
    """
    rows = []
    all_algos = set(list(coloring_results.keys()) + list(scheduling_results.keys()))
    
    for name in all_algos:
        cr = coloring_results.get(name, {})
        sr = scheduling_results.get(name, {})
        rows.append({
            'Thuật toán': name,
            'Số màu (GC)': cr.get('num_colors', '-'),
            'Thời gian GC (s)': f"{cr.get('time', 0):.4f}" if cr else '-',
            'Số slots (Sched)': sr.get('num_timeslots', '-'),
            'Proximity Cost': f"{sr.get('proximity_cost', 0):.4f}" if sr else '-',
            'Thời gian Sched (s)': f"{sr.get('time', 0):.4f}" if sr else '-',
        })
    
    return pd.DataFrame(rows)

def plot_color_comparison_bar(results, title="So sánh số màu giữa các thuật toán"):
    """Biểu đồ cột so sánh số màu."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    names = list(results.keys())
    colors_used = [results[n].get('num_colors', 0) for n in names]
    times = [results[n].get('time', 0) for n in names]
    
    bar_colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']
    
    # Biểu đồ số màu
    bars = axes[0].bar(names, colors_used, color=bar_colors[:len(names)], edgecolor='white')
    axes[0].set_title("Số màu sử dụng", fontsize=13, fontweight='bold')
    axes[0].set_ylabel("Số màu")
    for bar, val in zip(bars, colors_used):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    str(val), ha='center', va='bottom', fontweight='bold')
    
    # Biểu đồ thời gian
    bars = axes[1].bar(names, times, color=bar_colors[:len(names)], edgecolor='white')
    axes[1].set_title("Thời gian chạy", fontsize=13, fontweight='bold')
    axes[1].set_ylabel("Giây (s)")
    axes[1].set_yscale('log')
    for bar, val in zip(bars, times):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.1,
                    f"{val:.3f}", ha='center', va='bottom', fontsize=9)
    
    plt.suptitle(title, fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    return fig


def plot_scheduling_comparison_bar(results, title="So sánh kết quả lập lịch"):
    """Biểu đồ cột so sánh kết quả lập lịch."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    names = list(results.keys())
    slots = [results[n].get('num_timeslots', 0) for n in names]
    costs = [results[n].get('proximity_cost', 0) for n in names]
    times = [results[n].get('time', 0) for n in names]
    
    bar_colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']
    
    # Biểu đồ số slots
    bars = axes[0].bar(names, slots, color=bar_colors[:len(names)], edgecolor='white')
    axes[0].set_title("Số timeslots", fontsize=13, fontweight='bold')
    axes[0].set_ylabel("Slots")
    for bar, val in zip(bars, slots):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    str(val), ha='center', va='bottom', fontweight='bold')
    
    # Biểu đồ proximity cost
    bars = axes[1].bar(names, costs, color=bar_colors[:len(names)], edgecolor='white')
    axes[1].set_title("Proximity Cost", fontsize=13, fontweight='bold')
    axes[1].set_ylabel("Cost")
    for bar, val in zip(bars, costs):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.02,
                    f"{val:.2f}", ha='center', va='bottom', fontsize=9)
    
    # Biểu đồ thời gian
    bars = axes[2].bar(names, times, color=bar_colors[:len(names)], edgecolor='white')
    axes[2].set_title("Thời gian chạy", fontsize=13, fontweight='bold')
    axes[2].set_ylabel("Giây (s)")
    axes[2].set_yscale('log')
    for bar, val in zip(bars, times):
        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.1,
                    f"{val:.3f}", ha='center', va='bottom', fontsize=9)
    
    plt.suptitle(title, fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    return fig


def plot_convergence(history, title="Đồ thị hội tụ Tabu Search", ylabel="Giá trị hàm mục tiêu"):
    """Đồ thị hội tụ theo iteration."""
    fig, ax = plt.subplots(figsize=(10, 5))
    
    ax.plot(range(len(history)), history, color='#2196F3', linewidth=1.5, alpha=0.8)
    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Đánh dấu best
    if history:
        best_val = min(history)
        best_iter = history.index(best_val)
        ax.axhline(y=best_val, color='red', linestyle='--', alpha=0.5, label=f'Best = {best_val:.4f}')
        ax.plot(best_iter, best_val, 'ro', markersize=8)
        ax.legend()
    
    plt.tight_layout()
    return fig


def plot_schedule_heatmap(schedule, conflict_matrix, exam_list, 
                          title="Heatmap Lịch Thi"):
    """
    Heatmap hiển thị số SV theo timeslot.
    """
    if not schedule:
        return None
    
    num_slots = max(schedule.values())
    slot_students = np.zeros(num_slots)
    
    # Tính tổng SV mỗi slot
    # schedule: {node_idx: slot}
    for node, slot in schedule.items():
        if node < len(exam_list):
            slot_students[slot - 1] += 1  # Đếm số môn thi mỗi slot
    
    fig, ax = plt.subplots(figsize=(12, 4))
    
    slot_labels = [f"Slot {i+1}" for i in range(num_slots)]
    bars = ax.bar(slot_labels, slot_students, color='#2196F3', edgecolor='white')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("Timeslot")
    ax.set_ylabel("Số môn thi")
    
    for bar, val in zip(bars, slot_students):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                   f"{int(val)}", ha='center', va='bottom', fontsize=8)
    
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.tight_layout()
    return fig


def plot_slot_distribution(schedule, courses, exam_list,
                           title="Phân bố sinh viên theo Timeslot"):
    """Biểu đồ phân bố sinh viên theo slot."""
    if not schedule:
        return None
    
    num_slots = max(schedule.values())
    slot_student_count = np.zeros(num_slots)
    
    for node, slot in schedule.items():
        if node < len(exam_list):
            exam_id = exam_list[node]
            slot_student_count[slot - 1] += courses.get(exam_id, 0)
    
    fig, ax = plt.subplots(figsize=(12, 5))
    
    slot_labels = [f"Slot {i+1}" for i in range(num_slots)]
    ax.bar(slot_labels, slot_student_count, color='#4CAF50', edgecolor='white')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("Timeslot")
    ax.set_ylabel("Tổng số sinh viên")
    ax.axhline(y=np.mean(slot_student_count), color='red', linestyle='--',
               alpha=0.7, label=f'Trung bình: {np.mean(slot_student_count):.0f}')
    ax.legend()
    
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.tight_layout()
    return fig


def plot_radar_chart(results, metrics_keys, metric_labels=None,
                     title="So sánh đa chiều các thuật toán"):
    """
    Biểu đồ radar so sánh nhiều thuật toán trên nhiều metrics.
    
    Args:
        results: dict{algo_name: dict{metric: value}}
        metrics_keys: list of metric keys
        metric_labels: list of display labels
        title: str
    """
    if metric_labels is None:
        metric_labels = metrics_keys
    
    num_metrics = len(metrics_keys)
    angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False).tolist()
    angles += angles[:1]  # Đóng vòng
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']
    
    for idx, (name, result) in enumerate(results.items()):
        values = [result.get(k, 0) for k in metrics_keys]
        
        # Chuẩn hóa 0-1 (dùng max qua tất cả thuật toán)
        max_vals = [max(results[n].get(k, 0) for n in results) for k in metrics_keys]
        norm_values = [v / m if m > 0 else 0 for v, m in zip(values, max_vals)]
        norm_values += norm_values[:1]
        
        ax.plot(angles, norm_values, 'o-', linewidth=2, 
                label=name, color=colors[idx % len(colors)])
        ax.fill(angles, norm_values, alpha=0.15, color=colors[idx % len(colors)])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    
    plt.tight_layout()
    return fig
