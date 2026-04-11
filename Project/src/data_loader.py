import itertools
import networkx as nx
import numpy as np


def load_courses(crs_path):
    """
    Đọc file .crs → dict{exam_id: num_students}.
    
    Mỗi dòng có dạng: "0001 24" (mã môn thi, số sinh viên đăng ký).
    
    Args:
        crs_path: Đường dẫn đến file .crs
        
    Returns:
        dict: {exam_id (int): num_students (int)}
    """
    courses = {}
    with open(crs_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                cid = int(parts[0])
                size = int(parts[1])
                courses[cid] = size
    return courses


def load_students(stu_path):
    """
    Đọc file .stu → list[list[int]] (danh sách môn thi mỗi sinh viên).
    
    Mỗi dòng chứa danh sách mã môn thi mà 1 SV đăng ký.
    
    Args:
        stu_path: Đường dẫn đến file .stu
        
    Returns:
        list: Danh sách các list môn thi cho từng sinh viên
    """
    students = []
    with open(stu_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            exams = list(map(int, line.split()))
            if exams:
                students.append(exams)
    return students


def build_conflict_matrix(courses, students):
    """
    Xây dựng ma trận xung đột từ dữ liệu courses và students.
    
    conflict[i][j] = số sinh viên thi cả môn i và môn j.
    
    Args:
        courses: dict từ load_courses()
        students: list từ load_students()
        
    Returns:
        tuple: (conflict_matrix: np.ndarray, exam_list: list)
            - conflict_matrix[i][j] = số SV thi cả exam_list[i] và exam_list[j]
            - exam_list: danh sách mã môn thi (sorted)
    """
    exam_list = sorted(courses.keys())
    exam_to_idx = {exam: idx for idx, exam in enumerate(exam_list)}
    n = len(exam_list)
    
    conflict = np.zeros((n, n), dtype=int)
    
    for student_exams in students:
        # Lọc chỉ các môn có trong danh sách courses
        valid_exams = [e for e in student_exams if e in exam_to_idx]
        for ei, ej in itertools.combinations(valid_exams, 2):
            i = exam_to_idx[ei]
            j = exam_to_idx[ej]
            conflict[i][j] += 1
            conflict[j][i] += 1
    
    return conflict, exam_list


def build_conflict_graph(courses, students):
    """
    Xây dựng đồ thị xung đột NetworkX.
    
    - Mỗi đỉnh = 1 môn thi
    - Cạnh (i, j) nếu có ≥ 1 SV thi cả 2 môn
    - Trọng số cạnh = số SV xung đột
    
    Args:
        courses: dict từ load_courses()
        students: list từ load_students()
        
    Returns:
        tuple: (G: nx.Graph, conflict_matrix: np.ndarray, exam_list: list)
    """
    conflict, exam_list = build_conflict_matrix(courses, students)
    n = len(exam_list)
    
    G = nx.Graph()
    
    # Thêm đỉnh với thuộc tính
    for idx, exam_id in enumerate(exam_list):
        G.add_node(idx, exam_id=exam_id, num_students=courses[exam_id])
    
    # Thêm cạnh (chỉ khi có xung đột)
    for i in range(n):
        for j in range(i + 1, n):
            if conflict[i][j] > 0:
                G.add_edge(i, j, weight=conflict[i][j])
    
    return G, conflict, exam_list


def get_graph_stats(G):
    """
    Thống kê đồ thị xung đột.
    
    Args:
        G: nx.Graph - đồ thị xung đột
        
    Returns:
        dict: Các thống kê về đồ thị
    """
    degrees = [d for _, d in G.degree()]
    
    stats = {
        'num_vertices': G.number_of_nodes(),
        'num_edges': G.number_of_edges(),
        'density': nx.density(G),
        'avg_degree': np.mean(degrees) if degrees else 0,
        'max_degree': max(degrees) if degrees else 0,
        'min_degree': min(degrees) if degrees else 0,
        'median_degree': np.median(degrees) if degrees else 0,
    }
    
    return stats


def print_graph_stats(stats):
    """In thống kê đồ thị ra console."""
    print("=" * 50)
    print("THỐNG KÊ ĐỒ THỊ XUNG ĐỘT")
    print("=" * 50)
    print(f"  Số đỉnh: {stats['num_vertices']}")
    print(f"  Số cạnh: {stats['num_edges']}")
    print(f"  Mật độ đồ thị: {stats['density']:.4f}")
    print(f"  Bậc trung bình: {stats['avg_degree']:.2f}")
    print(f"  Bậc lớn nhất: {stats['max_degree']}")
    print(f"  Bậc nhỏ nhất: {stats['min_degree']}")
    print(f"  Bậc trung vị: {stats['median_degree']:.1f}")
    print("=" * 50)


def load_dataset(crs_path, stu_path):
    """
    Hàm tiện ích: load toàn bộ dataset và trả về tất cả thông tin cần thiết.
    
    Args:
        crs_path: Đường dẫn file .crs
        stu_path: Đường dẫn file .stu
        
    Returns:
        dict: {
            'courses': dict,
            'students': list,
            'graph': nx.Graph,
            'conflict_matrix': np.ndarray,
            'exam_list': list,
            'stats': dict,
            'total_students': int
        }
    """
    courses = load_courses(crs_path)
    students = load_students(stu_path)
    G, conflict, exam_list = build_conflict_graph(courses, students)
    stats = get_graph_stats(G)
    
    return {
        'courses': courses,
        'students': students,
        'graph': G,
        'conflict_matrix': conflict,
        'exam_list': exam_list,
        'stats': stats,
        'total_students': len(students)
    }


def load_dimacs_graph(filepath):
    """
    Đọc file đồ thị định dạng DIMACS (.col).
    
    Định dạng DIMACS:
        - Dòng bắt đầu bằng 'c': comment (bỏ qua)
        - Dòng 'p edge N M': header (N = số đỉnh, M = số cạnh)
        - Dòng 'e u v': cạnh nối đỉnh u và v (1-indexed)
    
    Args:
        filepath: Đường dẫn đến file .col
        
    Returns:
        tuple: (G: nx.Graph, stats: dict)
            - G: Đồ thị NetworkX (đỉnh 0-indexed)
            - stats: Thống kê cơ bản của đồ thị
    """
    G = nx.Graph()
    num_vertices = 0
    num_edges_expected = 0
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            if line.startswith('c'):
                # Comment line – bỏ qua
                continue
            elif line.startswith('p'):
                # Header: p edge N M
                parts = line.split()
                num_vertices = int(parts[2])
                num_edges_expected = int(parts[3])
                # Thêm các đỉnh (chuyển sang 0-indexed)
                for i in range(num_vertices):
                    G.add_node(i)
            elif line.startswith('e'):
                # Edge: e u v (1-indexed → chuyển sang 0-indexed)
                parts = line.split()
                u = int(parts[1]) - 1
                v = int(parts[2]) - 1
                G.add_edge(u, v)
    
    stats = get_graph_stats(G)
    return G, stats


def load_binary_dimacs_graph(filepath):
    """
    Đọc file đồ thị định dạng DIMACS nhị phân (.col.b).
    
    Định dạng binary DIMACS:
        - Dòng đầu tiên (ASCII): số byte của phần preamble
        - Preamble (ASCII): chứa comment 'c' và header 'p edge N M'
        - Dữ liệu nhị phân: ma trận kề tam giác dưới, packed theo byte
          + Mỗi đỉnh i (0-indexed) lưu i bits kết nối tới đỉnh 0..i-1
          + Bits packed vào bytes, MSB first
    
    Args:
        filepath: Đường dẫn đến file .col.b
        
    Returns:
        tuple: (G: nx.Graph, stats: dict)
            - G: Đồ thị NetworkX (đỉnh 0-indexed)
            - stats: Thống kê cơ bản của đồ thị
    """
    import math
    
    with open(filepath, 'rb') as f:
        content = f.read()
    
    # Dòng đầu tiên (ASCII, kết thúc bằng newline): số byte preamble
    first_newline = content.index(b'\n')
    preamble_length = int(content[:first_newline])
    
    # Đọc preamble text
    preamble_start = first_newline + 1
    preamble_bytes = content[preamble_start:preamble_start + preamble_length]
    preamble_text = preamble_bytes.decode('ascii', errors='ignore')
    
    # Parse số đỉnh N và số cạnh M từ preamble
    num_vertices = 0
    num_edges_expected = 0
    for line in preamble_text.split('\n'):
        line = line.strip()
        if line.startswith('p'):
            parts = line.split()
            num_vertices = int(parts[2])
            num_edges_expected = int(parts[3])
            break
    
    # Dữ liệu nhị phân bắt đầu sau preamble
    binary_start = preamble_start + preamble_length
    binary_data = content[binary_start:]
    
    # Xây dựng đồ thị từ ma trận kề tam giác dưới
    G = nx.Graph()
    for i in range(num_vertices):
        G.add_node(i)
    
    offset = 0
    for i in range(1, num_vertices):
        # Đỉnh i có i bits kết nối tới đỉnh 0..i-1
        num_bytes = math.ceil(i / 8)
        row_bytes = binary_data[offset:offset + num_bytes]
        
        for j in range(i):
            byte_idx = j // 8
            bit_idx = 7 - (j % 8)  # MSB first
            if byte_idx < len(row_bytes) and row_bytes[byte_idx] & (1 << bit_idx):
                G.add_edge(i, j)
        
        offset += num_bytes
    
    stats = get_graph_stats(G)
    return G, stats


def load_any_dimacs_graph(filepath):
    """
    Hàm tiện ích: tự động phát hiện định dạng file (.col hoặc .col.b) và load.
    
    Args:
        filepath: Đường dẫn file .col hoặc .col.b
        
    Returns:
        tuple: (G: nx.Graph, stats: dict)
    """
    if str(filepath).endswith('.col.b') or str(filepath).endswith('.b'):
        return load_binary_dimacs_graph(filepath)
    else:
        return load_dimacs_graph(filepath)


def load_col_dataset(filepath):
    """
    Hàm tiện ích: load dataset từ file DIMACS .col cho bài toán tô màu thuần túy.
    
    Args:
        filepath: Đường dẫn file .col hoặc .col.b
        
    Returns:
        dict: {
            'graph': nx.Graph,
            'stats': dict
        }
    """
    G, stats = load_any_dimacs_graph(filepath)
    return {
        'graph': G,
        'stats': stats
    }
