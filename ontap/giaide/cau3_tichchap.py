"""
===============================================================================
SCRIPT TÍNH NHANH CÂU 3 — TÍCH CHẬP ẢNH MỨC XÁM (THEO CÁCH GIẢI CỦA THẦY)
===============================================================================

1. CÁCH MỞ POWERSHELL VÀ CHẠY SCRIPT KHI THI:
   - Mở PowerShell tại thư mục gốc của project (e:\\UIT\\low-light-image-enhancement-cnn),
     hoặc bấm Shift + Chuột phải vào thư mục -> "Open PowerShell window here".
   - Chạy từ thư mục gốc project:
       python .\\ontap\\giaide\\cau3_tichchap.py
   - Hoặc nếu đã đứng sẵn trong thư mục ontap\\giaide:
       cd e:\\UIT\\low-light-image-enhancement-cnn\\ontap\\giaide
       python .\\cau3_tichchap.py

   (Nếu máy dùng lệnh `py` thay vì `python`, chạy: `py .\\ontap\\giaide\\cau3_tichchap.py`)

2. CÁCH SỬA SỐ LIỆU KHI ĐỀ THI ĐỔI BÀI:
   - Bước 1: Mở file này, kéo xuống phần "PHẦN NHẬP DỮ LIỆU KHI THI".
   - Bước 2: Nhập từng ô của ma trận ảnh X và bộ lọc K (hỗ trợ cả số nguyên
     và số thực như -0.1, -0.3, 0.5; kích thước ma trận X tùy ý, K lẻ 3x3 hoặc 5x5).
   - Bước 3: Lưu file (Ctrl + S) rồi chạy lại lệnh PowerShell ở mục 1.
   - Bước 4: Chép phần khai triển phép tính và kết quả A, B, C, D... vào tờ đề thi.

3. LƯU Ý BẪY CỦA THẦY ĐÃ ĐƯỢC XỬ LÝ SẴN TRONG SCRIPT:
   - Nhân trực tiếp từng phần tử tương ứng (KHÔNG lật/xoay 180 độ bộ lọc K).
   - Bỏ qua các ô có hệ số K = 0 khi in biểu thức khai triển cho gọn.
   - Khi IS_GRAYSCALE_8BIT = True (đề ghi "ảnh kết quả là ảnh mức xám"):
       + Nếu ra số thực -> tự động làm tròn thành số nguyên (ROUND_HALF_UP).
       + Nếu < 0 -> gán về 0; nếu > 255 -> gán về 255.
===============================================================================
"""

from decimal import Decimal, ROUND_HALF_UP
import sys


# =============================================================================
# PHẦN NHẬP DỮ LIỆU KHI THI (Sửa trực tiếp các số trong X và K bên dưới)
# =============================================================================

# Ảnh mức xám đầu vào X (dòng trước, cột sau — mặc định theo Câu 3 trong dethi.md)
X = [
    [10,  20,  30,  40],
    [60,  70,  80,  90],
    [40,  50,  60,  70],
    [70,  60,  50,  40],
]

# Bộ lọc K (hỗ trợ ma trận vuông kích thước lẻ: 3x3, 5x5... và cả số thực)
K = [
    [0.1, 0.2, 0.2],
    [ 0,  -1,  0],
    [ 0.2,  0.2,  0.1],
]

# Đặt True nếu đề nói ảnh kết quả là ảnh mức xám 8-bit (làm tròn nguyên & kẹp [0, 255])
# Đặt False nếu muốn giữ nguyên giá trị thô (số âm / số thực)
IS_GRAYSCALE_8BIT = True

# Giá trị gán cho vùng viền ngoài (mặc định bằng 0 giống bảng kết quả của đề)
BORDER_VALUE = 0


# =============================================================================
# PHẦN TÍNH TOÁN (Không cần chỉnh sửa khi làm bài thi)
# =============================================================================

def _to_dec(val) -> Decimal:
    """Chuyển số nguyên/thực/chuỗi sang Decimal để tránh sai số dấu phẩy động."""
    return Decimal(str(val))


def _fmt_dec(val: Decimal) -> str:
    """Định dạng Decimal gọn đẹp (bỏ số 0 thừa ở phần thập phân)."""
    normalized = val.normalize()
    text = format(normalized, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _cell_label(idx: int) -> str:
    """Sinh tên ô kết quả: A, B, C, ..., Z, AA, AB..."""
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if idx < len(letters):
        return letters[idx]
    q, r = divmod(idx, len(letters))
    return f"{letters[q - 1]}{letters[r]}"


def _validate_inputs(x_mat, k_mat) -> None:
    """Kiểm tra kích thước hợp lệ của ma trận ảnh X và bộ lọc K."""
    if not x_mat or not x_mat[0]:
        raise ValueError("Ma trận X không được rỗng.")
    cols_x = len(x_mat[0])
    if any(len(row) != cols_x for row in x_mat):
        raise ValueError("Các dòng trong ma trận X phải có cùng số cột.")

    if not k_mat or not k_mat[0]:
        raise ValueError("Bộ lọc K không được rỗng.")
    rows_k, cols_k = len(k_mat), len(k_mat[0])
    if any(len(row) != cols_k for row in k_mat):
        raise ValueError("Các dòng trong bộ lọc K phải có cùng số cột.")
    if rows_k != cols_k or rows_k % 2 == 0:
        raise ValueError("Bộ lọc K phải là ma trận vuông kích thước lẻ (3x3, 5x5...).")
    if len(x_mat) < rows_k or cols_x < cols_k:
        raise ValueError("Kích thước ma trận X phải >= kích thước bộ lọc K.")


def _print_matrix(title: str, mat) -> None:
    """In ma trận kèm chỉ số dòng/cột dạng bảng căn đều."""
    rows, cols = len(mat), len(mat[0])
    str_mat = [[str(cell) for cell in row] for row in mat]
    col_w = max(3, max(len(s) for row in str_mat for s in row), len(str(cols - 1)))

    print(f"\n{title} ({rows}x{cols}):")
    header = "     " + " ".join(f"{c:>{col_w}}" for c in range(cols))
    print(header)
    print("     " + "-" * (cols * (col_w + 1) - 1))
    for r in range(rows):
        row_str = " ".join(f"{str_mat[r][c]:>{col_w}}" for c in range(cols))
        print(f" {r:>2} | {row_str}")


def compute_convolution(x_mat, k_mat, grayscale_8bit: bool = True, border_value=0):
    """Tính tích chập không lật kernel và trả về kết quả từng ô cùng ma trận đầu ra."""
    _validate_inputs(x_mat, k_mat)

    rows_x, cols_x = len(x_mat), len(x_mat[0])
    k_size = len(k_mat)
    pad = k_size // 2

    x_dec = [[_to_dec(v) for v in row] for row in x_mat]
    k_dec = [[_to_dec(v) for v in row] for row in k_mat]

    result_matrix = [[border_value for _ in range(cols_x)] for _ in range(rows_x)]
    steps = []
    idx = 0

    for r in range(pad, rows_x - pad):
        for c in range(pad, cols_x - pad):
            label = _cell_label(idx)
            idx += 1

            terms = []
            raw_sum = Decimal("0")
            for dr in range(-pad, pad + 1):
                for dc in range(-pad, pad + 1):
                    k_val = k_dec[dr + pad][dc + pad]
                    x_val = x_dec[r + dr][c + dc]
                    raw_sum += k_val * x_val
                    if k_val != 0:
                        k_str = f"({_fmt_dec(k_val)})" if k_val < 0 else _fmt_dec(k_val)
                        x_str = f"({_fmt_dec(x_val)})" if x_val < 0 else _fmt_dec(x_val)
                        terms.append(f"{k_str}*{x_str}")

            expr = " + ".join(terms) if terms else "0"
            note = ""

            if grayscale_8bit:
                rounded = int(raw_sum.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
                clamped = max(0, min(255, rounded))
                notes = []
                if raw_sum != rounded:
                    notes.append(f"làm tròn -> {rounded}")
                if clamped != rounded:
                    notes.append(f"chặn ngưỡng ảnh xám [0, 255] -> {clamped}")
                note = f" ({'; '.join(notes)})" if notes else ""
                final_val = clamped
            else:
                final_val = int(raw_sum) if raw_sum == raw_sum.to_integral_value() else float(raw_sum)

            result_matrix[r][c] = final_val
            steps.append({
                "label": label,
                "pos": (r, c),
                "expr": expr,
                "raw": _fmt_dec(raw_sum),
                "final": final_val,
                "note": note,
            })

    return result_matrix, steps


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("=" * 72)
    print("KẾT QUẢ TÍNH TÍCH CHẬP — CÂU 3 (CS2203)")
    print(f"Chế độ ảnh mức xám 8-bit [0, 255]: {'BẬT' if IS_GRAYSCALE_8BIT else 'TẮT'}")
    print("=" * 72)

    _print_matrix("Ảnh mức xám X", X)
    _print_matrix("Bộ lọc K (nhân trực tiếp, không lật 180 độ)", K)

    result_matrix, steps = compute_convolution(
        X, K, grayscale_8bit=IS_GRAYSCALE_8BIT, border_value=BORDER_VALUE
    )

    print("\nCHI TIẾT CÁCH TÍNH TỪNG Ô (bỏ qua hệ số K = 0):")
    for item in steps:
        r, c = item["pos"]
        print(
            f"- {item['label']} [hàng {r}, cột {c}] = {item['expr']} "
            f"= {item['raw']}{item['note']}  =>  {item['label']} = {item['final']}"
        )

    _print_matrix("Ảnh kết quả", result_matrix)

    summary = " | ".join(f"{item['label']} = {item['final']}" for item in steps)
    print("\nĐÁP SỐ TÓM TẮT ĐỂ ĐIỀN VÀO ĐỀ THI:")
    print(summary)
    print("=" * 72)


if __name__ == "__main__":
    main()
