# ĐỀ THI CUỐI HỌC KỲ & LỜI GIẢI CHI TIẾT — ĐỀ 01

- **Trường:** TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN — PHÒNG ĐÀO TẠO SĐH & KHCN *(nguyên văn trong PDF: HÒNG ĐÀO TẠO SĐH & KHCN)*
- **Môn:** Xử lý ảnh và Thị giác máy tính
- **Mã môn/lớp:** CS2203.CH201
- **Thời gian:** 90 phút
- **Tài liệu đối chiếu:** [dethi.md](file:///e:/UIT/low-light-image-enhancement-cnn/ontap/tailieu/dethi.md) | [giaide1.md](file:///e:/UIT/low-light-image-enhancement-cnn/ontap/giaide/giaide1.md) | [bang.jpg](file:///e:/UIT/low-light-image-enhancement-cnn/ontap/giaide/bang.jpg)

**Quy định phòng thi:**
- Học viên làm bài trực tiếp lên đề thi.
- Học viên được sử dụng tài liệu (gồm máy vi tính, laptop, tài liệu giấy,…) nhưng không được tham khảo hay sao chép bài làm của bạn.
- Cán bộ coi thi không giải thích gì thêm.

| Thông tin học viên | CÁN BỘ COI THI | ĐIỂM / CÁN BỘ CHẤM THI |
| :--- | :---: | :---: |
| **STT:** ............................................<br>**MSHV:** .........................................<br>**HỌ VÀ TÊN HV:** ...........................<br>**PHÒNG THI:** .................................. | | |

---

## Câu 1 (1.5 điểm)

### Đề bài

Ảnh số là gì ? Vai trò của ảnh số trong Xử lý ảnh và Thị giác máy tính ? Vẽ minh họa một ảnh số có kích thức 4x3 gồm các giá trị: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11.

### Lời giải (theo cách của thầy)

- **Ảnh số là gì?**
  Ảnh số (*digital image*) là dạng biểu diễn hình ảnh trên máy tính bằng các giá trị số (số hóa), dưới dạng một **ma trận** (lưới) các điểm ảnh (*pixel*), mỗi điểm ảnh chứa giá trị thể hiện độ sáng hoặc màu sắc.
- **Vai trò của ảnh số trong Xử lý ảnh và Thị giác máy tính:**
  Ảnh số là dữ liệu đầu vào số hóa để máy tính lưu trữ và tính toán dưới dạng ma trận/vector:
  - **Trong Xử lý ảnh (Image Processing):** Ảnh số vừa là **Input ($A$)** vừa là **Output ($A'$)** — biến đổi ảnh này thành ảnh khác nhưng **không thay đổi nội dung** *(ví dụ: đưa vào một ảnh chụp bị mờ hoặc nhiễu hạt, đầu ra là ảnh rõ nét và ít nhiễu hơn)*.
  - **Trong Thị giác máy tính (Computer Vision):** Ảnh số là **Input** để các mô hình máy học nhận thức và trích xuất thông tin ngữ nghĩa bên trong ảnh *(ví dụ: đưa vào ảnh chứa một con chó, đầu ra là nhãn `"chó"`)*.
- **Vẽ minh họa ảnh số có kích thước $4 \times 3$ gồm các giá trị `0..11`:**
  Vì đề hỏi **"ảnh số có kích thước $4 \times 3$"** $\Rightarrow$ theo quy ước ma trận (**dòng trước, cột sau**), vẽ ma trận **4 dòng $\times$ 3 cột** (chiều rộng = 3, chiều cao = 4):

$$\begin{bmatrix} 0 & 1 & 2 \\ 3 & 4 & 5 \\ 6 & 7 & 8 \\ 9 & 10 & 11 \end{bmatrix}$$

> [!NOTE]
> **Lưu ý bẫy của thầy:** Đề cố tình viết sai chính tả `"kích thức"` và dùng cụm `"ảnh số ... 4x3"`. Theo thầy giảng (`[13:52]`, `[16:10]` trong `giaide1.md`), `"ảnh số 4x3"` được biểu diễn trên máy tính bằng ma trận **4 dòng $\times$ 3 cột** (khác với cách nói `"ảnh 4x3"` hiểu là rộng 4 $\times$ cao 3). Khi nêu ví dụ Xử lý ảnh và Thị giác máy tính cần nêu ví dụ cụ thể, tránh nói chung chung.

---

## Câu 2 (1.0 điểm)

### Đề bài

Trong các đồ án môn học được các anh chị học viên trình bày trong lớp, anh chị nhận thấy bài toán nào là thú vị đối với các anh chị ? Anh chị hãy phát biểu Input và Output của bài toán này.

### Lời giải (theo cách của thầy)

- **Bài toán thú vị (chọn đồ án trình bày trong lớp của học viên Phạm Duy Khánh):**
  **Phát hiện và phân vùng bất thường zero-shot trên ảnh công nghiệp** *(đồ án: Tái hiện phương pháp MuSc cho phát hiện và phân vùng bất thường zero-shot trên ảnh công nghiệp — [CS2203-MuSc-Slide-trinh-bay.pdf](file:///e:/UIT/low-light-image-enhancement-cnn/presentation/slide/CS2203-MuSc-Slide-trinh-bay.pdf))*.
- **Phát biểu Input và Output:**
  - **Input:** Một tập $D_c = \{x_1, \dots, x_N\}$ gồm $N$ ảnh số công nghiệp **chưa gán nhãn** thuộc cùng một loại sản phẩm (*product category* $c$) — không dùng nhãn, mask hay text prompt khi suy luận.
  - **Output:** Với từng ảnh $x_i$ trong tập, mô hình xuất ra:
    - **Anomaly score $s_i$ (cấp ảnh):** điểm đánh giá mức độ bất thường của toàn bộ ảnh (để phân loại ảnh bình thường/có lỗi sau khi chọn ngưỡng).
    - **Anomaly map $A_i$ (cấp pixel):** bản đồ nhiệt (*heatmap*) định vị chính xác vùng khuyết tật/bất thường trên sản phẩm.

> [!NOTE]
> **Lưu ý của thầy (`[16:47]`–`[17:54]`):** Chọn tối thiểu chính đồ án mình đã làm (hoặc đồ án có thật trong danh sách đề tài của lớp), phát biểu ngắn gọn và chính xác Input, Output của bài toán đó; không tự bịa đề tài ngoài lớp.

---

## Câu 3 (1.0 điểm)

### Đề bài

Phép toán tính tích chập là một phép toán quan trọng trong xử lý ảnh và thị giác máy tính. Giả sử một ảnh mức xám $X$ và hệ số của bộ lọc $K$ như sau:

**Ảnh mức xám $X$:**

|   | **0** | **1** | **2** | **3** |
| :-: | :-: | :-: | :-: | :-: |
| **0** | 10 | 20 | 30 | 40 |
| **1** | 60 | 70 | 80 | 90 |
| **2** | 40 | 50 | 60 | 70 |
| **3** | 70 | 60 | 50 | 40 |

$$\otimes$$

**Bộ lọc $K$:**

| | | |
| :-: | :-: | :-: |
| -1 | -3 | -1 |
| 0 | 0 | 0 |
| 1 | 3 | 1 |

$$=$$

**Ảnh kết quả:**

|   | **0** | **1** | **2** | **3** |
| :-: | :-: | :-: | :-: | :-: |
| **0** | 0 | 0 | 0 | 0 |
| **1** | 0 | ...A.... | ...B... | 0 |
| **2** | 0 | ...C... | ...D... | 0 |
| **3** | 0 | 0 | 0 | 0 |

Ảnh kết quả sau khi lọc là mộ ảnh mức xám. Anh chị hãy xác định các giá trị:

- `A =`
- `B =`
- `C =`
- `D =`

### Lời giải (theo cách của thầy)

Thực hiện nhân trực tiếp từng phần tử tương ứng giữa vùng $3 \times 3$ trên ảnh $X$ và bộ lọc $K$ (bỏ qua hàng giữa có hệ số $0$):

- **A** *(tại vị trí $(1, 1)$)* $= (-1)\cdot 10 + (-3)\cdot 20 + (-1)\cdot 30 + 1\cdot 40 + 3\cdot 50 + 1\cdot 60 = -100 + 250 = \mathbf{150}$
- **B** *(tại vị trí $(1, 2)$)* $= (-1)\cdot 20 + (-3)\cdot 30 + (-1)\cdot 40 + 1\cdot 50 + 3\cdot 60 + 1\cdot 70 = -150 + 300 = \mathbf{150}$
- **C** *(tại vị trí $(2, 1)$)* $= (-1)\cdot 60 + (-3)\cdot 70 + (-1)\cdot 80 + 1\cdot 70 + 3\cdot 60 + 1\cdot 50 = -350 + 300 = -50 < 0 \Rightarrow \mathbf{0}$
- **D** *(tại vị trí $(2, 2)$)* $= (-1)\cdot 70 + (-3)\cdot 80 + (-1)\cdot 90 + 1\cdot 60 + 3\cdot 50 + 1\cdot 40 = -400 + 250 = -150 < 0 \Rightarrow \mathbf{0}$

**Đáp số:** `A = 150`, `B = 150`, `C = 0`, `D = 0`.

> [!NOTE]
> **Lưu ý bẫy của thầy (`[20:32]`, `[25:39]`, `[27:02]`):**
> 1. Nhân trực tiếp từng vị trí tương ứng với bộ lọc $K$, **không xoay $180^\circ$ kernel** (AI thường tự lật kernel theo định nghĩa toán học nên sẽ bị ngược dấu).
> 2. Đề ghi rõ kết quả là **ảnh mức xám** (cố tình gõ `"mộ ảnh mức xám"`), do đó giá trị bắt buộc là số nguyên 8-bit nằm trong $[0, 255]$: tính ra $< 0$ phải gán về `0`, $> 255$ gán về `255`, và nếu ra số thực phải làm tròn thành số nguyên.

---

## Câu 4 (2.0 điểm)

### Đề bài

Cho trước một bản kết quả phân loại các ảnh vào một trong 3 lớp Chair, Table và Sofa:

| Số lượng ảnh | Tên lớp (class) đã biết trước (ground truth) | Mô hình dự đoán (predict) |
| :-: | :-: | :-: |
| 31 | Bầu | Bầu |
| 20 | Cua | Cua |
| 26 | Cá | Cá |
| 50 | Cọp | Cọp |
| 8 | Bầu | Cua |
| 6 | Cua | Cá |
| 5 | Cá | Cọp |
| 7 | Cọp | Bầu |
| 2 | Bầu | Cá |
| 9 | Cua | Cọp |
| 2 | Cá | Bầu |
| 3 | Cọp | Cua |

**a)** Tính ma trận Confusion Matrix và Accuracy tương ứng.

**b)** Tính các độ đo Precision, Recall cho từng lớp.

| | Bầu | Cua | Cá | Cọp |
| :--- | :-: | :-: | :-: | :-: |
| **Precision** | | | | |
| **Recall** | | | | |

### Lời giải (theo cách của thầy)

Nhìn thẳng vào bảng số liệu với 4 lớp theo đúng thứ tự đề cho (**Bầu, Cua, Cá, Cọp**), ô không có dữ liệu điền `0`:

**a) Ma trận Confusion Matrix và Accuracy:**

| GT \ Predict | Bầu | Cua | Cá | Cọp | **Tổng dòng (GT)** |
| :--- | :-: | :-: | :-: | :-: | :-: |
| **Bầu** | 31 | 8 | 2 | 0 | **41** |
| **Cua** | 0 | 20 | 6 | 9 | **35** |
| **Cá** | 2 | 0 | 26 | 5 | **33** |
| **Cọp** | 7 | 3 | 0 | 50 | **60** |
| **Tổng cột (Predict)** | **40** | **31** | **34** | **64** | **169** |

$$\text{Accuracy} = \frac{31 + 20 + 26 + 50}{31 + 8 + 2 + 20 + 6 + 9 + 2 + 26 + 5 + 7 + 3 + 50} = \frac{127}{169}$$

**b) Precision (theo cột: $\frac{\text{TP}}{\text{TP}+\text{FP}}$) và Recall (theo dòng: $\frac{\text{TP}}{\text{TP}+\text{FN}}$):**

| | Bầu | Cua | Cá | Cọp |
| :--- | :-: | :-: | :-: | :-: |
| **Precision** | $\frac{31}{40}$ | $\frac{20}{31}$ | $\frac{26}{34}$ | $\frac{50}{64}$ |
| **Recall** | $\frac{31}{41}$ | $\frac{20}{35}$ | $\frac{26}{33}$ | $\frac{50}{60}$ |

> [!NOTE]
> **Lưu ý bẫy của thầy (`[30:03]`, `[36:59]`, `[42:02]`, `[43:53]`):**
> 1. Câu dẫn cố tình ghi `"bản kết quả ... vào một trong 3 lớp Chair, Table và Sofa"` để đánh lừa AI; chỉ lấy trực tiếp các lớp trong bảng (`Bầu, Cua, Cá, Cọp`), giữ đúng thứ tự và **không tự ý dịch hay gộp nhãn**.
> 2. **Tuyệt đối không rút gọn phân số và không chia ra số thập phân** (giữ nguyên `127/169`, `20/35`, `26/34`, `50/64`, `50/60`) — thầy dặn rút gọn hoặc chia ra sẽ bị trừ điểm.

---

## Câu 5 (2.0 điểm)

### Đề bài

Cho một mạng học sâu được khai báo trong Python như sau:

```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

model = Sequential([
    Conv2D(32, (5, 5), activation='relu', padding='same', name='conv1',
           input_shape=(128, 128, 3)),
    MaxPooling2D(pool_size=(2, 2), name='pool1'),
    Conv2D(16, (5, 5), activation='relu', padding='same', name='conv2'),
    MaxPooling2D(pool_size=(2, 2), name='pool2'),
    # Flatten & FC
    Flatten(name='flatten'),
    Dense(128, activation='relu', name='fc1'),
    Dropout(0.5, name='dropout1'),
    Dense(64, activation='relu', name='fc2'),
    Dense(5, activation='softmax', name='output')
])
```

**a)** Hãy trình bày cách tính số lượng tham số của layer fc2?

**b)** Hãy xác số lượng pháp nhân (*) khi tính tích chập của layer có tên “conv2”:

**c)** Nếu sử dụng mạng học sâu trên để áp dụng cho bài toán phân loại 2 lớp là Dog và Cat thì layer “output” sẽ có dạng như thế nào :

### Lời giải (theo cách của thầy)

**a) Số lượng tham số của layer `fc2`:**
- Layer `fc1` có đầu ra $128$; layer `dropout1` không làm thay đổi kích thước đầu ra và không có tham số, nên đầu vào của `fc2` là $N_{\text{in}} = 128$, đầu ra của `fc2` là $N_{\text{out}} = 64$.
- Số lượng tham số của lớp Dense (`FC`) $= (N_{\text{in}} + 1) \times N_{\text{out}}$ (gồm $128 \times 64$ trọng số và $64$ bias):

$$\text{Số tham số của fc2} = (128 + 1) \times 64 = 129 \times 64 = \mathbf{8\,256}$$

**b) Số lượng phép nhân `(*)` khi tính tích chập của layer `conv2`:**
- Kích thước đầu vào của `conv2`:
  - Input gốc: $128 \times 128 \times 3$.
  - Sau `conv1` (32 filters, $5 \times 5$, `padding='same'`): $128 \times 128 \times 32$.
  - Sau `pool1` (`MaxPooling2D((2, 2))`): $64 \times 64 \times 32$ ($C_{\text{in}} = 32$).
- Layer `conv2` dùng `16` bộ lọc, mỗi bộ lọc kích thước $5 \times 5 \times 32$, với `padding='same'` nên feature map đầu ra có kích thước $64 \times 64 \times 16$.
- Số phép nhân `(*)` cho 1 điểm ảnh trên feature map đầu ra $= 5 \times 5 \times 32 = 800$.
- Tổng số phép nhân `(*)` của layer `conv2`:

$$(5 \times 5 \times 32) \times (64 \times 64) \times 16 = 800 \times 4\,096 \times 16 = \mathbf{52\,428\,800}$$

**c) Layer `output` cho bài toán phân loại 2 lớp (`Dog` và `Cat`):**
- Đổi số nơ-ron đầu ra từ `5` thành `2` (giữ nguyên hàm kích hoạt `softmax` của mô hình):
  ```python
  Dense(2, activation='softmax', name='output')
  ```
  *(Hoặc dùng 1 nơ-ron với `sigmoid`: `Dense(1, activation='sigmoid', name='output')`.)*

> [!NOTE]
> **Lưu ý bẫy của thầy:**
> - Câu a: `Dropout(0.5)` không có tham số và giữ nguyên số chiều $128$ đi vào `fc2`.
> - Câu b: Đề cố tình viết sai chính tả `"xác số lượng pháp nhân (*)"` và **chỉ hỏi số phép nhân `(*)`** (không cộng thêm phép cộng hay cộng thêm bias).

---

## Câu 6 (1.5 điểm)

### Đề bài

Giả sử lớp “cat” có 3 ảnh. Kết quả dự đoán như sau:

| Ảnh | GT (số người thật) | Dự đoán (với confidence và IoU) |
| :-: | :-: | :--- |
| A | 2 (G1, G2) | P1(0.95, IoU(P1,G1)=0.83, IoU(P1,G2)=0.30)<br>P2(0.88, IoU(P2,G1)=0.42, IoU(P2,G2)=0.65)<br>P3(0.85, IoU(P3,G1)=0.25, IoU(P3,G2)=0.55) |
| B | 2 (G3, G4) | P4(0.80, IoU(P4,G3)=0.25), IoU(P4,G4)=0.45) |
| C | 1 (G5) | P5(0.70, IoU(P5,G5)=0.65)<br>P6(0.90, IoU(P6,G5)=0.75) |

Giả sử các nhãn dự đoán đều đúng là “cat” và giá trị ngưỡng (threshold) IoU để xác định bouding box dự đoán (Pi) với Ground truth (Gj) là 0.50.

Hãy xác định các giá trị TP, FP của các bounding box và thực hiện tính các giá trị Precision và Recall tương ứng.

| Bouding box dự đoán (Pi) | Ảnh | Confidence | IoU cao nhất với GT | Xác định (TP, FP) | Precision | Recall |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| | | | | | | |
| | | | | | | |
| | | | | | | |
| | | | | | | |
| | | | | | | |
| | | | | | | |

### Lời giải (theo cách của thầy)

- Tổng số Ground Truth của lớp `"cat"` trên cả 3 ảnh: $\text{GT} = 2 + 2 + 1 = 5$ (`G1..G5`), nên $\text{TP} + \text{FN} = 5$.
- Sắp xếp tất cả các bounding box dự đoán theo **Confidence giảm dần** (`P1 → P6 → P2 → P3 → P4 → P5`).
- Mỗi $P_i$ ghép với $G_j$ cùng ảnh có IoU cao nhất: là **TP** nếu $\text{IoU} \ge 0.50$ và $G_j$ chưa được chọn trước đó; ngược lại là **FP**.
- Tính $\text{Precision} = \frac{\text{TP}}{\text{TP}+\text{FP}}$ và $\text{Recall} = \frac{\text{TP}}{\text{TP}+\text{FN}} = \frac{\text{TP}}{5}$ tích lũy (**giữ nguyên phân số, không rút gọn**):

| Bouding box dự đoán (Pi) | Ảnh | Confidence | IoU cao nhất với GT | Xác định (TP, FP) | Precision | Recall |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| P1 | A | 0.95 | G1, 0.83 | TP | `1/1` | `1/5` |
| P6 | C | 0.90 | G5, 0.75 | TP | `2/2` | `2/5` |
| P2 | A | 0.88 | G2, 0.65 | TP | `3/3` | `3/5` |
| P3 | A | 0.85 | G2, 0.55 | FP *(G2 đã được chọn bởi P2)* | `3/4` | `3/5` |
| P4 | B | 0.80 | G4, 0.45 | FP *(IoU = 0.45 < 0.50)* | `3/5` | `3/5` |
| P5 | C | 0.70 | G5, 0.65 | FP *(G5 đã được chọn bởi P6)* | `3/6` | `3/5` |

> [!NOTE]
> **Lưu ý bẫy của thầy:** Đề cố tình ghi nhầm `"GT (số người thật)"` dù lớp đang xét là `"cat"` và dư ngoặc ở dòng B — bỏ qua lỗi này, chỉ xét đúng `G1..G5`. Phải sắp xếp Confidence giảm dần chung cả 3 ảnh (nên `P6` đứng thứ 2 và chiếm `G5` trước `P5`) và **không rút gọn các phân số** (`2/2`, `3/3`, `3/6`).

---

## Câu 7 (0.5 điểm)

### Đề bài

Trong bài toán phát hiện đối tượng (object detection) có nhiều cách mô tả bouding box khác nhau. Hãy cho biết cách mô tả bouding box theo các chuẩn PASCAL VOC, COCO và YOLO ?

### Lời giải (theo cách của thầy)

- **PASCAL VOC:** `[x_min, y_min, x_max, y_max]` — tọa độ góc trên-trái và góc dưới-phải của bounding box (đơn vị pixel).
- **COCO:** `[x_min, y_min, width, height]` — tọa độ góc trên-trái kèm chiều rộng và chiều cao của bounding box (đơn vị pixel).
- **YOLO:** `[x_center, y_center, width, height]` — tọa độ tâm hộp kèm chiều rộng và chiều cao, tất cả **đều được chuẩn hóa theo kích thước ảnh** về đoạn $[0, 1]$.

> [!NOTE]
> **Lưu ý buổi ôn tập (`giaide1.md` `[16:31]`):** Lớp đã thống nhất với thầy bỏ câu chuẩn mô tả bounding box trong kỳ thi sắp tới, nhưng vẫn ghi lại đầy đủ công thức phòng trường hợp tham khảo.

---

## Câu 8 (0.5 điểm)

### Đề bài

Cho biết độ đo PSNR để đo thông tin gì ? Giá trị của PSNR càng cao càng tốt hay càng thấp càng tốt ? Miền giá trị của PSNR là bao nhiêu và khi nào giá trị của PSNR là nhỏ nhất ?.

### Lời giải (theo cách của thầy)

Từ công thức $\text{PSNR} = 10 \cdot \log_{10}\!\left(\frac{\text{MAX}_I^2}{\text{MSE}}\right)$ (dB), với ảnh 8-bit thì $\text{MAX}_I = 255$:

- **Đo thông tin gì:** Đo chất lượng (độ giống/mức độ suy hao nhiễu) của ảnh sau xử lý/nén/tăng cường so với ảnh gốc tham chiếu, thông qua tỷ số giữa giá trị tín hiệu cực đại và sai số bình phương trung bình ($\text{MSE}$).
- **Càng cao hay càng thấp càng tốt:** **Càng cao càng tốt** ($\text{MSE}$ càng nhỏ $\Rightarrow$ chất lượng ảnh tái tạo càng gần ảnh gốc).
- **Miền giá trị:** $[0, +\infty)$ (đơn vị dB) *(khi hai ảnh giống hệt nhau hoàn toàn thì $\text{MSE} = 0 \Rightarrow \text{PSNR} \to +\infty$)*.
- **Khi nào PSNR nhỏ nhất:** Đạt giá trị nhỏ nhất bằng **$0\text{ dB}$** khi $\text{MSE} = \text{MAX}_I^2$ (sai số cực đại), tức là mọi cặp điểm ảnh tương ứng giữa hai ảnh đều lệch nhau giá trị tối đa (với ảnh xám 8-bit: mọi pixel có $|Y_i - \hat{Y}_i| = 255$, ví dụ một ảnh toàn đen `0` và ảnh kia toàn trắng `255`).

#### Câu bổ sung buổi ôn tập (`giaide1.md` `[17:03]`): Vì sao `mAP@50` luôn lớn hơn (hoặc bằng) `mAP@95`?

- `mAP@50` yêu cầu hai hộp giao nhau $\text{IoU} \ge 50\%$ là được tính **True Positive (TP)**, còn `mAP@95` yêu cầu $\text{IoU} \ge 95\%$ mới được tính **TP** (rất khắt khe, khó đạt được hơn nhiều).
- Trình bày ngắn gọn theo đúng dạng mũi tên thầy dặn:

$$\text{Ngưỡng IoU tăng } (50\% \to 95\%) \Rightarrow \text{True Positive (TP) giảm} \Rightarrow \text{AP giảm} \Rightarrow \text{mAP giảm}$$

Do đó $\text{mAP@50} \ge \text{mAP@95}$ *(thực tế thường lớn hơn hẳn)*.

---

## Phụ lục ngắn: Trọng tâm ôn tập thầy chốt thêm ở buổi cuối (`giaide1.md`)

*(Thầy chốt định hướng ra đề mới gồm **4 câu $\times$ 2.5 điểm**, trong đó giữ các phần tính toán cốt lõi và bổ sung các ý sau)*:

1. **Vì sao $\text{mAP@50} \ge \text{mAP@95}$ (`[17:03]`):**
   Ngưỡng IoU tăng ($50\% \to 95\%$) $\Rightarrow$ điều kiện để được tính đúng khắt khe hơn $\Rightarrow$ số **TP giảm** $\Rightarrow$ **AP giảm** $\Rightarrow$ **mAP giảm**.
2. **Phân biệt Parameters và FLOPs (`[05:03]`) & Tên mạng CNN (`[08:15]`):**
   - **Parameters:** Số lượng tham số cần học $\Rightarrow$ phản ánh độ phức tạp của mô hình khi **huấn luyện**.
   - **FLOPs:** Số phép tính dấu phẩy động $\Rightarrow$ phản ánh chi phí tính toán của mô hình khi **sử dụng (suy luận)**.
   - **Tên mạng (`LeNet-5`, `VGG16`):** Con số đi kèm chỉ số lượng layer có tham số cần phải học (không tính Pooling/Flatten/Dropout).
3. **Mạng học sâu & Độ đo vector (`[18:40]`):**
   - **Sơ đồ khối CNN cơ bản:** `Input Image` $\to$ các block `[Conv + Pooling]` (học đặc trưng) $\to$ `Flatten` $\to$ `FC (Dense)` $\to$ `Output`; các mạng tiêu biểu: `LeNet-5`, `VGG16`, `ResNet`, `YOLO`, `U-Net` *(phân đoạn ảnh: downsampling + upsampling + skip connections nối tầng trước)*.
   - **Khoảng cách và tương đồng giữa hai vector $u, v \in \mathbb{R}^n$:**
     - Khoảng cách Euclidean ($L_2$): $d_2(u, v) = \sqrt{\sum_{i=1}^{n}(u_i - v_i)^2}$
     - Khoảng cách Manhattan ($L_1$): $d_1(u, v) = \sum_{i=1}^{n}|u_i - v_i|$
     - Độ tương đồng Cosine: $\cos(u, v) = \frac{u \cdot v}{\|u\|\|v\|} = \frac{\sum_{i=1}^{n} u_i v_i}{\sqrt{\sum_{i=1}^{n} u_i^2}\,\sqrt{\sum_{i=1}^{n} v_i^2}}$
