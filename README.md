# Tăng Cường Chất Lượng Ảnh Trong Điều Kiện Thiếu Sáng Bằng Mạng Nơ-Ron Tích Chập

> **An Empirical Evaluation of a Compact Spatial–Frequency Network and a Lightweight U-Net for Multi-Domain Low-Light Image Enhancement**

- **Học phần:** Xử Lý Ảnh và Thị Giác Máy Tính (CS2203) — Khoa Khoa học Máy tính, Trường Đại học Công nghệ Thông tin, ĐHQG-HCM (UIT)
- **Học viên thực hiện:** Phạm Văn Tiến — **MSHV:** `26848223` (`26848223@grad.uit.edu.vn`)
- **Mức độ hoàn thành:** 100%

---

## 1. Tổng Quan Đề Tài

Đề tài thực hiện đánh giá thực nghiệm có kiểm soát ở ngân sách nhẹ ($\le 2.0\text{M}$ tham số) với **một bộ trọng số duy nhất** cho bài toán tăng cường ảnh thiếu sáng đa miền cảm biến (kết hợp nhiễu hạt và mờ chuyển động):

- **Ba mô hình đối chứng chính:**
  - `DarkIR-Edge` ($C=24$, **1,924,038** tham số): khung `DarkIR` + kênh tiên nghiệm `Max-RGB` + cổng `GatedSkip`.
  - `DarkIR-Edge (no-FFT)` (**1,495,422** tham số): biến thể cắt bỏ nhánh tần số `FreMLP` ($-22.3\%$ tham số).
  - `Standard U-Net` ($C_{\text{base}}=32$, **1,928,483** tham số): mốc tích chập đặc cùng độ sâu 3 tầng.
- **Đối chuẩn mở rộng:** 4 phương pháp cổ điển (`Input`, `CLAHE`, `MSRCR`, `Gamma 2.2`) và mốc tham chiếu `DarkIR-m` (CVPR 2025, 3.322M tham số, huấn luyện chuyên biệt trên `LOL-Blur`).
- **Quy trình 2 giai đoạn (cố định 70 epochs, tắt Early Stopping, đánh giá EMA `final.pt` trên cùng tập Val 150 ảnh & Test 190 ảnh, 2 seeds `{42, 123}`):**
  - **Giai đoạn I (`v3`):** 1,600 cặp huấn luyện trên 3 miền (`lolv2`, `huawei`, `blur`), 28,000 bước (`nikon` là `zero-shot`).
  - **Giai đoạn II (`v4`):** Mở rộng $4.24\times$ lên 6,777 cặp trên 5 miền (`lolv2`, `huawei`, `blur`, `nikon`, `lolv2syn`), lấy mẫu hạn ngạch `QuotaSampler` 4,800 mẫu/epoch, 42,000 bước (`nikon` chuyển sang `in-domain`).

<p align="center">
  <img src="presentation/paper-report/figures/fig1_darkir_edge_architecture.png" alt="DarkIR-Edge Architecture" width="95%">
</p>

---

## 2. Kết Quả Thực Nghiệm Chính

### Bảng đối chuẩn trên tập kiểm thử 190 ảnh (`final.pt` EMA, Epoch 70)

| Phương pháp / Kiến trúc | Tham số | `blur` (40) | `huawei` (30) | `lolv2` (100) | `nikon` (20) | **PSNR Pooled ↑** | **SSIM Pooled ↑** | **LPIPS Pooled ↓** | **Latency FP32 (L4)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Input` (Low-Light) | -- | 10.549 | 9.062 | 9.718 | 9.303 | 9.746 | 0.217 | 0.554 | -- |
| `CLAHE` | -- | 12.899 | 10.392 | 11.537 | 11.040 | 11.590 | 0.405 | 0.466 | -- |
| `MSRCR` (Retinex) | -- | 12.195 | 11.441 | 12.032 | 13.446 | 12.122 | 0.410 | 0.471 | -- |
| `Gamma 2.2` | -- | 18.092 | 15.078 | 17.268 | 15.416 | 16.901 | 0.595 | 0.356 | -- |
| **GĐ I (`v3`) — `DarkIR-Edge (no-FFT)`** | 1.495M | 23.470 | **20.848** | 20.840 | 17.117 | 21.003 | 0.732 | 0.350 | 27.31 ms (36.6 FPS) |
| **GĐ I (`v3`) — `DarkIR-Edge (ours)`** | 1.924M | 23.568 | 20.664 | 21.072 | 16.955 | 21.100 | 0.733 | 0.341 | 31.71 ms (31.5 FPS) |
| **GĐ I (`v3`) — `Standard U-Net`** | 1.928M | **23.803** | 20.512 | **21.391** | **17.147** | **21.313** | **0.747** | **0.279** | **13.23 ms (75.6 FPS)** |
| **GĐ II (`v4`) — `DarkIR-Edge (no-FFT)`** | 1.495M | 23.717 | 20.658 | **20.975** | **17.132** | **21.098** | 0.743 | 0.303 | 27.79 ms (36.0 FPS) |
| **GĐ II (`v4`) — `DarkIR-Edge (ours)`** | 1.924M | 23.537 | **20.968** | 20.740 | 16.961 | 20.967 | 0.743 | 0.307 | 32.29 ms (31.0 FPS) |
| **GĐ II (`v4`) — `Standard U-Net`** | 1.928M | **24.009** | 20.517 | 20.861 | 16.686 | 21.030 | **0.745** | **0.277** | **13.37 ms (74.8 FPS)** |
| *Tham chiếu: `DarkIR-m` (CVPR'25)* | *3.322M* | *27.366* | *18.627* | *20.010* | *16.425* | *20.963* | *0.728* | *0.233* | -- |

### Bốn phát hiện cốt lõi (Kiểm định ghép cặp Bootstrap 95% CI, paired *t*-test, Wilcoxon)

1. **Vượt trội phương pháp cổ điển:** Cả 3 mạng CNN vượt `Gamma 2.2` từ **+4.07 đến +4.41 dB** PSNR và vượt `CLAHE`/`MSRCR` trên **+8.8 dB**.
2. **RQ1 (`DarkIR-Edge` vs `Standard U-Net`):** Tương đương thống kê về PSNR gộp ở cả `v3` ($\Delta = -0.214$ dB, 95% CI $[-0.530, +0.132]$) và `v4` ($\Delta = -0.063$ dB, CI $[-0.360, +0.229]$). `Standard U-Net` đạt LPIPS thấp hơn (`0.277` vs `0.307`) và nhanh hơn **2.40×–2.42×** trên GPU L4; ngược lại `DarkIR-Edge` ổn định giữa các seeds hơn và giảm sai số vùng tối sâu (`dark10_mae`) trên LSRW.
3. **RQ2 (Cắt bỏ `FreMLP`):** Không phát hiện lợi ích PSNR đo được ở quy mô $C=24$ (`v3`: $+0.096$ dB; `v4`: $-0.131$ dB). Bỏ `FreMLP` tiết kiệm **22.3%** tham số và giảm ~14% độ trễ FP32.
4. **RQ3 (Mở rộng đa miền `v4` vs `v3`):** Mở rộng lên 6,777 cặp gặp bão hòa dung lượng khử mờ và xung đột độ sáng đa cảm biến (`Illumination Gap`, `lum_bias`). Cả 3 mô hình không đạt Quy tắc bảo vệ 1 ($\text{CI}_{\text{lo}} < -0.3$ dB trên `lolv2 + huawei`), nên giữ trọng số **`v3`** cho Demo theo Quy tắc 5 đăng ký trước.

<p align="center">
  <img src="presentation/paper-report/figures/fig_qualitative_v3.png" alt="Qualitative Results v3" width="95%">
</p>

---

## 3. Danh Mục Tài Liệu & Sản Phẩm Chính

### 3.1. Bài báo khoa học (Paper — định dạng CVPR)

| Tài liệu | Đường dẫn | Mô tả |
| :--- | :--- | :--- |
| **Báo cáo PDF (Tiếng Việt)** | [`presentation/paper-report/main.pdf`](presentation/paper-report/main.pdf) | Bản nộp chính thức tiếng Việt (13 trang, chuẩn CVPR) |
| **Báo cáo PDF (Tiếng Anh)** | [`presentation/paper-report/main_en.pdf`](presentation/paper-report/main_en.pdf) | Bản dịch khoa học tiếng Anh (13 trang, chuẩn CVPR) |
| **Mã nguồn LaTeX & BibTeX** | [`main.tex`](presentation/paper-report/main.tex) · [`main_en.tex`](presentation/paper-report/main_en.tex) · [`main.bib`](presentation/paper-report/main.bib) | Mã nguồn XeTeX/Tectonic và 15 tài liệu tham khảo |
| **Bản thảo Markdown** | [`presentation/paper-report/paper_scientific_draft.md`](presentation/paper-report/paper_scientific_draft.md) | Bản nháp đầy đủ dạng Markdown 1 cột |
| **Hình vẽ & Biểu đồ khoa học** | [`presentation/paper-report/figures/`](presentation/paper-report/figures/) | Toàn bộ 7 hình chính (PNG/SVG) và script tạo hình trong [`scripts/`](presentation/paper-report/scripts/) |

### 3.2. Slide thuyết trình & Demo

| Tài liệu | Đường dẫn | Mô tả |
| :--- | :--- | :--- |
| **Slide báo cáo (PDF / PPTX)** | [`presentation/slide/slides.pdf`](presentation/slide/slides.pdf) · [`slides.pptx`](presentation/slide/slides.pptx) | Bản slide trình bày đồ án |
| **Slide HTML tương tác** | [`presentation/slide/index.html`](presentation/slide/index.html) | Mã nguồn HTML/CSS/JS của bộ slide |
| **Kịch bản & Giải thích độ đo** | [`kich_ban_thuyet_trinh.pdf`](presentation/slide/kich_ban_thuyet_trinh.pdf) · [`giai_thich_do_do_va_thong_ke.pdf`](presentation/slide/giai_thich_do_do_va_thong_ke.pdf) | Kịch bản trình bày và tài liệu giải thích chỉ số thống kê |
| **Ứng dụng Demo offline** | [`presentation/demo/app.py`](presentation/demo/app.py) | Demo trực quan so sánh mô hình (kèm ảnh mẫu preset tách biệt bằng SHA-256) |

### 3.3. Kế hoạch & Báo cáo kết quả thực nghiệm (`v3` & `v4`)

| Tài liệu | Đường dẫn | Mô tả |
| :--- | :--- | :--- |
| **Kế hoạch thực nghiệm `v3`** | [`presentation/report/ke_hoach_v3.md`](presentation/report/ke_hoach_v3.md) | Thiết kế đối chứng công bằng 3 mô hình trên 1,600 cặp (3 miền) |
| **Kế hoạch thực nghiệm `v4`** | [`presentation/report/ke_hoach_v4.md`](presentation/report/ke_hoach_v4.md) | Kế hoạch mở rộng 5 miền & khóa 6 quy tắc kiểm định trước thực nghiệm |
| **Kế hoạch dữ liệu `v4`** | [`presentation/report/ke_hoach_v4_du_lieu.md`](presentation/report/ke_hoach_v4_du_lieu.md) | Chi tiết `QuotaSampler`, cách ly `LOL-Blur` & vùng đệm `LSRW-Huawei` |
| **Kế hoạch Notebook `v4`** | [`presentation/report/ke_hoach_v4_notebook.md`](presentation/report/ke_hoach_v4_notebook.md) | Cấu trúc cell và luồng chạy huấn luyện/đánh giá `v4` trên Colab |
| **Báo cáo kết quả `v3`** | [`presentation/report/Bao_Cao_Ket_Qua_v3_LLIE_DarkIR_Edge.md`](presentation/report/Bao_Cao_Ket_Qua_v3_LLIE_DarkIR_Edge.md) | Tổng hợp đầy đủ kết quả định lượng, thống kê và trực quan Giai đoạn I |
| **Báo cáo kết quả `v4`** | [`presentation/report/Bao_Cao_Ket_Qua_v4_LLIE_DarkIR_Edge.md`](presentation/report/Bao_Cao_Ket_Qua_v4_LLIE_DarkIR_Edge.md) | Tổng hợp kết quả Giai đoạn II, kiểm định `v4 - v3` và chẩn đoán cơ chế |

### 3.4. Notebook Colab & Dữ liệu kết quả thực nghiệm

| Tài liệu | Đường dẫn | Mô tả |
| :--- | :--- | :--- |
| **Notebook Colab `v3`** | [`colab-results/LLIE_DarkIR_Edge_Colab_v3.ipynb`](colab-results/LLIE_DarkIR_Edge_Colab_v3.ipynb) | Mã nguồn huấn luyện & kiểm định 6 lượt chạy `v3` (NVIDIA L4) |
| **Notebook Colab `v4`** | [`colab-results/LLIE_DarkIR_Edge_Colab_v4.ipynb`](colab-results/LLIE_DarkIR_Edge_Colab_v4.ipynb) | Mã nguồn huấn luyện & kiểm định 6 lượt chạy `v4` (`QuotaSampler`, NVIDIA L4) |
| **Kết quả thực tế `v3`** | [`colab-results/llie_project_v3-20261102/`](colab-results/llie_project_v3-20261102/) | Tệp CSV kết quả từng ảnh, kiểm định thống kê và hình xuất từ Colab `v3` |
| **Kết quả thực tế `v4`** | [`colab-results/llie_project_v4-20261104/`](colab-results/llie_project_v4-20261104/) | Tệp CSV kết quả từng ảnh, chẩn đoán `gt-mean` và hình xuất từ Colab `v4` |

---

## 4. Cấu Trúc Thư Mục Chính

```text
low-light-image-enhancement-cnn/
├── presentation/
│   ├── paper-report/           # Bài báo chuẩn CVPR (main.pdf, main_en.pdf, LaTeX, figures, scripts)
│   ├── slide/                  # Slide thuyết trình (slides.pdf, slides.pptx, HTML) & kịch bản
│   ├── report/                 # Kế hoạch thực nghiệm (ke_hoach_v3/v4) & Báo cáo kết quả v3/v4
│   └── demo/                   # Ứng dụng Demo offline (app.py, models, presets)
├── colab-results/
│   ├── LLIE_DarkIR_Edge_Colab_v3.ipynb
│   ├── LLIE_DarkIR_Edge_Colab_v4.ipynb
│   ├── llie_project_v3-20261102/   # Kết quả xuất từ Colab giai đoạn v3
│   └── llie_project_v4-20261104/   # Kết quả xuất từ Colab giai đoạn v4
├── LICENSE
└── README.md
```

> **Lưu ý về dữ liệu và trọng số:** Các bộ dữ liệu gốc (`LOL-v2`, `LSRW-Huawei`, `LSRW-Nikon`, `LOL-Blur`) đều là bộ dữ liệu học thuật công khai và không tải trực tiếp lên GitHub do dung lượng lớn. Các tệp trọng số mô hình (`.pt`) được cung cấp theo yêu cầu học thuật.

---

## 5. Tài Liệu Tham Khảo Chính

1. **Feijoo et al. (CVPR 2025).** *DarkIR: Robust Low-Light Image Restoration.*
2. **Yan et al. (CVPR 2025).** *HVI: A New Color Space for Low-light Image Enhancement.*
3. **Sharif et al. (CVPRW 2024).** *Learning Optimized Low-Light Image Enhancement for Edge Vision Tasks.*
4. **Liu et al. (CVPRW 2024).** *NTIRE 2024 Challenge on Low Light Image Enhancement: Methods and Results.*
5. **Zhou et al. (ECCV 2022).** *LEDNet: Joint Low-Light Enhancement and Deblurring in the Dark.*
6. **Ronneberger et al. (MICCAI 2015).** *U-Net: Convolutional Networks for Biomedical Image Segmentation.*

Xem danh sách đầy đủ 15 tài liệu tham khảo tại [`presentation/paper-report/main.bib`](presentation/paper-report/main.bib).

---

## Giấy Phép

Dự án được phát hành theo giấy phép **Apache License 2.0** — xem chi tiết tại [`LICENSE`](LICENSE).
