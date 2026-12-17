# Paper Figures Index (Overleaf LaTeX Ready)

Thư mục này tập hợp toàn bộ hình ảnh cho bài báo trong `../paper_scientific_draft.md`, gồm hình vẽ/biểu đồ mới tạo (bản gốc vector `.svg` + bản raster `.png` 300 DPI) và các hình kết quả có sẵn được sao chép nguyên bản từ Colab (`colab-results/`).

## 1. Danh mục hình & ánh xạ vào bản thảo

| Tệp hình (`figures/`) | Nguồn | Mục trong bản thảo | Nội dung chính | Gợi ý chèn Overleaf (`figure*`) |
| :--- | :--- | :--- | :--- | :--- |
| `fig1_darkir_edge_architecture.{svg,png}` | Tạo mới (`make_fig1_architecture.py`) | §4.1–§4.2 (Hình 1) | Kiến trúc tổng thể `DarkIR-Edge` ($C=24$, `1,924,038` tham số) và chi tiết khối `EBlock`+`FreMLP`, `DBlock` (`Di-SpAM`), `GatedSkip`. | `\includegraphics[width=\textwidth]{figures/fig1_darkir_edge_architecture.png}` |
| `fig2_experimental_protocol.{svg,png}` | Tạo mới (`make_fig2_protocol.py`) | §5.3 (Hình 2) | Lưu đồ quy trình thực nghiệm 2 giai đoạn (`v3` $\to$ `v4`), kiểm soát chống rò rỉ và quyết định theo Quy tắc 1–5. | `\includegraphics[width=\textwidth]{figures/fig2_experimental_protocol.png}` |
| `fig3_statistical_forest_ci.{svg,png}` | Tạo mới (`make_fig3_forest_ci.py` $\leftarrow$ `paired_tests*.csv`) | §5.5–§5.6 (Hình 3) | Biểu đồ rừng 95% Bootstrap CI (`2,000` lần) cho RQ1 (`DarkIR-Edge - U-Net`), RQ2 (`FreMLP`), và RQ3 (`v4 - v3`) kèm ngưỡng Quy tắc 1 (`-0.3 dB`). | `\includegraphics[width=\textwidth]{figures/fig3_statistical_forest_ci.png}` |
| `fig4_illumination_diagnostics.{svg,png}` | Tạo mới (`make_fig4_diagnostics.py` $\leftarrow$ `diagnostic_gtmean.csv`, `table_extra.csv`) | §5.7 (Hình 4) | Phân tích `Illumination Gap` (PSNR thô vs `psnr_gtmean`) và dịch chuyển độ lệch chói `lum_bias` (`v3` $\to$ `v4`) trên 4 miền. | `\includegraphics[width=\textwidth]{figures/fig4_illumination_diagnostics.png}` |
| `fig5_efficiency_tradeoff.{svg,png}` | Tạo mới (`make_fig5_efficiency.py` $\leftarrow$ `efficiency.csv`, `table_main.csv`) | §5.8 (Hình 5) | Nghịch lý `GFLOPs` vs độ trễ thực tế trên NVIDIA L4 (FP32/FP16) và biên đánh đổi `LPIPS`–độ trễ (`v3` $\to$ `v4`). | `\includegraphics[width=\textwidth]{figures/fig5_efficiency_tradeoff.png}` |
| `fig_qualitative_v3.png` | Sao chép nguyên bản (`llie_project_v3/.../qualitative_with_darkir_m.png`) | §5.9 (Hình 6) | So sánh định tính Giai đoạn I (`v3`) và `DarkIR-m` trên 4 mẫu đại diện (`lolv2`, `huawei`, `nikon`, `blur`). | `\includegraphics[width=\textwidth]{figures/fig_qualitative_v3.png}` |
| `fig_qualitative_v4.png` | Sao chép nguyên bản (`llie_project_v4/.../qualitative_with_darkir_m.png`) | §5.9 (Hình 7) | So sánh định tính Giai đoạn II (`v4`) và `DarkIR-m` trên cùng 4 mẫu đại diện. | `\includegraphics[width=\textwidth]{figures/fig_qualitative_v4.png}` |
| `fig_curves_v3.png` | Sao chép nguyên bản (`llie_project_v3/.../curves.png`) | Phụ lục / tham khảo | Đường cong Training Loss & Validation PSNR EMA (`v3`, 70 epochs). *(Khuyến nghị dùng cỡ 1 cột `\columnwidth`)* | `\includegraphics[width=\columnwidth]{figures/fig_curves_v3.png}` |
| `fig_curves_v4.png` | Sao chép nguyên bản (`presentation/slide/assets/curves_v4.png`) | Phụ lục / tham khảo | Đường cong Training Loss & Validation PSNR EMA (`v4`, 70 epochs). *(Khuyến nghị dùng cỡ 1 cột `\columnwidth`)* | `\includegraphics[width=\columnwidth]{figures/fig_curves_v4.png}` |

## 2. Tái tạo toàn bộ hình mới (SVG + PNG 300 DPI)

Chạy từ thư mục gốc của dự án bằng môi trường ảo `.venv` (`uv`):

```powershell
uv run python presentation/paper-report/scripts/run_all.py
```
