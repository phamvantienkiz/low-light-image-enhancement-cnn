# An Empirical Evaluation of a Compact Spatial–Frequency Network and a Lightweight U-Net for Multi-Domain Low-Light Image Enhancement

**Đánh Giá Thực Nghiệm Kiến Trúc Lai Không Gian – Tần Số Thu Gọn và Mạng U-Net Nhẹ Cho Bài Toán Tăng Cường Ảnh Thiếu Sáng Đa Miền**

**Phạm Văn Tiến** — MSHV: `26848223` — Email: `26848223@ms.uit.edu.vn`  
Khoa Khoa học Máy tính, Trường Đại học Công nghệ Thông tin, ĐHQG-HCM (UIT), Việt Nam  
Môn học: Xử lý ảnh và Thị giác máy tính (CS2203) — Khóa 2026

---

## Tóm Tắt (Abstract)

Phục hồi ảnh thiếu sáng kèm mờ chuyển động là bài toán nghịch đảo bất định. Kiến trúc lai `DarkIR` hoạt động tốt ở quy mô `3.32M` tham số nhưng chưa được đối chứng ở ngưỡng nhẹ ($\le 2.0\text{M}$) trên đa miền cảm biến. Bài báo đánh giá `DarkIR-Edge` ($C=24$, `1.924M` tham số) — gồm khung `DarkIR`, kênh tiên nghiệm `Max-RGB` và cổng `GatedSkip` — với `Standard U-Net` (`1.928M`) và bản cắt bỏ `DarkIR-Edge (no-FFT)` (`1.495M`). Thực nghiệm chạy hai giai đoạn trên cùng tập val (`150` ảnh) và test (`190` ảnh): `v3` (`1,600` cặp, 3 miền, `28,000` bước) và `v4` (`6,777` cặp, 5 miền, `QuotaSampler`, `42,000` bước). Kiểm định ghép cặp đăng ký trước (Bootstrap 95% CI, paired $t$-test, Wilcoxon qua 2 seeds) cho bốn kết quả: (1) Ba mạng CNN vượt `Gamma 2.2` từ `+4.07` đến `+4.41 dB` PSNR. (2) `DarkIR-Edge` và `Standard U-Net` tương đương PSNR ở `v3` ($\Delta = -0.214\text{ dB}$) và `v4` ($\Delta = -0.063\text{ dB}$). `Standard U-Net` đạt LPIPS thấp hơn (`0.277` vs `0.307`) và suy luận FP32 trên L4 nhanh hơn `2.40×–2.42×`, còn `DarkIR-Edge` ổn định seeds hơn và giảm sai số vùng tối LSRW. (3) Bỏ `FreMLP` không gây giảm PSNR đo được (`+0.096 dB` ở `v3`, `-0.131 dB` ở `v4`) và tiết kiệm `22.3%` tham số. (4) Mở rộng `v4` gây bão hòa khử mờ và dịch chuyển độ sáng đa miền; cả 3 mô hình không đạt Quy tắc 1 nên giữ trọng số `v3` theo Quy tắc 5.

**Từ khóa (Keywords):** Low-Light Image Enhancement, Lightweight Convolutional Neural Networks, DarkIR, U-Net, Frequency-Domain Learning, Multi-Domain Generalization.

---

## 1. Giới Thiệu (Introduction)

Ảnh chụp trong điều kiện ánh sáng yếu chịu suy giảm tín hiệu do mật độ photon tới cảm biến thấp [1, 2, 3]. Tăng ISO hoặc kéo dài thời gian phơi sáng để bù độ sáng làm phát sinh đồng thời dải động hẹp, nhiễu hạt cảm biến, lệch màu phi tuyến và mờ nhòe chuyển động [1, 2, 3]. Khôi phục độ sáng, cấu trúc bề mặt và biên cạnh từ một ảnh thiếu sáng đơn lẻ là bài toán nền tảng cho nhiếp ảnh tính toán và các tác vụ thị giác máy tính ở môi trường thiếu sáng [3, 4].

Các kiến trúc Transformer và mạng phục hồi đa giai đoạn đạt điểm số cao trên nhiều tập chuẩn, nhưng chi phí tính toán bậc hai theo độ phân giải và dung lượng tham số lớn gây cản trở khi triển khai trên phần cứng giới hạn tài nguyên [3, 4]. Feijoo et al. [1] đề xuất `DarkIR` (CVPR 2025), kết hợp khối biến đổi Fourier hai chiều `FreMLP` tại bộ mã hóa để xử lý độ sáng toàn cục và tích chập chiều sâu giãn nở đa tỉ lệ `Di-SpAM` tại bộ giải mã để mở rộng trường tiếp nhận khử mờ. Trong các hướng bổ trợ cho mạng nhẹ, Yan et al. [5] phân tích tách biệt cường độ – sắc độ bằng không gian HVI (`HVI-CIDNet`), còn Sharif et al. [4] dùng cổng kết nối tắt dư (`Edge-LLIE`) để điều biến đặc trưng tầng nông.

Trong công trình gốc [1], `DarkIR-m` có `3.31M` tham số công bố (`3,321,638` tham số đo trên checkpoint PyTorch) và được huấn luyện riêng biệt theo từng tập dữ liệu. Khi đặt bài toán dưới ràng buộc ngân sách $\le 2.0\text{M}$ tham số và dùng một bộ trọng số duy nhất cho nhiều miền cảm biến (DSLR tĩnh, điện thoại thông minh, ảnh thiếu sáng kèm mờ chuyển động), nghiên cứu này khảo sát ba câu hỏi thực nghiệm:

- **RQ1 (Đối sánh kiến trúc cùng ngân sách):** Khi cố định ngân sách tham số ($\approx 1.92\text{M}–1.93\text{M}$), hàm mất mát và lịch trình huấn luyện, liệu `DarkIR-Edge` có đạt PSNR, SSIM và LPIPS cao hơn `Standard U-Net` [6] hay không?
- **RQ2 (Đóng góp của nhánh tần số `FreMLP`):** Ở quy mô $C=24$ và kích thước mẫu cắt $256 \times 256$, nhánh `FreMLP` đóng góp bao nhiêu vào chất lượng khôi phục khi đối sánh trực tiếp với biến thể cắt bỏ `DarkIR-Edge (no-FFT)`?
- **RQ3 (Mở rộng dữ liệu đa miền):** Khi mở rộng kho huấn luyện từ `1,600` cặp ảnh (3 miền) lên `6,777` cặp ảnh (5 miền) cùng bộ lấy mẫu hạn ngạch cố định, mạng CNN nhẹ không điều kiện hóa theo miền phản ứng ra sao? Liệu mô hình cải thiện khái quát hóa hay chạm ngưỡng bão hòa dung lượng và xung đột độ sáng giữa các cảm biến?

Đóng góp chính của báo cáo:
1. **Thiết kế đối sánh có kiểm soát ở ngưỡng $\le 1.93\text{M}$ tham số:** So sánh `DarkIR-Edge` (`1,924,038`), `DarkIR-Edge (no-FFT)` (`1,495,422`) và `Standard U-Net` (`1,928,483`) qua cùng quy trình 70 epochs cố định, tắt Early Stopping và đánh giá trên trọng số EMA. Các mạng này được đối chiếu cùng 4 mốc cổ điển và `DarkIR-m`.
2. **Giao thức đánh giá đa miền chống rò rỉ dữ liệu:** Thiết lập tập kiểm định `150` ảnh và tập kiểm thử `190` ảnh cố định trên 4 miền (`lolv2`, `huawei`, `blur`, `nikon`). Dữ liệu được cách ly theo chuỗi video và vùng đệm chỉ số ảnh, kèm kiểm định thống kê đăng ký trước (Bootstrap 95% CI, paired $t$-test, Wilcoxon).
3. **Báo cáo đầy đủ kết quả trung tính, kết quả âm và chẩn đoán cơ chế:** Ghi nhận sự tương đương thống kê về PSNR giữa `DarkIR-Edge` và `Standard U-Net`, kết quả âm của nhánh `FreMLP` về PSNR ở quy mô $C=24$, và nghịch lý giữa GFLOPs lý thuyết với độ trễ GPU thực tế. Nghiên cứu cũng làm rõ cơ chế xung đột độ sáng (`Illumination Gap`, `lum_bias`) khiến giai đoạn mở rộng dữ liệu `v4` không đạt Quy tắc bảo vệ 1.

---

## 2. Các Công Trình Liên Quan (Related Work)

### 2.1. Phương pháp cổ điển và mạng CNN trong tăng cường ảnh thiếu sáng
Các thuật toán truyền thống chỉnh trực tiếp phân bố cường độ sáng bằng biến đổi điểm ảnh như Hiệu chỉnh Gamma ($\gamma$-correction), cân bằng lược đồ sáng cục bộ giới hạn độ tương phản `CLAHE` [7], hoặc phân tách phản xạ – chiếu sáng theo lý thuyết Retinex [8] như `MSRCR` [9]. Chi phí tính toán của nhóm này thấp, nhưng thiếu ngữ cảnh không gian để xử lý mờ chuyển động và dễ khuếch đại nhiễu hạt ở vùng tối.

Sự ra đời của các tập ảnh ghép cặp thực tế gồm `LOL` (v1) [10], `LOL-v2` [11], `LSRW` [12] và `LOL-Blur` [2] thúc đẩy các mô hình học sâu đầu-cuối. Kiến trúc `U-Net` [6] giữ vai trò xương sống phổ biến nhờ kết nối tắt hợp nhất đặc trưng ngữ nghĩa tầng sâu với chi tiết biên cạnh tầng nông. Tổng kết cuộc thi NTIRE 2024 [3] ghi nhận bài toán cân bằng giữa dung lượng nhẹ, độ trung thực cấu trúc (PSNR, SSIM) và chất lượng cảm nhận (LPIPS) trên đa điều kiện chiếu sáng vẫn còn bỏ ngỏ. `Edge-LLIE` [4] bổ sung cơ chế cổng điều biến dư trên các đường kết nối tắt của mạng dạng U-Net nhằm tiết chế nhiễu cảm biến từ tầng mã hóa nông.

### 2.2. Biểu diễn màu sắc và hàm mất mát bảo toàn sắc độ
Khuếch đại trực tiếp trong không gian sRGB dễ gây lệch màu do gắn kết chặt giữa độ sáng và sắc độ [5]. Yan et al. [5] (`HVI-CIDNet`, CVPR 2025) chỉ ra rằng tách cường độ theo $V = \max(R, G, B)$ trong không gian HSV giải phóng độ sáng nhưng tạo điểm gián đoạn ở vùng màu đỏ và nhiễu vùng tối sâu. Thay cho biến đổi lượng giác sang không gian HVI với mạng hai nhánh, một mạng CNN một nhánh có thể đưa trực tiếp kênh độ rọi cực đại $I_{\max} = \max(R, G, B)$ vào đầu vào như một bản đồ tiên nghiệm hình học. Phép ghép kênh này kết hợp cùng hàm mất mát góc màu Cosine có mặt nạ loại các điểm ảnh tối sâu để tránh bùng phát đạo hàm.

### 2.3. Khôi phục ảnh trong miền tần số và kiến trúc DarkIR
Chụp ảnh đêm cầm tay thường tạo ra suy giảm chiếu sáng toàn cục đi kèm mờ nhòe cục bộ [1, 2]. `LEDNet` [2] đặt nền móng cho tác vụ kép tăng sáng và khử mờ trên bộ `LOL-Blur`. `DarkIR` [1] tận dụng tính chất của biến đổi Fourier rời rạc 2D: năng lượng độ sáng và tương phản toàn cục tập trung ở biên độ phổ, còn cấu trúc biên nằm ở pha phổ. Mô hình dùng khối `FreMLP` điều biến biên độ phổ ở bộ mã hóa và khối `Di-SpAM` với các nhánh tích chập chiều sâu giãn nở song song ở bộ giải mã. Việc thu nhỏ `DarkIR` về ngưỡng $\le 2.0\text{M}$ tham số và kiểm định độc lập đóng góp của `FreMLP` trên dữ liệu đa cảm biến chưa được thực hiện trong công trình gốc.

---

## 3. Phát Biểu Bài Toán (Problem Formulation)

Quá trình suy thoái từ ảnh chuẩn đủ sáng sắc nét $\mathbf{x} \in [0, 1]^{3 \times H \times W}$ sang ảnh quan sát $\mathbf{y} \in [0, 1]^{3 \times H \times W}$ được mô hình hóa theo [1]:
$$\mathbf{y} = \gamma(\mathbf{x} \otimes \mathbf{k}) + \mathbf{n} \tag{1}$$
Trong đó, $\mathbf{k}$ là nhân làm mờ chuyển động và $\otimes$ là phép tích chập 2D. Hàm $\gamma(\cdot)$ biểu diễn suy giảm chiếu sáng cùng đáp ứng phi tuyến cảm biến, còn $\mathbf{n}$ là nhiễu cộng tính.

- **Đầu vào (Input):** Ảnh sRGB thiếu sáng $I_{\text{in}} \in [0, 1]^{3 \times H \times W}$ có độ phân giải $(H, W)$ bất kỳ (khi suy luận được đệm phản xạ lên bội số của 8). Dữ liệu đầu vào đến từ nhiều cảm biến với mức thiếu sáng, nhiễu hạt và mờ chuyển động khác nhau.
- **Đầu ra (Output):** Ảnh sRGB tăng cường $\hat{I} \in \mathbb{R}^{3 \times H \times W}$ giữ nguyên kích thước $(H, W)$. Khi đánh giá, đầu ra được cắt giới hạn về $[0, 1]$ và lượng tử hóa 8-bit về $[0, 255]$ để tính độ đo.
- **Ràng buộc bài toán:** Học ánh xạ $f_\theta: I_{\text{in}} \mapsto \hat{I}$ với **một bộ trọng số duy nhất** dùng chung cho mọi miền cảm biến. Tổng số tham số phải thỏa mãn $|\theta| \le 2.0 \times 10^6$, tối thiểu hóa sai lệch so với Ground Truth $I_{\text{gt}}$ trên PSNR, SSIM [13] và LPIPS [14].

---

## 4. Phương Pháp (Method)

### 4.1. Kiến trúc `DarkIR-Edge` ($C=24$, `1,924,038` tham số)

`DarkIR-Edge` kế thừa cấu trúc phân cấp bất đối xứng 3 tầng giảm mẫu của `DarkIR` [1] với số khối mã hóa `[1, 2, 3]`, tầng đáy gồm `2` khối `EBlock` và `2` khối `DBlock`, cùng số khối giải mã `[3, 1, 1]`. Để giảm tổng tham số từ `3,321,638` của `DarkIR-m` ($C=32$) xuống dưới ngưỡng `2.0M`, độ rộng kênh cơ sở được đặt ở **$C = 24$** (số kênh qua các tầng: `24 -> 48 -> 96 -> 192`). Mô hình kết hợp kênh tiên nghiệm `Max-RGB` ở đầu vào (gợi ý từ [5, 8]), khối `SimpleGate` và `SCA` từ `NAFNet` [15], các khối `EBlock`/`FreMLP`/`DBlock` từ `DarkIR` [1], và cổng lọc `GatedSkip` từ `Edge-LLIE` [4] (Hình 1).

```mermaid
flowchart LR
    subgraph InputStage["1. Dau vao & Tien nghiem Do roi"]
        InRGB["Anh thieu sang I_in (3xHxW)"] --> Pad["Dem phan xa boi so 8"]
        Pad --> Imax["Ghep kenh I_max = max(R,G,B)"]
        Imax --> Intro["Conv 3x3 (4 -> 24)"]
    end

    subgraph EncStage["2. Bo Ma Hoa (EBlock + FreMLP)"]
        Intro --> E1["Tang 1: 1xEBlock (C=24)"]
        E1 --> D1["Conv 2x2, s=2 (24->48)"]
        D1 --> E2["Tang 2: 2xEBlock (C=48)"]
        E2 --> D2["Conv 2x2, s=2 (48->96)"]
        D2 --> E3["Tang 3: 3xEBlock (C=96)"]
        E3 --> D3["Conv 2x2, s=2 (96->192)"]
    end

    subgraph BotStage["3. Tang Day (Hp/8 x Wp/8, C=192)"]
        D3 --> MEnc["2xEBlock (C=192)"]
        MEnc --> Side["Side Conv 3x3 (192->3) -> L_side"]
        MEnc --> MDec["2xDBlock d=(1,4,9) (C=192)"]
        MDec --> BotAdd["X_bot = DBlocks(X_light) + X_light"]
    end

    subgraph DecStage["4. Bo Giai Ma (DBlock + GatedSkip)"]
        BotAdd --> U3["Conv 1x1 + PixelShuffle(2) (192->96)"]
        E3 -.->|"GatedSkip (C=96)"| U3
        U3 --> Dec3["Tang 3: 3xDBlock (C=96)"]
        Dec3 --> U2["Conv 1x1 + PixelShuffle(2) (96->48)"]
        E2 -.->|"GatedSkip (C=48)"| U2
        U2 --> Dec2["Tang 2: 1xDBlock (C=48)"]
        Dec2 --> U1["Conv 1x1 + PixelShuffle(2) (48->24)"]
        E1 -.->|"GatedSkip (C=24)"| U1
        U1 --> Dec1["Tang 1: 1xDBlock (C=24)"]
    end

    subgraph OutStage["5. Dau ra Phan du"]
        Dec1 --> End["Conv 3x3 (24->3)"]
        End --> ResAdd["Cong tat toan cuc: I_hat = (End(X) + I_pad)[:, :, :H, :W]"]
    end
```
*Hình 1: Kiến trúc `DarkIR-Edge` ($C=24$, `1,924,038` tham số).*

#### A. Đệm phản xạ và kênh tiên nghiệm `Max-RGB`
Ảnh đầu vào $I_{\text{in}} \in \mathbb{R}^{B \times 3 \times H \times W}$ được đệm phản xạ (`reflection padding`) thành $I_{\text{pad}}$ có kích thước $(H_p, W_p)$ chia hết cho 8. Bản đồ độ rọi cực đại $I_{\max}$ được tính tại từng điểm ảnh và ghép vào kênh thứ tư trước lớp tích chập mở đầu $\text{Conv}_{3\times 3}(4 \to 24)$:
$$I_{\max}(x, y) = \max_{c \in \{R, G, B\}} I_{\text{pad}, c}(x, y), \qquad X_{\text{in}} = \text{Concat}\big(I_{\text{pad}}, I_{\max}\big) \in \mathbb{R}^{B \times 4 \times H_p \times W_p} \tag{2}$$
Kênh bổ sung này tiêu tốn thêm đúng $24 \times 1 \times 3 \times 3 = 216$ tham số.

#### B. Khối mã hóa `EBlock` và nhánh tần số `FreMLP`
Mỗi `EBlock` tại độ rộng kênh $c$ gồm nhánh không gian nối tiếp nhánh tần số, dùng hai vector hệ số học được $\beta, \gamma \in \mathbb{R}^{1 \times c \times 1 \times 1}$ khởi tạo bằng $\mathbf{0}$:
1. **Nhánh không gian:** Tensor $U \in \mathbb{R}^{B \times c \times H_l \times W_l}$ đi qua `LayerNorm2d` (tính ở FP32 với $\epsilon = 10^{-6}$), $\text{DWConv}_{3\times 3}(c \to c, \text{groups}=c)$, $\text{Conv}_{1\times 1}(c \to 2c)$ và $\text{DWConv}_{3\times 3}(2c \to 2c, \text{groups}=2c)$ để tạo tensor $Z$. Sau đó, $Z$ đi qua `SimpleGate` và `SCA` kế thừa từ `NAFNet` [15], rồi chiếu về $c$ kênh qua $\text{Conv}_{1\times 1}$:
   $$\text{SimpleGate}(Z) = Z_1 \odot Z_2, \quad [Z_1, Z_2] = \text{Split}_{c}(Z) \in \mathbb{R}^{B \times c \times H_l \times W_l} \tag{3}$$
   $$\text{SCA}(S) = S \odot \text{Conv}_{1\times 1}^{(c \to c)}\big(\text{AdaptiveAvgPool2d}_1(S)\big) \tag{4}$$
   $$Y = U + \beta \odot \text{Conv}_{1\times 1}\big(\text{SCA}(\text{SimpleGate}(Z))\big) \tag{5}$$
2. **Nhánh tần số `FreMLP`:** Đặc trưng $Y$ qua lớp `LayerNorm2d` thứ hai ($\tilde{Y} = \text{LN}_2(Y)$) rồi biến đổi Fourier thực 2D (`rfft2`, `norm='backward'`). Toàn bộ tính toán cuFFT và biên độ phổ ép chạy ở **FP32** để tránh tràn số khi dùng `AMP FP16`:
   $$X_f = \mathcal{F}_{\mathbb{R}}(\tilde{Y}) \in \mathbb{C}^{B \times c \times H_l \times (\lfloor W_l/2 \rfloor + 1)}, \qquad M = \sqrt{\text{Re}(X_f)^2 + \text{Im}(X_f)^2 + \epsilon} \tag{6}$$
   với $\epsilon = 10^{-6}$. Biên độ $M$ đi qua 2 lớp tích chập $1 \times 1$ (hệ số mở rộng `expand=2`):
   $$M_{\text{out}} = \text{Conv}_{1\times 1}^{(2c \to c)}\Big(\text{LeakyReLU}_{0.1}\big(\text{Conv}_{1\times 1}^{(c \to 2c)}(M)\big)\Big) \tag{7}$$
   Phổ phức sau điều biến giữ nguyên hướng phasor $X_f / M$ trước khi biến đổi ngược `irfft2` về miền không gian và nhân điều biến với $Y$:
   $$Y_f = X_f \odot \frac{M_{\text{out}}}{M}, \qquad X_{\text{freq}} = \mathcal{F}_{\mathbb{R}}^{-1}(Y_f) \in \mathbb{R}^{B \times c \times H_l \times W_l} \tag{8}$$
   $$X_{\text{out}} = Y + \gamma \odot \big(Y \odot X_{\text{freq}}\big) \tag{9}$$

Giữa các tầng mã hóa, lớp $\text{Conv}_{2\times 2}(c \to 2c, \text{stride}=2)$ giảm độ phân giải một nửa và nhân đôi số kênh.

#### C. Tầng đáy, khối giải mã `DBlock` và cổng `GatedSkip`
- **Tầng đáy và đầu ra phụ:** Tại độ phân giải $H_p/8 \times W_p/8$ ($c = 192$), đặc trưng qua `2` khối `EBlock` tạo $X_{\text{light}}$. Nhánh phụ $\text{Conv}_{3\times 3}(192 \to 3)$ trích từ $X_{\text{light}}$ dự đoán ảnh $\hat{I}_{\text{side}}$ ở tỉ lệ $1/8$ (cắt về `[..., :H//8, :W//8]`). Nhánh chính qua `2` khối `DBlock` và cộng tắt $X_{\text{bot}} = \text{DBlocks}(X_{\text{light}}) + X_{\text{light}}$.
- **Tăng mẫu và `GatedSkip`:** Mỗi tầng giải mã tăng mẫu qua $\text{Conv}_{1\times 1}(c \to 2c, \text{bias}=\text{False})$ + `PixelShuffle(2)`. Đặc trưng kết nối tắt $S$ từ Encoder qua cổng `GatedSkip` [4] trước khi cộng vào nhánh giải mã:
  $$\text{GatedSkip}(S) = S + f_{1\times 1}(S) \odot \sigma\big(g_{1\times 1}(S)\big) \tag{10}$$
- **Khối giải mã `DBlock` (`Di-SpAM`):** Mở rộng kênh qua $\text{Conv}_{1\times 1}(c \to 2c)$, đi qua tích chập nhóm $\text{Conv}_{3\times 3}(2c \to 2c, \text{groups}=c)$ tạo $V$, sau đó cộng tổng 3 nhánh tích chập chiều sâu giãn nở song song với hệ số $d \in \{1, 4, 9\}$:
  $$Z_{\text{dec}} = \sum_{d \in \{1, 4, 9\}} \text{DWConv}_{3\times 3, \text{dilation}=d}^{(2c \to 2c)}(V) \tag{11}$$
  Tiếp theo là `SimpleGate`, `SCA`, $\text{Conv}_{1\times 1}(c \to c)$ cộng tắt với $\beta$, rồi qua khối FFN (`LayerNorm2d -> Conv1x1(c->2c) -> SimpleGate -> Conv1x1(c->c)`) với $\gamma$.
- **Đầu ra phần dư toàn cục:** Lớp $\text{Conv}_{3\times 3}(24 \to 3)$ cộng phần dư vào $I_{\text{pad}}$ và cắt về kích thước gốc $(H, W)$: $\hat{I} = (\text{Ending}(X_{\text{dec}}) + I_{\text{pad}})_{[:, :, :H, :W]}$.

### 4.2. Biến thể cắt bỏ `DarkIR-Edge (no-FFT)` (`1,495,422` tham số)
Để cô lập đóng góp của `FreMLP` (RQ2), biến thể `DarkIR-Edge (no-FFT)` giữ nguyên toàn bộ khung không gian ($C=24$, $I_{\max}$, `GatedSkip`, `DBlock` $d \in \{1, 4, 9\}$, nhánh phụ $\hat{I}_{\text{side}}$) và tắt nhánh tần số trong mọi khối `EBlock` (đặt `self.freq = None`, tức $X_{\text{out}} = Y$ ở Phương trình 9). Tổng số tham số còn **`1,495,422`**, giảm `428,616` tham số (`-22.28%`).

### 4.3. Kiến trúc đối chuẩn `Standard U-Net` (`1,928,483` tham số)
`Standard U-Net` dùng làm mốc tích chập thuần túy cùng độ sâu 3 tầng giảm mẫu ($H_p/8 \times W_p/8$) với độ rộng cơ sở $C_{\text{base}} = 32$:
- **Khối `DoubleConv`:** Hai lớp $\text{Conv}_{3\times 3}$ đặc nối tiếp, mỗi lớp theo sau bởi `GroupNorm(4, o)` và `ReLU`.
- **Phân cấp:** Encoder `3 -> 32 -> 64 -> 128` ngăn cách bởi `MaxPool2d(2×2)`; tầng đáy `128 -> 256`; Decoder dùng `ConvTranspose2d(2×2, stride=2)`, ghép kênh (`concat`) với Encoder tương ứng rồi qua `DoubleConv` giảm kênh `256 -> 128 -> 64 -> 32`.
- **Đầu ra phần dư:** Lớp $\text{Conv}_{1\times 1}(32 \to 3)$ cộng với $I_{\text{pad}}$ và cắt về $(H, W)$. Tổng số tham số là **`1,928,483`**, chênh `4,445` tham số (`+0.23%`) so với `DarkIR-Edge`.

### 4.4. Hàm mất mát đa thành phần (`CompositeLoss`)
Cả hai giai đoạn huấn luyện (`v3` và `v4`) dùng cùng một hàm mất mát 4 thành phần với trọng số cố định $w_{\text{ssim}} = 0.2$, $w_{\text{color}} = 0.1$, $w_{\text{side}} = 0.5$:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{1}(\hat{I}, I_{\text{gt}}) + 0.2\,\mathcal{L}_{\text{SSIM}}(\hat{I}, I_{\text{gt}}) + 0.1\,\mathcal{L}_{\text{color}}(\hat{I}, I_{\text{gt}}) + 0.5\,\mathcal{L}_{\text{side}}(\hat{I}_{\text{side}}, I_{\text{gt}\downarrow 8}) \tag{12}$$
- **$\mathcal{L}_1$:** Sai số $\ell_1$ trung bình trên 3 kênh RGB ở độ chính xác FP32.
- **$\mathcal{L}_{\text{SSIM}}$:** $1 - \text{SSIM}(\text{clamp}(\hat{I}, 0, 1), I_{\text{gt}})$ với cửa sổ Gaussian $11 \times 11$ ($\sigma = 1.5$) [13].
- **$\mathcal{L}_{\text{color}}$:** Sai số góc màu Cosine có mặt nạ loại các điểm ảnh quá tối nhằm tránh bùng nổ đạo hàm gần $(0,0,0)$ ($\epsilon = 10^{-6}$):
  $$\mathcal{L}_{\text{color}}(\hat{I}, I_{\text{gt}}) = 1 - \frac{\sum_{x,y} M(x,y) \cdot \frac{\hat{I}(x,y) \cdot I_{\text{gt}}(x,y)}{\|\hat{I}(x,y)\|_2 \|I_{\text{gt}}(x,y)\|_2 + 10^{-6}}}{\max\left(1, \sum_{x,y} M(x,y)\right)}, \quad M(x,y) = \mathbb{I}\!\left(\max_{c} I_{\text{gt}, c}(x,y) \ge \frac{5}{255}\right) \tag{13}$$
- **$\mathcal{L}_{\text{side}}$:** Sai số $\ell_1$ giữa $\hat{I}_{\text{side}}$ và `AvgPool2d(8, stride=8)(I_gt)`. `Standard U-Net` trả về `side = None` nên thành phần này bằng `0`.

---

## 5. Thực Nghiệm & Kết Quả (Experiments)

### 5.1. Bộ dữ liệu & Giao thức chống rò rỉ dữ liệu
Hệ thống sử dụng 5 bộ dữ liệu chuẩn công khai:
- **`lolv2` (`LOL-v2 Real`) [11]:** Ảnh tĩnh DSLR thiếu sáng thực tế (`600 × 400`).
- **`huawei` (`LSRW-Huawei`) [12]:** Ảnh tĩnh thiếu sáng từ cảm biến điện thoại Huawei.
- **`blur` (`LOL-Blur`) [2]:** Chuỗi video thiếu sáng kèm mờ chuyển động (`1120 × 640`, `60` khung hình/chuỗi).
- **`nikon` (`LSRW-Nikon`) [12]:** Ảnh tĩnh DSLR Nikon có phân phối phơi sáng khác biệt.
- **`lolv2syn` (`LOL-v2 Synthetic`) [11]:** Ảnh thiếu sáng tổng hợp (`384 × 384`).

Từ kết quả thăm dò ban đầu cho thấy dừng sớm (Early Stopping) trên một miền đơn lẻ gây sai lệch so sánh, thiết kế chính thức chia thành hai giai đoạn nối tiếp với tập Validation (`150` ảnh) và tập Test (`190` ảnh) bất biến (Bảng 1):
- **Giai đoạn I (`v3`):** Kho huấn luyện `1,600` cặp ảnh thuộc 3 miền (`639 lolv2`, `561 huawei`, `400 blur`). Hệ thống lặp `repeat = 2` mỗi epoch cho `3,200` mẫu/epoch (`400` bước/epoch ở `batch_size = 8`). Tập test `nikon` (`20` ảnh) đóng vai trò miền chưa từng thấy (`zero-shot`).
- **Giai đoạn II (`v4`):** Kho huấn luyện mở rộng gấp `4.24×` lên **`6,777` cặp ảnh** thuộc 5 miền (`639 lolv2`, `2,380 huawei`, `1,858 blur`, bổ sung `1,000 nikon` và `900 lolv2syn`). Để không làm miền nhiều ảnh lấn át miền tăng sáng gốc, bộ lấy mẫu `QuotaSampler` rút cố định **`4,800` mẫu/epoch** (`600` bước/epoch) theo hạn ngạch: `1,278 lolv2`, `1,122 huawei`, `1,600 blur`, `400 nikon`, `400 lolv2syn`. Đối với mỗi miền, `QuotaSampler` nối các hoán vị ngẫu nhiên không lặp (`torch.randperm`) cho đến khi đủ hạn ngạch rồi xáo trộn toàn cục trên `4,800` chỉ số; riêng `lolv2` (`639` ảnh) đi qua 2 lượt hoán vị trọn vẹn nên mỗi ảnh xuất hiện **đúng 2 lần** mỗi epoch. Tập `nikon` lúc này chuyển sang đánh giá nội miền (`in-domain`).

**Bảng 1: Phân bổ dữ liệu và hạn ngạch lấy mẫu huấn luyện giữa Giai đoạn I (`v3`) và Giai đoạn II (`v4`)**

| Miền dữ liệu | Kho Train GĐ I (`v3`) | Mẫu / Epoch GĐ I (`v3`) | Kho Train GĐ II (`v4`) | Mẫu / Epoch GĐ II (`v4`) | Tập Val *(Cố định)* | Tập Test *(Cố định)* | Đặc tính suy thoái & Cảm biến |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`lolv2`** [11] | 639 | 1,278 (39.9%) | 639 | 1,278 (26.6%) | 50 | 100 | Ảnh tĩnh thiếu sáng (DSLR) |
| **`huawei`** [12] | 561 | 1,122 (35.1%) | 2,380 | 1,122 (23.4%) | 50 | 30 | Ảnh tĩnh thiếu sáng (Smartphone) |
| **`blur`** [2] | 400 *(150 chuỗi)* | 800 (25.0%) | 1,858 *(150 chuỗi)* | 1,600 (33.3%) | 50 *(20 chuỗi)* | 40 *(30 chuỗi)* | Thiếu sáng + Mờ chuyển động |
| **`nikon`** [12] | 0 | 0 (0.0%) | 1,000 | 400 (8.3%) | 0 | 20 | GĐ I: Zero-shot / GĐ II: In-domain |
| **`lolv2syn`** [11] | 0 | 0 (0.0%) | 900 | 400 (8.3%) | 0 | 0 | Ảnh thiếu sáng tổng hợp |
| **TỔNG CỘNG** | **1,600 cặp** | **3,200 mẫu (400 steps)** | **6,777 cặp** | **4,800 mẫu (600 steps)** | **150 cặp** | **190 cặp** | **Val & Test bất biến 100%** |

Giao thức chống rò rỉ dữ liệu gồm bốn quy tắc:
1. **Cách ly chuỗi video trên `LOL-Blur`:** `150` chuỗi train, `20` chuỗi val và `30` chuỗi test không giao nhau từng đôi một. Khi tăng mẫu `blur` lên `1,858` cặp ở `v4` (`4.65×`), ảnh chỉ lấy trong đúng `150` chuỗi train gốc với khoảng cách khung hình tối thiểu `gap = 4` (so với `gap = 10` ở `v3`).
2. **Vùng đệm chỉ số trên `LSRW-Huawei`:** `50` ảnh val (`00951..01000.jpg`) tách khỏi train qua vùng đệm `gap = 10` ở cả hai đầu (`00941..00950.jpg` và `01001..01010.jpg` bị loại khỏi kho train).
3. **Khóa danh mục bằng SHA-256:** Script chuẩn bị dữ liệu (`prepare_llie_data_v3.py`, `prepare_llie_data_v4.py`) tính và kiểm tra khớp mã băm SHA-256 cho `val` (`150`) và `test` (`190`) trong `split_manifest.json`; notebook Colab (Cell 5) kiểm tra lại số lượng từng tập và tính tách biệt chuỗi `blur` khi nạp dữ liệu.
4. **Hạng mục ngoài phân chia đã bỏ qua (`Real-LOLBlur`):** Quy tắc đăng ký trước `v4` dự kiến đánh giá mô tả không tham chiếu (`NIQE/NRQM/MUSIQ`) trên `482` ảnh `Real-LOLBlur`, nhưng thư mục dữ liệu không có mặt trên môi trường Colab nên bước này đã bị bỏ qua tự động tại runtime.

### 5.2. Chi tiết cài đặt & Tối ưu hóa
Toàn bộ 12 lượt huấn luyện và đo hiệu năng chạy trên môi trường Google Colab (Python 3.13 (xác định từ đường dẫn thư viện `python3.13/dist-packages` trong output runtime; notebook không in số phiên bản phụ), `PyTorch 2.11.0+cu130`, `AMP FP16` với `GradScaler`, GPU **NVIDIA L4**; RAM hệ thống `53.0 GB` ở `v4`). Các thư viện chính gồm `torch`, `torch.fft`, `FlopCounterMode`, `lpips` (`net='alex'`), `skimage` (`structural_similarity`, `rgb2lab`, `deltaE_ciede2000`), `scipy.stats`, `cv2`, `huggingface_hub` và `psutil`.

- **Tăng cường dữ liệu & Nạp dữ liệu:** Mẫu huấn luyện cắt ngẫu nhiên kích thước $256 \times 256$, kèm lật ngang ($p=0.5$) và lật dọc ($p=0.5$). **Không chạy phép xoay $90^\circ$ (`rot90`).** Ở `v3`, dữ liệu nạp bộ nhớ đệm RAM (`~4.97 GB`). Ở `v4`, hệ thống dùng cơ chế lai RAM/SSD: nạp sẵn `lolv2` (`0.92 GB`), `nikon` (`3.69 GB`) và `lolv2syn` (`0.80 GB`) vào bộ nhớ đệm RAM (`5.40 GB`; RAM hệ thống sử dụng `9.91–9.94 / 53.0 GB`, `20.2%`), còn `blur` và `huawei` đọc lười từ SSD (`lazy = True`).
- **Tối ưu hóa & Hạt giống:** Early Stopping bị tắt. Mọi lượt chạy cố định `70` epochs với `AdamW` ($\beta_1=0.9, \beta_2=0.999$, `weight_decay = 1e-4`), `batch_size = 8` và cắt chuẩn gradient `1.0`. Lịch `CosineAnnealingLR` cập nhật từng bước từ $2 \times 10^{-4}$ xuống $10^{-6}$ (`28,000` bước ở `v3`; `42,000` bước ở `v4`), kèm trọng số EMA (`decay = 0.999`, warmup `min(0.999, (1+n)/(10+n))`). Mỗi kiến trúc chạy 2 hạt giống (`seed = 42` và `seed = 123`). Tại `v4`, cấu hình ban đầu ở Cell 1 để `darkir_edge_nofft_seeds = []`, nhưng Cell 18 ghi đè `RUN_NOFFT_ABLATION = True` để huấn luyện và đánh giá đủ hai hạt giống `[42, 123]`.
- **Mô hình tham chiếu `DarkIR-m`:** Trọng số `DarkIR_384.pt` tải từ `Cidaut/DarkIR` (HuggingFace) vào cấu trúc `DarkIR` gốc (`width=32`, `use_imax=False`, `use_gate=False`, loại khóa `adapter`). Phép nạp đạt `missing=0, unexpected=0` với `3,321,638` tham số đo thực tế (`1.73×` so với `DarkIR-Edge`; trong bài báo gốc [1] Bảng 8 ghi `3.31M`).

### 5.3. Độ đo & Quy tắc thống kê đăng ký trước
Đánh giá chính thức thực hiện trên trọng số EMA cuối kỳ (`final.pt`, epoch 70) bằng ba độ đo: **PSNR (dB $\uparrow$)**, **SSIM ($\uparrow$)** [13] và **LPIPS (AlexNet $\downarrow$)** [14], báo cáo cả **Pooled** (`190` ảnh) và **Macro** (trung bình 4 miền). Để chẩn đoán cơ chế, hệ thống tính thêm `psnr_gtmean` (PSNR sau khi nhân vô hướng đưa độ sáng trung bình khớp GT) và Khoảng trống độ sáng ($\text{Illumination Gap} = \text{PSNR}_{\text{gt-mean}} - \text{PSNR}$). Nhóm chỉ số phụ trên kênh Y BT.601 thang `[0, 255]` gồm `lum_bias`, `lum_abs_err`, `lum_emd`, `sharp_ratio` (tỷ số phương sai Laplacian), `CIEDE2000`, `dark10_mae` và `bright10_mae`.

Quy tắc kết luận thống kê được khóa trước khi chạy huấn luyện `v3` và `v4`:
1. Với mỗi ảnh test, điểm số lấy trung bình qua 2 hạt giống trước khi tính hiệu ghép cặp $\Delta_i = \text{PSNR}_{A,i} - \text{PSNR}_{B,i}$. Khoảng tin cậy **95% Bootstrap CI** tính bằng phương pháp phân vị (`percentile`) qua **`2,000` lần lấy mẫu lại** (`MASTER_SEED = 42`), đi kèm `paired t-test` ($p_t$) và `Wilcoxon signed-rank test` ($p_W$) hai phía ($\alpha = 0.05$).
2. Đối sánh kiến trúc (`v3` và `v4`): Chỉ kết luận một mô hình cao hơn khi 95% CI loại trừ 0. Nếu 95% CI chứa 0, kết luận bắt buộc là **tương đương về mặt thống kê**.
3. Đối chứng mở rộng `v4 - v3`:
   - **Quy tắc bảo vệ 1 (bắt buộc):** Trên tổ hợp `lolv2 + huawei` (`130` ảnh), cận dưới 95% CI của $\Delta\text{PSNR}(\text{v4}-\text{v3})$ phải đạt $\text{CI}_{\text{lo}} \ge -0.3\text{ dB}$.
   - **Quy tắc 2:** `nikon` (`20` ảnh) gắn nhãn `zero-shot` ở `v3` và `in-domain` ở `v4`, không dùng để kết luận `v4` tốt hơn `v3`.
   - **Quy tắc 3:** Miền `blur` (`40` ảnh) chỉ được công nhận cải thiện khi 95% CI loại trừ 0 theo chiều dương và đạt Quy tắc 1.
   - **Quy tắc 5 (chọn trọng số Demo):** Chọn phiên bản đạt Quy tắc 1 có PSNR trung bình trên `lolv2 + huawei` cao hơn. Nếu không đạt hoặc hòa mà `blur` không cải thiện có ý nghĩa, giữ trọng số `v3`.

### 5.4. Kết quả định lượng chính

Bảng 2 tổng hợp hiệu năng của 4 phương pháp cổ điển, 3 kiến trúc CNN nhẹ ở cả hai giai đoạn và mốc tham chiếu `DarkIR-m`.

**Bảng 2: Kết quả đối chuẩn PSNR (dB $\uparrow$), SSIM ($\uparrow$) và LPIPS (AlexNet $\downarrow$) trên tập kiểm thử 190 ảnh (`final.pt` EMA, Epoch 70)**

| Phương pháp / Kiến trúc | Tham số | `blur` (40) PSNR | `huawei` (30) PSNR | `lolv2` (100) PSNR | `nikon` (20) PSNR | **PSNR Pooled (190)** | **PSNR Macro (4 miền)** | **SSIM Pooled / Macro** | **LPIPS Pooled / Macro $\downarrow$** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ảnh đầu vào (`Input`)** | — | 10.549 | 9.062 | 9.718 | 9.303 | 9.746 | 9.658 | 0.217 / 0.225 | 0.554 / 0.557 |
| **`CLAHE`** [7] | — | 12.899 | 10.392 | 11.537 | 11.040 | 11.590 | 11.467 | 0.405 / 0.384 | 0.466 / 0.472 |
| **`MSRCR` (Retinex)** [9] | — | 12.195 | 11.441 | 12.032 | 13.446 | 12.122 | 12.279 | 0.410 / 0.401 | 0.471 / 0.450 |
| **`Gamma 2.2`** | — | 18.092 | 15.078 | 17.268 | 15.416 | 16.901 | 16.463 | 0.595 / 0.555 | 0.356 / 0.363 |
| **Giai đoạn I (`v3`)** *(1,600 cặp train, 28,000 steps; `nikon`: zero-shot)* | | | | | | | | | |
| `DarkIR-Edge (no-FFT)` | 1.495M | 23.470 ± 0.127 | **20.848 ± 0.232** | 20.840 ± 0.002 | 17.117 ± 0.289 | 21.003 ± 0.020 | 20.569 ± 0.046 | 0.732 / 0.672 | 0.350 / 0.361 |
| `DarkIR-Edge (ours)` | 1.924M | 23.568 ± 0.169 | 20.664 ± 0.052 | 21.072 ± 0.082 | 16.955 ± 0.039 | 21.100 ± 0.067 | 20.565 ± 0.040 | 0.733 / 0.672 | 0.341 / 0.357 |
| `Standard U-Net` | 1.928M | **23.803 ± 0.117** | 20.512 ± 0.183 | **21.391 ± 0.637** | **17.147 ± 0.022** | **21.313 ± 0.337** | **20.713 ± 0.170** | **0.747 / 0.678** | **0.279 / 0.307** |
| **Giai đoạn II (`v4`)** *(6,777 cặp train, `QuotaSampler`, 42,000 steps; `nikon`: in-domain)* | | | | | | | | | |
| `DarkIR-Edge (no-FFT)` | 1.495M | 23.717 ± 0.256 | 20.658 ± 0.027 | **20.975 ± 0.489** | **17.132 ± 0.006** | **21.098 ± 0.316** | **20.620 ± 0.195** | 0.743 / **0.678** | 0.303 / 0.324 |
| `DarkIR-Edge (ours)` | 1.924M | 23.537 ± 0.009 | **20.968 ± 0.195** | 20.740 ± 0.019 | 16.961 ± 0.166 | 20.967 ± 0.060 | 20.552 ± 0.098 | 0.743 / **0.678** | 0.307 / 0.331 |
| `Standard U-Net` | 1.928M | **24.009 ± 0.091** | 20.517 ± 0.275 | 20.861 ± 0.248 | 16.686 ± 0.016 | 21.030 ± 0.153 | 20.518 ± 0.104 | **0.745** / 0.674 | **0.277 / 0.305** |
| **Mô hình tham chiếu ngoài** *(Huấn luyện chuyên biệt trên LOL-Blur, không cùng ngân sách)* | | | | | | | | | |
| *`DarkIR-m` (CVPR'25 ref)* [1] | *3.322M* | *27.366* | *18.627* | *20.010* | *16.425* | *20.963* | *20.607* | *0.728 / 0.673* | *0.233 / 0.242* |

Các xu hướng chính từ Bảng 2:
- **So với phương pháp cổ điển:** Cả 3 mạng CNN đạt PSNR gộp `20.967–21.313 dB`, cao hơn `Gamma 2.2` (`16.901 dB`) từ `+4.07 dB` đến `+4.41 dB`, cao hơn `CLAHE` và `MSRCR` trên `+8.8 dB`, đồng thời tăng hơn `+0.137` SSIM.
- **Độ nhạy giữa `final.pt` và `best.pt`:** Khi đánh giá bằng checkpoint đỉnh kiểm định (`best.pt`), PSNR gộp của `no-FFT`, `DarkIR-Edge` và `Standard U-Net` lần lượt là `21.005`, `21.043` và `21.357 dB` ở `v3`; `21.030`, `20.963` và `21.084 dB` ở `v4`. Độ lệch tối đa giữa `best.pt` và `final.pt` là `0.068 dB`, cho thấy quá trình hội tụ EMA ở cuối chu kỳ Cosine Annealing ổn định.
- **Mốc `DarkIR-m`:** Được huấn luyện chuyên biệt trên `10,200` cặp ảnh của `LOL-Blur` [1, 2] với quy mô tham số gấp `1.73×`, `DarkIR-m` đạt `27.366 dB` trên `blur`. Trên 3 miền ảnh tĩnh (`lolv2`, `huawei`, `nikon`), mô hình này đạt PSNR thấp hơn cả 3 mô hình đa miền từ **`0.26 dB` đến `2.34 dB` ở `v4`** (`0.53 dB` đến `2.22 dB` ở `v3`) — cụ thể thấp hơn `0.73–2.34 dB` trên `lolv2 + huawei` và `0.26–0.72 dB` trên `nikon`.

### 5.5. RQ1 & RQ2: Kiểm định thống kê giữa các kiến trúc

Bảng 3 trình bày các phép kiểm định ghép cặp cho hai câu hỏi RQ1 (`DarkIR-Edge - Standard U-Net`) và RQ2 (`DarkIR-Edge - no-FFT`).

**Bảng 3: Kiểm định thống kê ghép cặp $\Delta\text{PSNR} = \text{PSNR}_A - \text{PSNR}_B$ trên 190 ảnh kiểm thử (Trung bình 2 seeds)**

| Cặp kiểm định $(A - B)$ | Miền ($N$) | GĐ I (`v3`): $\Delta\text{PSNR}$ | GĐ I (`v3`): 95% CI | `v3`: $p_t$ / $p_W$ (Tỷ lệ $A>B$) | GĐ II (`v4`): $\Delta\text{PSNR}$ | GĐ II (`v4`): 95% CI | `v4`: $p_t$ / $p_W$ (Tỷ lệ $A>B$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **[RQ1] `DarkIR-Edge`** | **`pooled` (190)** | **$-0.214$** | **`[-0.530, +0.132]`** | 0.222 / 0.028 (41.6%) | **$-0.063$** | **`[-0.360, +0.229]`** | 0.680 / 0.725 (50.5%) |
| **trừ `Standard U-Net`** | `blur` (40) | $-0.234$ | `[-0.697, +0.243]` | 0.343 / 0.227 (47.5%) | $-0.473$ | `[-1.029, +0.110]` | 0.119 / 0.106 (40.0%) |
| | `huawei` (30) | $+0.152$ | `[-0.435, +0.814]` | 0.644 / 0.612 (46.7%) | $+0.451$ | `[-0.026, +0.911]` | 0.083 / 0.023 (80.0%) |
| | `lolv2` (100) | $-0.320$ | `[-0.901, +0.263]` | 0.287 / 0.127 (36.0%) | $-0.121$ | `[-0.587, +0.389]` | 0.624 / 0.660 (45.0%) |
| | `nikon` (20) | $-0.191$ | `[-0.614, +0.222]` | 0.418 / 0.522 (50.0%) | $+0.275$ | `[-0.202, +0.801]` | 0.295 / 0.349 (55.0%) |
| **[RQ2] `DarkIR-Edge`** | **`pooled` (190)** | **$+0.096$** | **`[-0.122, +0.310]`** | 0.386 / 0.613 (51.1%) | **$-0.131$** | **`[-0.371, +0.105]`** | 0.290 / 0.462 (48.4%) |
| **trừ `no-FFT`** | `blur` (40) | $+0.098$ | `[-0.274, +0.528]` | 0.628 / 0.995 (55.0%) | $-0.180$ | `[-0.563, +0.265]` | 0.401 / 0.183 (37.5%) |
| | `huawei` (30) | $-0.185$ | `[-0.407, +0.074]` | 0.155 / 0.061 (33.3%) | $+0.311$ | `[+0.020, +0.623]` | 0.063 / 0.119 (66.7%) |
| | `lolv2` (100) | $+0.231$ | `[-0.133, +0.602]` | 0.222 / 0.163 (55.0%) | $-0.235$ | `[-0.672, +0.180]` | 0.267 / 0.541 (48.0%) |
| | `nikon` (20) | $-0.162$ | `[-0.433, +0.131]` | 0.272 / 0.368 (50.0%) | $-0.171$ | `[-0.395, +0.055]` | 0.148 / 0.294 (45.0%) |

- **RQ1 (`DarkIR-Edge` vs `Standard U-Net`):** Kết quả là tương đương về PSNR. Ở `v3`, hiệu số gộp là $\Delta = -0.214\text{ dB}$ với 95% CI `[-0.530, +0.132]` và $p_t = 0.222$; dù kiểm định Wilcoxon cho $p_W = 0.028$, giá trị này không vượt qua hiệu chỉnh đa kiểm định Bonferroni qua 5 miền ($\alpha = 0.01$) và mâu thuẫn với 95% CI chứa 0. Theo quy tắc đăng ký trước, hai mô hình được phân loại là tương đương thống kê. Ở `v4`, $\Delta = -0.063\text{ dB}$ (`[-0.360, +0.229]`, $p_t = 0.680$, $p_W = 0.725$, tỷ lệ thắng `50.5%`). Xét riêng từng hạt giống: ở `v3`, `Standard U-Net` đạt `21.552 dB` (`seed 42`) và `21.075 dB` (`seed 123`, lệch `0.477 dB`), đan xen với `DarkIR-Edge` (`21.147` và `21.052 dB`, lệch `0.095 dB`). Ở `v4`, điểm ở `seed 42` gần trùng nhau (`20.924` vs `20.922 dB`), còn độ lệch 2 seeds của `DarkIR-Edge` là `0.086 dB` so với `0.216 dB` của `Standard U-Net`. Về điểm số trung bình các độ đo khác (không thuộc kiểm định ghép cặp đăng ký trước), `Standard U-Net` đạt LPIPS gộp thấp hơn ở cả hai giai đoạn (`0.279` vs `0.341` ở `v3`; `0.277` vs `0.307` ở `v4`).
- **RQ2 (`DarkIR-Edge` vs `no-FFT`):** Không phát hiện lợi ích PSNR đo được ở quy mô này. Hiệu số gộp chỉ đạt `+0.096 dB` (`[-0.122, +0.310]`, $p_t = 0.386$) ở `v3` và `-0.131 dB` (`[-0.371, +0.105]`, $p_t = 0.290$) ở `v4`. Ngay cả trên miền `blur` khi dữ liệu tăng lên `1,858` cặp ở `v4`, $\Delta$ trên `blur` vẫn là `-0.180 dB` (`[-0.563, +0.265]`). Ở quy mô $C=24$ và kích thước mẫu $256 \times 256$, nhánh `FreMLP` tiêu tốn thêm `428,616` tham số không đem lại cải thiện PSNR tổng thể; ngoại lệ đơn lẻ tại `huawei` ở `v4` (`+0.311 dB`, CI `[+0.020, +0.623]`) có $p_t = 0.063$ và $p_W = 0.119$, không ổn định qua hai giai đoạn (`v3` là `-0.185 dB`).

### 5.6. RQ3: Tác động của mở rộng dữ liệu đa miền (`v4` vs `v3`)

Bảng 4 đối chiếu kiểm định xuyên giai đoạn $\Delta = \text{PSNR}_{\text{v4}} - \text{PSNR}_{\text{v3}}$ theo từng quy tắc đăng ký trước. Cần lưu ý rằng thiết kế `v4` thay đổi đồng thời cả quy mô dữ liệu (`1,600 -> 6,777`) và số bước cập nhật (`28,000 -> 42,000`, `+50%`), nên kết quả phản ánh tác động kết hợp của cả gói mở rộng này.

**Bảng 4: Kiểm định thống kê xuyên giai đoạn $\Delta\text{PSNR} = \text{PSNR}_{\text{GĐ II (v4)}} - \text{PSNR}_{\text{GĐ I (v3)}}$**

| Mô hình | Tổ hợp kiểm định | $N$ | GĐ II (`v4`) | GĐ I (`v3`) | $\Delta(\text{v4}-\text{v3})$ | 95% Bootstrap CI | $p_t$ | $p_W$ | % `v4 > v3` | Đánh giá theo Quy tắc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`DarkIR-Edge`** | **`lolv2+huawei` (QT1)** | **130** | 20.793 | 20.977 | **$-0.185$** | **`[-0.519, +0.101]`** | 0.240 | 0.723 | 53.1% | **Không đạt** ($\text{CI}_{\text{lo}} < -0.3\text{ dB}$) |
| | **`blur` (QT3)** | **40** | 23.537 | 23.568 | **$-0.032$** | **`[-0.534, +0.433]`** | 0.897 | 0.646 | 55.0% | Không cải thiện |
| | **`nikon` (QT2)** | **20** | 16.961 | 16.955 | **$+0.006$** | **`[-0.625, +0.657]`** | 0.986 | 0.869 | 50.0% | Không đổi (`zero-shot` -> `in-domain`) |
| | `lolv2` | 100 | 20.740 | 21.072 | $-0.331$ | `[-0.743, +0.027]` | 0.094 | 0.640 | 50.0% | Giảm nhẹ |
| | `huawei` | 30 | 20.968 | 20.664 | $+0.304$ | `[+0.004, +0.611]` | 0.061 | 0.080 | 63.3% | Tăng trên Huawei |
| | `pooled` | 190 | 20.967 | 21.100 | $-0.132$ | `[-0.367, +0.098]` | 0.285 | 0.675 | 53.2% | Tương đương thống kê |
| **`Standard U-Net`** | **`lolv2+huawei` (QT1)** | **130** | 20.782 | 21.188 | **$-0.407$** | **`[-0.765, -0.067]`** | **0.023** | 0.054 | 43.1% | **Không đạt** (Giảm có ý nghĩa) |
| | **`blur` (QT3)** | **40** | 24.009 | 23.803 | **$+0.207$** | **`[-0.237, +0.665]`** | 0.377 | 0.460 | 57.5% | Không có ý nghĩa thống kê |
| | **`nikon` (QT2)** | **20** | 16.686 | 17.147 | **$-0.461$** | **`[-1.319, +0.327]`** | 0.278 | 0.330 | 50.0% | Không cải thiện |
| | `lolv2` | 100 | 20.861 | 21.391 | $-0.530$ | `[-0.964, -0.106]` | **0.020** | **0.039** | 41.0% | Giảm có ý nghĩa |
| | `huawei` | 30 | 20.517 | 20.512 | $+0.005$ | `[-0.316, +0.325]` | 0.976 | 0.903 | 50.0% | Không đổi |
| | `pooled` | 190 | 21.030 | 21.313 | $-0.283$ | `[-0.545, -0.019]` | **0.042** | 0.099 | 46.8% | Giảm cận biên |
| **`DarkIR-Edge`** | **`lolv2+huawei` (QT1)** | **130** | 20.902 | 20.842 | **$+0.060$** | **`[-0.369, +0.491]`** | 0.782 | 0.830 | 50.8% | **Không đạt** ($\text{CI}_{\text{lo}} < -0.3\text{ dB}$) |
| **`(no-FFT)`** | **`blur` (QT3)** | **40** | 23.717 | 23.470 | **$+0.247$** | **`[-0.344, +0.852]`** | 0.461 | 0.637 | 52.5% | Không có ý nghĩa thống kê |
| | **`nikon` (QT2)** | **20** | 17.132 | 17.117 | **$+0.015$** | **`[-0.512, +0.637]`** | 0.961 | 0.596 | 45.0% | Không đổi |
| | `pooled` | 190 | 21.098 | 21.003 | $+0.094$ | `[-0.240, +0.417]` | 0.570 | 0.780 | 50.5% | Tương đương thống kê |

Quy tắc 1 không đạt ở cả 3 mô hình. Cận dưới 95% CI trên `lolv2 + huawei` là `-0.519 dB` (`DarkIR-Edge`), `-0.765 dB` (`Standard U-Net`) và `-0.369 dB` (`no-FFT`), đều thấp hơn ngưỡng `-0.3 dB`. Quy tắc 2 (`nikon`) không ghi nhận cải thiện khi thêm `1,000` ảnh Nikon vào kho huấn luyện. Quy tắc 3 (`blur`) không đạt ở cả 3 mô hình vì 95% CI đều chứa 0. Tuân thủ Quy tắc 5 đăng ký trước, **bộ trọng số Giai đoạn I (`v3`) được giữ làm trọng số chính thức cho Demo**. `Standard U-Net` được chọn làm mô hình mặc định nhờ PSNR tương đương `DarkIR-Edge` và tốc độ suy luận FP32 trên L4 nhanh hơn `2.40×–2.42×`.

### 5.7. Phân tích chẩn đoán độ sáng & cơ chế suy thoái

Bảng 5 tổng hợp các chỉ số chẩn đoán thăm dò (`diagnostic_gtmean.csv`, `table_extra.csv`). Các phân tích dưới đây không hiệu chỉnh đa kiểm định và dùng phương sai Laplacian như đại lượng xấp xỉ độ nét.

**Bảng 5: Phân tích `Illumination Gap`, độ lệch chói (`lum_bias`), độ nét (`sharp_ratio`) và sai số vùng tối (`dark10_mae`)**

| Miền | Mô hình | GĐ I (`v3`): PSNR $\to$ `gtmean` (`Gap`) | GĐ II (`v4`): PSNR $\to$ `gtmean` (`Gap`) | `lum_bias` `v3` $\to$ `v4` | `sharp_ratio` `v3` $\to$ `v4` | `dark10_mae` `v3` $\to$ `v4` ($\downarrow$) | `CIEDE2000` `v3` $\to$ `v4` ($\downarrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`blur`** (40) | `DarkIR-Edge` | 23.57 $\to$ 25.46 (+1.89) | 23.54 $\to$ 25.75 (+2.21) | $-0.35 \to -0.41$ | $0.181 \to 0.192$ | $11.51 \to 11.34$ | $6.35 \to 6.12$ |
| | `no-FFT` | 23.47 $\to$ 25.43 (+1.96) | 23.72 $\to$ 25.86 (+2.14) | $+1.27 \to +0.67$ | $0.177 \to 0.192$ | $12.15 \to 11.82$ | $6.36 \to 6.18$ |
| | `Standard U-Net` | 23.80 $\to$ 25.46 (+1.65) | 24.01 $\to$ 25.70 (+1.69) | $+1.49 \to +2.91$ | **$0.232 \to 0.224$** | $11.77 \to 11.69$ | **$6.29 \to 6.02$** |
| **`huawei`** (30) | `DarkIR-Edge` | 20.66 $\to$ 22.53 (+1.87) | 20.97 $\to$ 22.62 (+1.66) | $-11.60 \to -8.23$ | $0.067 \to 0.085$ | $10.55 \to \mathbf{10.46}$ | $8.68 \to \mathbf{8.42}$ |
| | `no-FFT` | 20.85 $\to$ 22.75 (+1.90) | 20.66 $\to$ 22.56 (+1.90) | $-8.83 \to -6.20$ | $0.066 \to 0.085$ | $\mathbf{10.48} \to 10.85$ | $\mathbf{8.39} \to 8.46$ |
| | `Standard U-Net` | 20.51 $\to$ 22.53 (+2.02) | 20.52 $\to$ 22.38 (+1.87) | **$-6.47 \to -4.16$** | **$0.121 \to 0.115$** | $11.44 \to 11.51$ | $8.55 \to 8.67$ |
| **`lolv2`** (100) | `DarkIR-Edge` | 21.07 $\to$ 26.37 (+5.30) | 20.74 $\to$ 26.45 (+5.71) | $+12.85 \to +14.95$ | $0.204 \to 0.281$ | $13.30 \to 13.03$ | $10.10 \to 10.60$ |
| | `no-FFT` | 20.84 $\to$ 26.36 (+5.52) | 20.98 $\to$ 26.74 (+5.77) | $+13.29 \to +16.80$ | $0.176 \to 0.288$ | $13.68 \to 13.47$ | $10.35 \to 10.66$ |
| | `Standard U-Net` | 21.39 $\to$ 27.09 (+5.70) | 20.86 $\to$ 27.01 (+6.15) | **$+12.24 \to +14.85$** | **$0.365 \to 0.396$** | **$12.14 \to 12.67$** | **$9.70 \to 10.27$** |
| **`nikon`** (20) | `DarkIR-Edge` | 16.96 $\to$ 18.49 (+1.53) | 16.96 $\to$ 18.57 (+1.61) | $-4.76 \to +2.38$ | $0.129 \to 0.184$ | $21.38 \to 23.53$ | $10.69 \to 11.03$ |
| | `no-FFT` | 17.12 $\to$ 18.61 (+1.50) | 17.13 $\to$ 18.60 (+1.47) | $+0.07 \to +1.24$ | $0.113 \to 0.204$ | $22.94 \to \mathbf{22.51}$ | $\mathbf{10.40} \to 10.71$ |
| | `Standard U-Net` | 17.15 $\to$ 18.59 (+1.44) | 16.69 $\to$ 18.22 (+1.53) | $-4.98 \to +5.93$ | **$0.240 \to 0.282$** | $\mathbf{19.87} \to 27.67$ | $10.75 \to 11.58$ |

Ba cơ chế chính được ghi nhận từ Bảng 5:
1. **Đánh đổi phân phối độ sáng đa miền:** Trên `lolv2`, chất lượng cấu trúc chuẩn hóa sáng (`psnr_gtmean`) không giảm ở `v4`: `DarkIR-Edge` tăng `26.37 -> 26.45 dB`, `no-FFT` tăng `26.36 -> 26.74 dB`, `Standard U-Net` giữ mức `27.09 -> 27.01 dB`. Ở chiều ngược lại, `Illumination Gap` nới rộng từ `5.30–5.70 dB` lên `5.71–6.15 dB`, kéo PSNR thô của `DarkIR-Edge` giảm `-0.331 dB` và `Standard U-Net` giảm `-0.530 dB`. Nguyên nhân đến từ việc tỷ trọng `lolv2` mỗi epoch giảm từ `39.9%` xuống `26.6%` và `lum_bias` dịch chuyển lên mức sáng hơn (`+12.85 -> +14.95` ở `DarkIR-Edge`, `+12.24 -> +14.85` ở `U-Net`). Chiều dịch chuyển này giúp giảm thiếu sáng trên `huawei` (`lum_bias` từ `-11.60` lên `-8.23`, tăng PSNR `huawei` `+0.304 dB` ở `DarkIR-Edge`) nhưng làm tăng sai số độ sáng trên `lolv2`.
2. **Bão hòa dung lượng khử mờ & độ sắc nét `sharp_ratio`:** Kiểm định ghép cặp trên `sharp_ratio` toàn tập kiểm thử cho thấy `Standard U-Net` giữ độ nét cao hơn `DarkIR-Edge` ở cả `v3` (`0.285` vs `0.170`, $\Delta = -0.116$, 95% CI `[-0.126, -0.105]`, $p_t < 10^{-49}$) và `v4` (`0.304` vs `0.221`, $\Delta = -0.082$, 95% CI `[-0.092, -0.072]`, $p_t < 10^{-36}$). Trên `blur`, tăng dữ liệu gấp `4.65×` trong cùng `150` chuỗi video và thêm `50%` bước huấn luyện chỉ nâng `psnr_gtmean` lên `+0.24` đến `+0.43 dB`. Chỉ số `sharp_ratio` vẫn dừng ở `0.192–0.224`.
3. **Vùng tối sâu (`dark10_mae`) trên LSRW và bất định trên `nikon`:** Trên `nikon`, thêm `1,000` ảnh huấn luyện làm `lum_bias` đổi dấu từ âm sang dương (`-4.76 -> +2.38` ở `DarkIR-Edge`; `-4.98 -> +5.93` ở `U-Net`). Dù vậy, `lum_abs_err` từng ảnh vẫn cao (`19.83–22.07`) nên PSNR không tăng. Trên 10% điểm ảnh tối nhất (`dark10_mae`) ở `v4`, `DarkIR-Edge` đạt sai số thấp hơn `Standard U-Net` ở cả `huawei` (`10.46` vs `11.51`, $\Delta = -1.045$, 95% CI `[-1.925, -0.369]`, $p_t = 0.016$) và `nikon` (`23.53` vs `27.67`, $\Delta = -4.132$, 95% CI `[-6.413, -2.087]`, $p_t = 0.0016$).

### 5.8. Hiệu năng tính toán

Bảng 6 tổng hợp tham số, GFLOPs không gian (`FlopCounterMode` tại $256 \times 256$) và tài nguyên thực thi trên GPU **NVIDIA L4**. Tốc độ suy luận tại $600 \times 400$ (`batch_size = 1`) đo qua `10` vòng làm nóng + `50` vòng đo có `cuda.synchronize()`, với Peak Inference VRAM ghi nhận ở pha `FP16`. Lưu ý `FlopCounterMode` không đếm toán tử `torch.fft.rfft2`/`irfft2`. Ở pha huấn luyện `v4`, tốc độ và Peak VRAM của `DarkIR-Edge` (`3.61 it/s`, `4,815.9 MB`) và `Standard U-Net` (`13.75 it/s`, `1,471.2 MB`) lấy từ `probe_speed` (Cell 14; Step-0 Peak VRAM tương ứng là `4,793.4 MB` và `1,448.3 MB`). Do Cell 14 bỏ qua `no-FFT`, tốc độ `no-FFT` (`~4.55 it/s`) tính từ tổng thời gian chạy `42,000 / (153.9 * 60)` (bao gồm thời gian validation mỗi 5 epochs), còn VRAM `3,263.8 MB` lấy từ `[Memory Step 0]` ở Cell 18.

**Bảng 6: Hiệu năng suy luận và tài nguyên huấn luyện trên GPU NVIDIA L4**

| Kiến trúc mô hình | Tham số chính xác | GFLOPs @ $256^2$ *(Không gian)* | Latency FP32 `v3` / `v4` (ms) | FPS FP32 `v3` / `v4` | Latency FP16 `v3` / `v4` (ms) | FPS FP16 `v3` / `v4` | Peak Inference VRAM (FP16) | Tốc độ Train `v4` (it/s) | Thời gian 1 Run (`42k` steps) | Peak Train VRAM (`batch=8`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DarkIR-Edge (C=24)`** | 1,924,038 | 8.75 *(trừ FFT)* | 31.71 / 32.29 | 31.5 / 31.0 | 26.23 / 26.63 | 38.1 / 37.5 | 236.7 MB | 3.61 it/s *(probe)* | 207.9 phút | 4,815.9 MB *(probe)* |
| **`DarkIR-Edge (no-FFT)`** | **1,495,422** | **7.50** | 27.31 / 27.79 | 36.6 / 36.0 | 21.57 / 21.98 | 46.4 / 45.5 | **220.6 MB** | ~4.55 it/s *(wall-clock)* | 153.9 phút | 3,263.8 MB *(Step 0)* |
| **`Standard U-Net (base=32)`** | 1,928,483 | 18.45 | **13.23 / 13.37** | **75.6 / 74.8** | **11.55 / 11.81** | **86.5 / 84.6** | 269.7 MB | **13.75 it/s** *(probe)* | **55.4 phút** | **1,471.2 MB** *(probe)* |

Bảng 6 cho thấy sự tách biệt giữa GFLOPs lý thuyết và độ trễ GPU thực tế:
- `DarkIR-Edge` và `no-FFT` có GFLOPs không gian thấp hơn `Standard U-Net` lần lượt `52.6%` và `59.3%` (`8.75` và `7.50` vs `18.45 GFLOPs`).
- Trên GPU NVIDIA L4, độ trễ FP32 của `DarkIR-Edge` cao gấp `2.40×–2.42×` so với `Standard U-Net` (`31.71–32.29 ms` vs `13.23–13.37 ms`). Khi huấn luyện `42,000` bước, `Standard U-Net` nhanh hơn `3.75×` (`55.4` vs `207.9` phút) và dùng ít VRAM hơn `3.27×` (`1,471.2` vs `4,815.9 MB`).
- Nguyên nhân nằm ở cấu trúc toán tử: `Standard U-Net` dùng tích chập đặc `3×3` có cường độ số học cao, phù hợp với nhân cuDNN gộp (GEMM/Winograd). Ngược lại, `DarkIR-Edge` chia nhỏ băng thông bộ nhớ qua nhiều toán tử chiều sâu (`groups = c`), 3 nhánh giãn nở song song `d in {1, 4, 9}`, `SimpleGate`, `LayerNorm2d` ép kiểu FP32 và `rfft2`/`irfft2` thoát khỏi AMP để chạy ở FP32. Loại bỏ `FreMLP` (`no-FFT`) giảm `26.0%` thời gian huấn luyện, `32.2%` VRAM huấn luyện và `~14%` độ trễ suy luận FP32.

### 5.9. Kết quả định tính

Hình 2 và Hình 3 minh họa kết quả trực quan trên 4 miền kiểm thử từ trọng số `v3` và `v4`, đặt cạnh `CLAHE`, `DarkIR-m` (CVPR'25) và `Ground Truth`.

![So sánh định tính Giai đoạn I (v3) và DarkIR-m trên 4 miền](../../colab-results/llie_project_v3-20261102/llie_project_v3/results_latest/qualitative_with_darkir_m.png)
*Hình 2: So sánh trực quan các phương pháp ở Giai đoạn I (`v3`) trên 4 mẫu đại diện thuộc `lolv2`, `huawei`, `nikon` và `blur`.*

![So sánh định tính Giai đoạn II (v4) và DarkIR-m trên 4 miền](../../colab-results/llie_project_v4-20261104/llie_project_v4/results_latest/qualitative_with_darkir_m.png)
*Hình 3: So sánh trực quan các phương pháp ở Giai đoạn II (`v4`) trên cùng 4 mẫu đại diện.*

Quan sát trên các mẫu đại diện khớp với chẩn đoán định lượng:
- Trên `lolv2` (hàng 1) và `huawei` (hàng 2), `CLAHE` giữ ảnh rất tối, còn `DarkIR-m` tái tạo cấu trúc gọn nhưng thiếu sáng rõ so với `Ground Truth` (`17.59 dB` trên `lolv2`; `16.61 dB` trên `huawei`). Cả ba mô hình đa miền khôi phục độ sáng gần với `Ground Truth` hơn.
- Trên `nikon` (hàng 3, cảnh ngược sáng qua cửa sổ), ở `v3` (`zero-shot`) cả ba mô hình đa miền đều đẩy nền cửa sổ sáng quá mức so với `Ground Truth` và `DarkIR-m` (`23.91 dB`). Khi sang `v4` (`in-domain`), `DarkIR-Edge` (`24.39 dB`) và `no-FFT` (`23.89 dB`) tái tạo sắc độ cửa sổ cân bằng hơn, trong khi `Standard U-Net` (`21.72 dB`) vẫn giữ xu hướng làm cháy sáng vùng cửa sổ.
- Trên `blur` (hàng 4), cả ba mô hình nhẹ khôi phục được độ sáng và đọc rõ chữ trên kệ (`SODA`, `Chronicle`), còn `DarkIR-m` (`26.22 dB`, SSIM `0.904`) giữ biên cạnh sắc nét hơn ở vùng chữ nhỏ.

---

## 6. Thảo Luận (Discussion)

### 6.1. Ưu điểm (Strengths)
1. **Thiết kế đối chứng công bằng ở cùng ngân sách:** Ba mô hình chia sẻ quy trình tiền xử lý, hàm mất mát và lịch trình `CosineAnnealingLR` cố định `70` epochs. Việc tắt Early Stopping và đánh giá trên `final.pt` EMA giúp loại bỏ nhiễu do khác biệt độ dài huấn luyện hoặc chọn điểm dừng trên Validation.
2. **Giao thức chống rò rỉ dữ liệu và khóa quy tắc trước thực nghiệm:** Cách ly chuỗi video `LOL-Blur`, vùng đệm chỉ số `gap=10` trên `LSRW-Huawei` và khóa danh mục `val`/`test` bằng SHA-256 giúp bảo đảm tính tách biệt của tập đánh giá. Bộ 6 quy tắc kiểm định (`v4`) khóa trước loại bỏ thiên kiến chọn mô hình sau khi xem kết quả (`HARKing`).
3. **Làm rõ hành vi thực thi phần cứng và chẩn đoán cơ chế:** Kết hợp đo `GFLOPs` với độ trễ GPU thực tế phơi bày hạn chế băng thông bộ nhớ của các khối tách kênh/FFT so với tích chập đặc `U-Net`. Tổ hợp `psnr_gtmean`, `lum_bias` và `dark10_mae` giải thích trực tiếp nguyên nhân sụt giảm PSNR thô khi trộn nhiều phân phối phơi sáng.
4. **Tính bổ trợ giữa các kiến trúc:** Thực nghiệm cung cấp căn cứ định lượng cho việc chọn mô hình theo ngữ cảnh. `Standard U-Net` phù hợp triển khai ưu tiên tốc độ trên GPU (`2.40×–2.42×` ở FP32) và LPIPS thấp; `DarkIR-Edge` ổn định hơn giữa các hạt giống và giảm sai số vùng tối sâu trên cảm biến LSRW.

### 6.2. Hạn chế và Mối đe dọa tính hợp lệ (Limitations & Threats to Validity)
1. **Số lượng hạt giống hạn chế (`n = 2` seeds):** Mỗi cấu hình chỉ chạy trên 2 hạt giống (`42` và `123`). Bootstrap 95% CI chỉ đo độ bất định lấy mẫu trên `190` ảnh dựa trên điểm trung bình 2 hạt giống, chưa phản ánh đầy đủ phương sai khởi tạo trọng số như khi chạy $\ge 5$ seeds.
2. **Đồng biến đổi dữ liệu và số bước ở Giai đoạn II:** Để giữ nguyên `2,400` mẫu/epoch cho `lolv2 + huawei`, số mẫu mỗi epoch ở `v4` tăng từ `3,200` lên `4,800`, làm tổng số bước tối ưu hóa tăng `+50%` (`28,000 -> 42,000`). Đối chứng `v4 - v3` vì vậy phản ánh tác động kết hợp của mở rộng dữ liệu và tăng bước huấn luyện, không tách riêng từng yếu tố này.
3. **So sánh cấp độ hệ thống giữa `DarkIR-Edge` và `Standard U-Net`:** Phép đối sánh `DarkIR-Edge` vs `no-FFT` cô lập đúng nhánh `FreMLP`. Ngược lại, so sánh với `Standard U-Net` là đối chiếu hai thiết kế hoàn chỉnh: hai mạng khác nhau ở kênh `I_max`, cổng `GatedSkip`, giám sát phụ `L_side`, nên tổng loss huấn luyện của họ `DarkIR-Edge` không so sánh trực tiếp với `Standard U-Net`.
4. **Cỡ mẫu miền nhỏ và tương quan nội chuỗi trên `blur`:** Tập kiểm thử `nikon` (`20` ảnh) và `huawei` (`30` ảnh) nhỏ làm khoảng tin cậy rộng. Trên `blur`, `40` ảnh kiểm thử rút từ `30` chuỗi video nên các ảnh cùng chuỗi có tương quan, có thể làm khoảng tin cậy Bootstrap hẹp hơn thực tế.
5. **Thiếu kiểm định ghép cặp cho SSIM/LPIPS và đánh giá chủ quan mù:** Các bảng kiểm định đăng ký trước (`paired_tests.csv`, `paired_tests_extra.csv`) chỉ kiểm định ghép cặp trên PSNR và 6 chỉ số chẩn đoán (`lum_abs_err`, `lum_emd`, `ciede2000`, `sharp_ratio`, `dark10_mae`, `bright10_mae`), không gồm SSIM hay LPIPS. Chỉ số `sharp_ratio` cũng chỉ là thước đo xấp xỉ cho độ nét, và nghiên cứu chưa có khảo sát đánh giá mù trên người dùng.
6. **Sai lệch vận hành và thiếu sót bản lưu cục bộ ở `v4`:** Hạng mục đánh giá không tham chiếu `Real-LOLBlur` (`482` ảnh) bị bỏ qua tự động do thiếu thư mục dữ liệu trên Colab. Trong bản lưu cục bộ tải từ Google Drive (`colab-results/llie_project_v4-20261104/`), thư mục `darkir_edge_seed42/` và 5 trên 6 tệp `history.csv` không có mặt. Dù vậy, `results_per_image.csv` và output lưu trong notebook `LLIE_DarkIR_Edge_Colab_v4.ipynb` vẫn lưu đủ kết quả cả 6 lượt chạy.
7. **Giới hạn môi trường đo hiệu năng:** Toàn bộ tốc độ và VRAM đo trên PyTorch tại GPU máy chủ NVIDIA L4, chưa phản ánh hiệu năng sau biên dịch hoặc lượng tử hóa trên thiết bị di động/nhúng; `FlopCounterMode` cũng chưa tính chi phí các phép `rfft2`/`irfft2`.

---

## 7. Kết Luận (Conclusion)

Nghiên cứu đánh giá có kiểm soát ba kiến trúc nhẹ qua hai giai đoạn dữ liệu (`1,600` và `6,777` cặp ảnh) với `70` epochs cố định: `DarkIR-Edge` (`1,924,038` tham số), `DarkIR-Edge (no-FFT)` (`1,495,422` tham số) và `Standard U-Net` (`1,928,483` tham số). Bốn kết luận chính được rút ra:
1. Cả ba kiến trúc CNN nhẹ đạt PSNR gộp cao hơn `Gamma 2.2` từ `+4.07 dB` đến `+4.41 dB` trên tập kiểm thử `190` ảnh.
2. Ở ngân sách `1.92M–1.93M` tham số, `DarkIR-Edge` và `Standard U-Net` tương đương về PSNR gộp ở cả hai giai đoạn ($\Delta = -0.214\text{ dB}$ ở `v3`; $\Delta = -0.063\text{ dB}$ ở `v4`). `Standard U-Net` đạt trung bình LPIPS thấp hơn (`0.277` vs `0.307` ở `v4`), `sharp_ratio` cao hơn và suy luận FP32 trên GPU NVIDIA L4 nhanh hơn `2.40×–2.42×`. Ngược lại, `DarkIR-Edge` ổn định hơn giữa các hạt giống và giảm `dark10_mae` trên hai miền LSRW.
3. Nghiên cứu cắt bỏ ghi nhận kết quả âm trên PSNR đối với `FreMLP` ở quy mô `~1.9M` tham số: không phát hiện lợi ích PSNR đo được ở `v3` ($\Delta = +0.096\text{ dB}$) lẫn `v4` ($\Delta = -0.131\text{ dB}$). Bỏ `FreMLP` tiết kiệm `22.3%` tham số và giảm `~14%` độ trễ FP32.
4. Mở rộng dữ liệu lên `6,777` cặp ảnh ở `v4` chạm ngưỡng bão hòa dung lượng trên miền `blur` và gây dịch chuyển độ sáng toàn cục (`lum_bias`) giữa các cảm biến. Cả 3 mô hình không đạt Quy tắc bảo vệ 1 trên `lolv2 + huawei`, nên hệ thống giữ nguyên bộ trọng số `v3` cho Demo theo Quy tắc 5 đăng ký trước.

---

## Thông Tin Thành Viên & Đánh Giá Mức Độ Hoàn Thành

Đề tài được thực hiện độc lập bởi một học viên với mức độ hoàn thành **100%** cho toàn bộ các hạng mục công việc:

| Thông tin học viên | MSHV | Hạng mục công việc | Kết quả đạt được | Mức độ hoàn thành |
| :--- | :---: | :--- | :--- | :---: |
| **Phạm Văn Tiến** | `26848223` | 1. Chuẩn bị dữ liệu đa miền (`v3 -> v4`) | Đóng gói dữ liệu `v3` (`1,940` cặp trên 4 miền) $\to$ `v4` (`7,117` cặp trên 5 miền, `QuotaSampler 4,800`/epoch), cách ly `blur`/`huawei`, khóa `split_manifest.json` bằng SHA-256. | **100%** (Hoàn thành) |
| | | 2. Cài đặt mô hình & Baselines | Cài đặt `Standard U-Net`, `DarkIR-Edge`, biến thể cắt bỏ `no-FFT`, nạp mốc tham chiếu `DarkIR-m` và 4 phương pháp cổ điển. | **100%** (Hoàn thành) |
| | | 3. Huấn luyện & Kiểm định thống kê | Chạy đủ 12 lượt huấn luyện (3 mô hình $\times$ 2 seeds $\times$ 2 giai đoạn), thống kê Bootstrap 95% CI, paired $t$-test, Wilcoxon và chẩn đoán `gt-mean`. | **100%** (Hoàn thành) |
| | | 4. Báo cáo khoa học, Slide & Demo | Hoàn thiện báo cáo thực nghiệm `v3`/`v4`, slide thuyết trình, ứng dụng Demo offline (kiểm tra tách biệt ảnh mẫu bằng SHA-256) và bản thảo khoa học. | **100%** (Hoàn thành) |

---

## Tuyên Bố Về Tính Khả Dụng Của Dữ Liệu & Công Cụ (Data Availability & Declarations)

- **Dữ liệu và Khả năng tái lập (Data & Reproducibility):** Các tập dữ liệu gốc (`LOL-v2`, `LSRW-Huawei`, `LSRW-Nikon`, `LOL-Blur`) đều là bộ dữ liệu học thuật công khai. Toàn bộ danh mục phân chia `split_manifest.json` (kèm SHA-256), script chuẩn bị dữ liệu, notebook Colab, cấu hình siêu tham số và các tệp CSV kết quả đánh giá trên từng ảnh được lưu trữ trong kho lưu trữ cục bộ của dự án. Mã nguồn đầy đủ và trọng số mô hình hiện chưa công bố công khai (cung cấp theo yêu cầu học thuật).
- **Xung đột lợi ích (Conflict of Interest):** Tác giả tuyên bố không có xung đột lợi ích nào liên quan đến nghiên cứu này.
- **Tuyên bố sử dụng công cụ hỗ trợ (AI Disclosure):** Có sử dụng công cụ AI để hỗ trợ rà soát số liệu và biên tập; tác giả kiểm tra và chịu trách nhiệm toàn bộ nội dung.

---

## Tài Liệu Tham Khảo (References)

[1] D. Feijoo, J. C. Benito, A. Garcia, and M. V. Conde, "DarkIR: Robust Low-Light Image Restoration," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Jun. 2025, pp. 10879–10889, doi: 10.1109/CVPR52734.2025.01016.  
[2] S. Zhou, C. Li, and C. C. Loy, "LEDNet: Joint Low-Light Enhancement and Deblurring in the Dark," in *Computer Vision – ECCV 2022*, Lecture Notes in Computer Science, vol. 13666, Springer, 2022, pp. 573–589, doi: 10.1007/978-3-031-20068-7_33.  
[3] X. Liu, Z. Wu, A. Li, F.-A. Vasluianu, Y. Zhang, S. Gu, L. Zhang, C. Zhu, R. Timofte, *et al.*, "NTIRE 2024 Challenge on Low Light Image Enhancement: Methods and Results," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)*, Jun. 2024, pp. 6571–6594, doi: 10.1109/CVPRW63382.2024.00655.  
[4] S. M. A. Sharif, A. Myrzabekov, N. Khujaev, R. Tsoy, S. Kim, and J. Lee, "Learning Optimized Low-Light Image Enhancement for Edge Vision Tasks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)*, Jun. 2024, pp. 6373–6383, doi: 10.1109/CVPRW63382.2024.00639.  
[5] Q. Yan, Y. Feng, C. Zhang, G. Pang, K. Shi, P. Wu, W. Dong, J. Sun, and Y. Zhang, "HVI: A New Color Space for Low-light Image Enhancement," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Jun. 2025, pp. 5678–5687, doi: 10.1109/CVPR52734.2025.00533.  
[6] O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," in *Medical Image Computing and Computer-Assisted Intervention – MICCAI 2015*, Lecture Notes in Computer Science, vol. 9351, Springer, 2015, pp. 234–241, doi: 10.1007/978-3-319-24574-4_28.  
[7] K. Zuiderveld, "Contrast Limited Adaptive Histogram Equalization," in *Graphics Gems IV*, P. S. Heckbert, Ed. Academic Press, 1994, pp. 474–485, doi: 10.1016/B978-0-12-336156-1.50061-6.  
[8] E. H. Land and J. J. McCann, "Lightness and Retinex Theory," *J. Opt. Soc. Am.*, vol. 61, no. 1, pp. 1–11, Jan. 1971, doi: 10.1364/JOSA.61.000001.  
[9] D. J. Jobson, Z. Rahman, and G. A. Woodell, "A multiscale retinex for bridging the gap between color images and the human observation of scenes," *IEEE Trans. Image Process.*, vol. 6, no. 7, pp. 965–976, Jul. 1997, doi: 10.1109/83.597272.  
[10] C. Wei, W. Wang, W. Yang, and J. Liu, "Deep Retinex Decomposition for Low-Light Enhancement," in *Proc. British Machine Vision Conference (BMVC)*, 2018, p. 155. [Online]. Available: https://arxiv.org/abs/1808.04560  
[11] W. Yang, W. Wang, H. Huang, S. Wang, and J. Liu, "Sparse Gradient Regularized Deep Retinex Network for Robust Low-Light Image Enhancement," *IEEE Trans. Image Process.*, vol. 30, pp. 2072–2086, 2021, doi: 10.1109/TIP.2021.3050850.  
[12] J. Hai, Z. Xuan, R. Yang, Y. Hao, F. Zou, F. Lin, and S. Han, "R2RNet: Low-light image enhancement via Real-low to Real-normal Network," *J. Vis. Commun. Image Represent.*, vol. 90, art. no. 103712, 2023, doi: 10.1016/j.jvcir.2022.103712.  
[13] Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, "Image Quality Assessment: From Error Visibility to Structural Similarity," *IEEE Trans. Image Process.*, vol. 13, no. 4, pp. 600–612, Apr. 2004, doi: 10.1109/TIP.2003.819861.  
[14] R. Zhang, P. Isola, A. A. Efros, E. Shechtman, and O. Wang, "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Jun. 2018, pp. 586–595, doi: 10.1109/CVPR.2018.00068.  
[15] L. Chen, X. Chu, X. Zhang, and J. Sun, "Simple Baselines for Image Restoration," in *Computer Vision – ECCV 2022*, Lecture Notes in Computer Science, vol. 13667, Springer, 2022, pp. 17–33, doi: 10.1007/978-3-031-20071-7_2.
