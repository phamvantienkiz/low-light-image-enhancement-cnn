# Ghi chép & Chữa đề ôn tập cuối kỳ — Buổi cuối (Phần 1 & Phần 2)

- **File nguồn:** `ontap/giaide/CV thi 1.m4a` *(48 phút 21 giây)* và `ontap/giaide/CV thi 2.m4a` *(25 phút 26 giây)* — tổng thời lượng ~73 phút 47 giây
- **Môn học:** Xử lý ảnh và Thị giác máy tính (`CS2203.CH201` — UIT)
- **Tài liệu tham khảo liên quan:** [dethi.md](file:///e:/UIT/low-light-image-enhancement-cnn/ontap/tailieu/dethi.md), [bang.jpg](file:///e:/UIT/low-light-image-enhancement-cnn/ontap/giaide/bang.jpg)

---

## Mục lục / Tóm tắt nội dung theo mốc thời gian

| Phần | Mốc thời gian | Chủ đề / Nội dung chính | Liên hệ tài liệu (`dethi.md`) |
| :---: | :---: | :--- | :--- |
| Phần 1 | `00:00` – `03:40` | Khái niệm **Xử lý ảnh**: đầu vào/đầu ra là ảnh số ($A \to A'$), nội dung không đổi; phương pháp thủ công (thiết kế bộ lọc) vs tự động (máy học). | Nền tảng Câu 1 |
| Phần 1 | `03:40` – `11:19` | Khái niệm **Thị giác máy tính**: AI & Machine Learning; 3 bài toán cơ bản (*Classification*, *Object Detection*, *Segmentation* — Semantic vs Instance); các chế độ học (*Supervised*, *Semi-supervised*, *Few-shot*, *Zero-shot*). | Nền tảng Câu 1, 2, 4, 6 |
| Phần 1 | `11:19` – `16:47` | **Chữa Câu 1:** Ảnh số là gì, biểu diễn ma trận (`dòng × cột`) vs kích thước ảnh (`rộng × cao`), vẽ minh họa ảnh số (`2 × 3`, `4 × 3`, `4 × 5`), cách cho ví dụ cụ thể cho Xử lý ảnh và Thị giác máy tính. | Câu 1 |
| Phần 1 | `16:47` – `19:31` | **Chữa Câu 2:** Đồ án môn học thú vị trong lớp, phát biểu Input và Output cụ thể. | Câu 2 |
| Phần 1 | `19:31` – `30:03` | **Chữa Câu 3 *(giảng viên gọi là câu 4 theo thứ tự nháp)*:** Phép toán tích chập (Convolution) ảnh mức xám $X$ và bộ lọc $K$; cách tính `A, B, C, D` bằng Excel; quy tắc ép kiểu số nguyên 8-bit $[0, 255]$ và mẹo tránh chép đáp án từ AI. | Câu 3 |
| Phần 1 | `30:03` – `45:00` | **Chữa Câu 4:** Bài toán phân loại — 3 nhóm độ đo (*Accuracy*, *Precision / Recall / F1*, *Confusion Matrix*); cách lập ma trận nhầm lẫn `GT` (hàng) × `Predict` (cột) cho bảng Bầu–Cua–Cá–Cọp; không rút gọn phân số; giải thích `TP`, `FP`, `FN`. | Câu 4 |
| Phần 1 | `45:00` – `48:21` | **Dặn dò phòng thi & quy chế:** Ngưỡng điểm đậu sau đại học (5.5), mang tài liệu/máy vi tính/laptop và lưu ý về giám thị, không chép bài bạn. | Quy định phòng thi |
| Phần 2 | `00:00` – `05:03` | Tiếp nối lưu ý chép bài; độ đo phân loại & phát hiện đối tượng trên bảng kết quả **YOLO26** (`mAP50-95`, độ tin cậy phân loại vs bounding box, `ACC top-1` / `top-5`). | Mở rộng Câu 4, 6 |
| Phần 2 | `05:03` – `09:37` | Phân biệt **Parameters** (độ phức tạp khi huấn luyện) vs **FLOPs** (chi phí suy luận); chốt đề phân loại 3 lớp; cấu trúc **CNN** (học đặc trưng + block tích chập + pooling, cách đặt tên `LeNet-5`, `VGG16`). | Nền tảng Câu 5 |
| Phần 2 | `09:37` – `15:00` | Kiến trúc **U-Net** cho bài toán phân đoạn (*downsampling* / *upsampling*, kết nối tầng trước, từ khóa *tile* trong bài báo); cơ cấu điểm 50% lý thuyết – 50% đồ án. | Mở rộng Câu 5 & Segmentation |
| Phần 2 | `15:00` – `20:04` | Thảo luận & chốt câu hỏi thi cuối kỳ: bỏ chuẩn mô tả Bounding Box (`VOC`, `COCO`, `YOLO`); giải thích **mAP@50 luôn lớn hơn mAP@95**; chọn câu mạng học sâu & độ đo khoảng cách / tương đồng giữa hai vector (4 câu × 2.5 điểm). | Liên hệ Câu 6, 7 |
| Phần 2 | `20:04` – `25:26` | Điều kiện qua môn (thi + đồ án), liên hệ cô Kim Cương dời lịch/xếp thi trước Tết; chia sẻ kinh nghiệm chuyển đồ án thành bài báo nghiên cứu (**weakly-supervised**, chọn baseline `ICCV 2025` / `CVPR 2026`). | Quy chế & định hướng nghiên cứu |

---

## Phần 1 — Nội dung ghi âm 1 (`CV thi 1.m4a`)

### 1. Phân biệt Xử lý ảnh và Thị giác máy tính — Nhánh Xử lý ảnh (`00:00` – `03:40`)

[00:00] **Giảng viên:** ...nhận cái đầu vào như nhau hết.
Rồi, xử lý ảnh với lại thị giác máy tính. Thì cái xử lý ảnh á, nói là input vô cho nó là một cái ảnh số, này là nhớ là ảnh số ha, đừng gọi nó là hình ảnh nha, nó là ảnh số. Thì sau đó mình thực hiện các cái phép biến đổi gì đó, cuối cùng mình sẽ tạo ra một cái output là một cái ảnh số mới. Vậy ví dụ như mình ký hiệu ảnh số bên đây là $A$, mình sẽ tạo ra được cái ảnh số mới là $A'$. Hai cái này á nó có đặc điểm là gì? Nó có đặc điểm là hai thằng này nè là sẽ không có thay đổi nội dung. Nội dung nó không đổi ha.

[00:41] **Giảng viên:** Ví dụ như á là cái ảnh này nó bị mờ đi ha, cái ảnh này bị mờ, cái mình làm sao ra cái ảnh này nó rõ hơn. Đó, là mình sẽ khử mờ nó đi. Hoặc là nếu mình có cái ảnh nó rõ quá, cái mình muốn là làm cho cái bài mà khử mưa hay là gì đó chẳng hạn, cái mình sẽ biến đổi ra cái ảnh rõ này nè thành ảnh bị nhiễu, đúng không? Đó, để mục đích là để mình lấy cái ảnh nhiễu đó mình áp dụng cho một cái bài toán khử nhiễu hay gì đó, đúng không? Thì thuần túy cái đó là xử lý ảnh. Cái ảnh này nó có nhiễu nhiều quá, ảnh này nó nhiễu nhiều quá, cái tôi biến đổi xong cái tôi ra một cái ảnh nó ít nhiễu đi, nó giảm cái độ nhiễu đi, đó. Thì mấy cái đó đang là xử lý ảnh. Xử lý ảnh có nghĩa là mình sẽ biến đổi cái ảnh này thành cái ảnh khác nhưng cái nội dung nó thì nó không đổi.

[01:29] **Giảng viên:** Mấy cái phép biến đổi ở đây á mình sử dụng cái gì? Thì hoặc là, thông thường á là nó đều có hai cái dạng hết: hoặc là mình làm theo kiểu là thủ công, hoặc là mình sẽ làm theo kiểu là tự động. Rồi. Vậy nếu như tôi làm thủ công đó — ý nói là cái cách làm nha, chứ còn thủ công hay tự động cuối cùng phải chạy trên máy hết á, tại vì mình làm, mình đừng có nhầm là thủ công là phải làm bằng tay nha, không phải á, thủ công ý ở đây muốn nói là cái phương pháp người ta thiết kế á, người ta thiết kế ra phương pháp đó là người ta làm một cách gọi là thủ công thôi, chứ còn cái phương pháp sau khi thiết kế xong là chạy là chạy trên máy nè. Thì một trong những cái đặc điểm của nó là người ta nghĩ ra các cái hệ số của những cái bộ lọc, đúng không? Mấy cái hệ số của bộ lọc đó, làm sao ra được cái hệ số đó người ta phải tự nghĩ ra đúng không? Còn cái tự động á là mấy cái đó đó nó sẽ tự học. Như vậy lúc đó là nó sẽ áp dụng các cái phương pháp máy học để nó làm sao tìm ra được các cái, cái giá trị đó một cách tự động, đúng không?

[02:28] **Giảng viên:** Thì ví dụ như là bây giờ cái ảnh này nó bị mờ, mình làm sao nó rõ hơn? Thì nếu mình làm bằng phương pháp thủ công đó thì mình sẽ thiết kế ra cái bộ lọc tương ứng để làm sao với cái ảnh mờ đó mình làm cho nó rõ, với cái ảnh nhiễu đó mình làm cho nó ít nhiễu. Do là mình làm thủ công cho nên mấy cái ông đó ổng phải tự phân loại ra coi là ừ cái nhiễu này nè là nhiễu gì. Nếu cái nhiễu đó là nhiễu loại $x$ thì tôi sẽ tìm cách của cái việc khử nhiễu $x$. Nếu cái nhiễu này là $y$, tôi sẽ biến đổi theo cái cách $y$. Nếu cái nhiễu này là $z$, tôi sẽ biến đổi theo cách $z$. Nhưng mà đối với cái làm tự động á thì nó không có cần biết cái nhiễu đó loại $x$, loại $y$, loại $z$ gì hết á. Bởi vì trong thực tế thì cái này nó có thể có nhiều nguyên nhân. Cho nên người ta mới sử dụng phương pháp máy học. Cái máy học á thì ý nói là nó sẽ dựa trên dữ liệu cho trước rồi mình sẽ tự động mình học sao cho ra cái mô hình. Mô hình đó cho vô một cái ảnh nhiễu, nó sẽ khắc phục cái ảnh đó cho nó ít nhiễu đi. Nói chung là ít nhiễu đi thôi chứ không có vụ mà không có nhiễu đâu ha, làm gì có vụ đó, rất là khó, đúng không? Đó, ý vậy. Rồi đó là về xử lý ảnh.

---

### 2. Thị giác máy tính, các bài toán cơ bản và chế độ học (`03:40` – `11:19`)

[03:40] **Giảng viên:** Cái nhánh thứ hai á là về thị giác máy tính. Thị giác máy tính này á nó đang muốn đề cập đến cái chuyện là làm sao á — thị giác là một trong những cái giác quan cơ bản của con người mình, mình có năm giác quan. Thì cái thị giác là đang nói về cái giác quan về mặt hình ảnh. Có nghĩa là con người mình có thể nhận thức được các cái đối tượng xung quanh thông qua cái hình ảnh. Thì trong cái thị giác máy tính á, nó bắt buộc nó phải sử dụng các cái phương pháp máy học để cho máy tính nó có thể thông minh giống như con người, nhưng mà nói vậy thôi chứ mà chưa đâu ha. Như vậy cái thị giác máy tính là một cái nhánh con của trí tuệ nhân tạo bởi vì nó muốn cho cái máy tính có khả năng giống như con người cho nên cái trí tuệ đó là do mình tạo nó ra nên gọi đơn giản là trí tuệ nhân tạo thôi. Mà bản thân cái trí tuệ nhân tạo này thực chất á là mình sử dụng các cái phương pháp máy học, ha, để mình làm.

[04:33] **Giảng viên:** Thì người ta mới bắt đầu chia ra trong thị giác máy tính đó nó có những cái bài toán gì. Cơ bản nhất là cái bài toán là phân loại. Tại vì á cái con người mình khi mà mình sinh ra đó, mình sẽ chưa biết cái gì đâu, mình phải đi học. Thì đầu tiên mình vô cái lớp mầm trước đi, đúng không? Vô lớp mầm trước. Cô giáo sẽ hỏi: "Ê, cái ảnh này là con gì vậy?". Cái mình nói là ảnh này là con chó. Ờ, vậy nguyên cái đó nó sẽ cho ra một cái giá trị nhãn tương ứng.

[05:00] **Giảng viên:** Đúng không? Cái này là mình cho vô cái ảnh, rồi nó sẽ cho ra cái giá trị nhãn tương ứng. Cái cô giáo cầm hình này lên hỏi con gì vậy thì mình nói là con voi, con chuột, con mèo gì đó đúng không? Đó là cái cấp độ đơn giản nhất. Thì cái bài thứ hai á mình mới nói là cái bài phát hiện đối tượng. Thì cái bài đó nó sẽ nói về ừ trong input trong cái ảnh đó đó, có mấy cái con, chỗ này là có con gà nè, chỗ này có con mèo nè, thì output nó sẽ ra cái gì? Output nó sẽ ra ở đó có con gà thì mình sẽ đóng nó một cái bounding box, ở đây có con mèo mình sẽ đóng cho nó một cái bounding box là ở đây con mèo, đúng không?

[05:36] **Giảng viên:** Vậy với những cái ảnh mà có những cái con vật gì đó ở trong đây thì nhiệm vụ của mình á sẽ tìm ra cái bounding box và cái nhãn cho nó. Vậy cái hình chữ nhật đó đó gọi là cái bounding box. Rồi cái, cái chữ con gà hay con mèo gì đó, gọi là cái nhãn của nó. Thì cái bài này là cái bài phát hiện đối tượng, đúng không? Đó, là kiểu giống như là cô giáo hỏi chứ ừ, ờ cái con này là con gì cái mình nói là con mèo, con chuột, con gà, con gì đó. Cái bây giờ mới cái ảnh mới là nó có hai con cái hỏi chớ con mèo ở đâu, con gà ở đâu thì sẽ chỉ từng con đúng không? Tại vì lúc đó là mình sẽ nâng cái nhận thức lên tới cái mức là phân biệt được các cái con đó. Đó, con này là từng con đơn lẻ đúng không?

[06:18] **Giảng viên:** Rồi sau khi á mà mình làm cái bài toán phát hiện đối tượng xong, mình sẽ làm đến cái bài toán là phân đoạn này nè. Thật ra á là cái bài toán phân đoạn á, nó cũng input giống hệt như vậy luôn: ở đây có con gà, ở đây có con mèo. Thì output nó không phải là cái bounding box nữa, mà sẽ tô coi là ờ con gà ở đâu, tô coi là con mèo ở đâu đúng không? Thì đó là cái bài tập tô màu của trẻ mầm non thôi.

[06:43] **Giảng viên:** Đó, ý là cái cấp độ mình đang xét trong cái môn này là ở cái mức dễ như vậy. Thì sau đó là tùy theo, sau đó mình học ở cái mức cao hơn thì lúc đó người ta sẽ bỏ bớt các cái ràng buộc để cho cái bài toán đó nó sẽ khó hơn. Đó. Ví dụ như trong đây là không có nói con gà ở đâu, mèo ở đâu hết á, tự mà tìm rồi tự tô nó luôn. Đó, kiểu vậy ha, tự vẽ ra rồi tự tô luôn. Thì cái bài này là cái bài phân đoạn.

[07:10] **Giảng viên:** Thì trong cái thị giác máy tính nó có ba cái bài toán cơ bản là vậy. Riêng cái phân đoạn này á thì có thể chia nó ra thành phân đoạn ngữ nghĩa, hay là phân đoạn theo kiểu là instance. Đó, rồi. Ở instance á thì nó có hai con mèo á thì mình sẽ cho hai con mèo có hai cái màu khác nhau. Còn phân đoạn ngữ nghĩa là cho dù có hai con mèo á thì hai con mèo đó đều cùng một màu hết.

[07:38] **Giảng viên:** Đó thì trong thị giác máy tính thì nó chỉ có vòng vòng mấy cái bài vậy thôi. Còn mình giải nó bằng phương pháp gì á thì tùy theo cái đầu vào của nó ha. Tùy theo cái đầu vào nó sẽ ràng buộc lại. Thì mình sẽ có các cái phương pháp máy học đi kèm. Ví dụ như bây giờ là cái bài phân loại đó, mình phân loại nó là $100$ lớp đi ha, $100$ lớp. Cái lớp số $1$ á tôi có, lớp số $1$ này tôi có $200$ ảnh, lớp số $2$ tôi có $200$ ảnh, cho đến cái lớp thứ $99$ đó tôi cũng có $200$ ảnh luôn, nhưng riêng lớp thứ $100$ đó, nó có ảnh một thôi à.

[08:14] **Giảng viên:** Được không? Thì lúc đó là, lúc đó là để cái mô hình mà có thể phân biệt được một cái ảnh nào đó thuộc cái lớp $100$ này là rất khó, vì thằng này nó quá nhỏ so với những cái thằng còn lại, đúng không? Nhưng mà cái bài đó là bài gì? Bài đó vẫn là bài phân loại bình thường thôi, chỉ có điều là cái dữ liệu đầu vào nó không có đủ, đúng không? Thì bài đó là mình sẽ xếp là few-shot. Cho nên nãy cái anh gì đó anh đổi cái đề tài đó thì coi cho nó cẩn thận nha. Đó là bài toán phân loại nhưng mà là few-shot. Few-shot ở đây là mấy shot? Là chỉ có một shot thôi, có nghĩa là có một cái ảnh mẫu liên quan đến cái lớp $100$ thôi.

[08:48] **Giảng viên:** Thì khi mà có một cái ảnh mẫu liên quan đến cái lớp $100$ đó mà mình muốn biết coi cái $x$ này có phải thuộc lớp $100$ đó không thì rất là khó. Hiểu không? Vì nó bị bias á. Bị bias dữ liệu cho nên là những cái phương pháp mà giải cho cái bài đó nó sẽ khó lắm chứ nó không có phải là dễ đâu. Đó. Thì ý là vậy nha, cho nên là mỗi cái bài mình phải xác định kỹ coi cái đầu vào của nó là cái gì, cái đầu ra của nó là cái gì, chứ không có đơn giản là mình thấy cái bài đó nó phân loại như vậy rồi mình áp dụng cái bài phân loại đó là được. Ha. Kiểu kiểu của nó hơi khó vậy ha.

[09:23] **Giảng viên:** Rồi ví dụ như là cái bài phát hiện đối tượng đi ha. Cái bài phát hiện đối tượng đó thì... thì đa số tất cả những cái bài này khi mình xét đó là nó sẽ đều học có giám sát hết. Nó học có giám sát á thì có nghĩa là học có giám sát theo phương pháp mình xét đa số là học có giám sát, Supervised. Supervised á là kiểu là mình sẽ dựa trên một cái dataset nè, trong dataset đó mỗi cái phần tử nó đều có cái giá trị $y$ tương ứng. Rồi, nhiệm vụ của mình á là có cái $x$, qua cái hàm $f$, làm sao mình xác định được cái giá trị $y$ tương ứng của $x$ đó, đúng không? Cái mô hình đó đó là cái bài đó là học có giám sát.

[09:59] **Giảng viên:** Nhưng nếu như tới cái bài đó người ta bỏ cái $y$ đi, hoặc là cái $y$ có lúc đủ có lúc không có. Có cái ảnh số $1$ thì được gán nhãn, ảnh số $2$ thì không, ảnh số $3$ thì được gán nhãn, ảnh số $4$ thì gán nhãn, ảnh số nào á không có gán nhãn gì hết trơn á, đó là không biết con đó là con gì luôn. Thì cái bài đó được gọi là semi-supervised. Được không? Có nghĩa là không phải là cái ảnh nào cũng được gán nhãn. Đó thì nó lại gọi là semi-supervised.

[10:24] **Giảng viên:** Rồi. Còn ví dụ như là có một hai ảnh được gán nhãn cho cái lớp đó thì gọi là few-shot. Còn nếu mà nó không có gán nhãn cái lớp nào đó luôn thì gọi là zero-shot. Đó, nó đi kèm vậy. Nhưng mà cái đầu ra cho những cái bài toán này thì không đổi. Đầu ra của bài này là sẽ cái giá trị nhãn, đầu ra của cái này là bounding box cũng là cái nhãn, đầu ra của cái này là đều không đổi, chỉ có đầu vào thay đổi. Thì khi cái đầu vào nó thay đổi thì cái phương pháp học sẽ thay đổi theo. Đó là đặc điểm chung của tất cả những cái bài trong cái lĩnh vực thị giác máy tính là như vậy.

[10:59] **Giảng viên:** Được không? Rồi. Thì bây giờ là ví dụ như mình muốn làm bài gì đó khác thì cứ tùy theo mỗi bài rồi mình làm thôi. Chứ... chứ hỏi giờ muốn làm cái gì cũng được, tại vì không có thể nào mà nói là cái phương pháp nào đó.

---

### 3. Chữa Câu 1 — Ảnh số, kích thước ma trận và ví dụ (`11:19` – `16:47`)

[11:19] **Giảng viên:** Rồi, cho nên là ý tôi là trong cái môn học này mới nói là mấy cái... cái đầu tiên là nói gì? Nói cái ảnh số. Thế thì cái... cái buổi học đầu tiên nói về ảnh số thì nhớ là cái ảnh số nó là gì? Ảnh số á thì khi biểu diễn trên máy tính á, cái gì mà đưa lên máy tính hết thì gọi là giá trị số. Cái ảnh số đó biểu diễn dưới dạng là một cái ma trận.

[11:41] **Giảng viên:** Rồi, nói lại ma trận ha. Ma trận á thì chỉ số dòng mình nói trước, chỉ số cột mình nói sau nha, đừng có bị nhầm lẫn cái đó nha. Rồi cái... thì cái ma trận này á thì nó sẽ có cái dạng chữ nhật, cho nên là cái chiều ngang này á thì gọi là chiều cao... à xin lỗi, chiều rộng, còn cái này gọi là chiều cao. Được không? Đó là cái... cái ảnh số là cái ma trận như vậy.

[12:03] **Giảng viên:** Thế thì ở trong mấy cái bài ôn tập giờ mình giở lại mình coi cho kỹ ha các anh chị, chậm nha, chuyện muốn thi thì tôi sẽ tô đó. Vậy hỏi ảnh số là gì có thể trả lời được không ạ?

[12:15] **Học viên:** Được.

[12:16] **Giảng viên:** Được, rồi.

[12:25] **Giảng viên:** Thì các anh chị cứ tin là thi thiệt nha, chứ đừng có nghĩ tại vì hồi trước có mấy bạn gì đó mấy bạn đi nghĩ là tôi nói vậy rồi không lẽ mai mốt thi [không rõ] nữa cho nên cái bạn bỏ cái tài liệu đó ở nhà, tới chừng lúc thi cái không có gì để coi. Vẽ cái ảnh ra chắc là được đúng không? Được hả? Rồi. Có anh chị nào thắc mắc là không được không? Câu đó. Rồi, chị muốn hỏi gì?

[12:54] **Học viên:** [không rõ]

[12:59] **Giảng viên:** [không rõ] cái ảnh là cái gì?

[13:02] **Giảng viên:** Giờ thì cái ý là cái ảnh số đó là mình số hóa nó lên trên máy tính để mình lưu trữ. Thì khi mình số hóa lên trên máy tính để lưu trữ á thì mỗi một cái giá trị như vậy người ta gọi là điểm ảnh. Ví dụ như cái ảnh số này đi, thì cái ảnh số này á nó sẽ có là 2 dòng 3 cột. Vậy ký hiệu nó là $A$ á thì mình sẽ ký hiệu là $2 \times 3$. Đó là cái kiến thức theo cái kiểu là cái ma trận.

[13:26] **Giảng viên:** Rồi, cái ảnh này có kích thước bao nhiêu á thì cái ảnh này á nói về cái kích thước á thì người ta hay tính là chiều rộng trước mà chiều cao người ta nói sau. Vậy nếu mà nói cái ảnh đó đó thì cái chiều rộng của nó sẽ là $3$, chiều cao của nó sẽ là $2$ được không? Ảnh đó là ảnh $3 \times 2$. Cái ảnh đó nha, không phải [không rõ] chữ số ha, ảnh đó là ảnh $3 \times 2$, khi biểu diễn trên máy tính thì nó là ma trận $2 \times 3$.

[13:52] **Giảng viên:** Rồi, sở dĩ mà mình cho cái câu đó là tại vì á mình hay bị sai thôi. Vẽ cái ảnh số có kích thước là $4 \times 3$ với lại vẽ một cái ảnh có kích thước $4 \times 3$ là hai thứ đó nó sẽ khác nhau. Được không? Được.

[14:09] **Giảng viên:** Còn... cái câu hỏi cho biết cái ví dụ một cái bài toán xử lý ảnh và một ví dụ về cái bài toán thị giác máy tính mình có cho ví dụ được không ạ? Được đúng không ạ? Ví dụ như mình nói là cái ảnh đó xử lý ảnh nè á thì cái ảnh đó nó mờ nè hay là ảnh đó bị nhiễu hay sao đó mình sẽ biến đổi thành một cái ảnh nó tốt lên đi. Hay là các anh chị muốn khử... khử nó đi, nói chung là làm cho nó bị... xử lý nhiễu hay là mờ gì đó.

[14:37] **Giảng viên:** Thì dễ, còn thị giác máy tính á ví dụ như mình nói là cho vô cái ảnh nè, là có con chó ở trong thì output của nó ra là cái nhãn là con chó. Thì input output của nó khác nhau chỗ đó thôi à, hai bài đó nó khác nhau chỗ input với lại output thôi.

[14:52] **Giảng viên:** Thì cho ví dụ vậy, hay là mình nói là... à cho vô cái nhận diện khuôn mặt nè, cho vô cái file nó sẽ biết cái khuôn mặt đó là của người nào. Thì mình cho ví dụ... mình cho cái cụ thể, ví dụ như cho khuôn mặt của em nè, nó sẽ nói thông tin... ờ... ABC gì đó. Đúng không? Ví dụ thì mình cho nó cụ thể vô.

[15:08] **Giảng viên:** Ví... ví dụ nha, nói... nói lại nha, ví dụ là các anh chị phải cho nó cái gì đó nó cụ thể hơn. Không được cho chung chung, kiểu là không có được cho là... ờ... một cái ảnh số, output ra là... ừm... các cái bounding box và các nhãn của nó, là không được. Không... không làm như vậy. Không, ví dụ là cho cụ thể biết chưa? Ờ.

[15:33] **Giảng viên:** Vậy á giả sử như cái câu... cái câu... giờ gom lại mấy câu thôi. Thì câu này chắc cũng được phải không hả, nếu thi á? Các anh chị chắc cũng làm được mà. Ít nhất là tối thiểu là cái môn này sẽ biết là xử lý ảnh là cái gì và thị giác máy tính là cái gì. Đó, phân biệt được nó. Là được.

[15:57] **Giảng viên:** Ờ, giờ có cái câu khác: giả sử một cái ảnh xám có kích thước là $4 \times 5$, thì giờ biểu diễn nó bằng một ma trận có kích thước bao nhiêu?
*(Khoảng lặng)*
**Giảng viên:** 4, 5 luôn, tại vì cái ảnh xám đó đang... đang nói là cái ảnh số, lưu trữ trên máy tính rồi. Đúng không? Rồi, vẽ ra cái hình minh họa thì vẽ đại một cái ma trận có 4 dòng 5 cột, đúng không? Nhớ là, ảnh số đó thì mình sẽ nói cái... dòng trước cột sau, thì nó sẽ biểu diễn dưới dạng ma trận, đúng không? Rồi, đó chỉ là cái câu gì đó minh họa thôi.

[16:36] **Giảng viên:** Vậy á cái nhóm của câu số 1 này chắc là làm được đúng không hả?

[16:41] **Học viên:** Dạ.

[16:42] **Giảng viên:** Rồi, ok.

---

### 4. Chữa Câu 2 — Đồ án môn học và Input / Output (`16:47` – `19:31`)

[16:47] **Giảng viên:** Giờ mấy câu khác, phụ thôi. Thì cái câu này á, đáp án á nhớ là mình sẽ chọn tối thiểu là cái đồ án của... của mình, đúng không? Còn nếu mình thấy đồ án của bạn nào khác đó nó dễ hơn á thì mình sẽ chọn. Nhưng mà không nên tự... tự chế ra một cái đồ án nó không có trong lớp. Ý vậy thôi. Hiểu không?

[17:10] **Giảng viên:** Ví... ví dụ như bây giờ á cái câu này là cái câu hỏi này để cho 1 điểm thôi. Thì các anh chị có phát biểu được cái input, output của cái bài toán mà mình làm không? Có, các anh chị đã làm rồi giờ nói lại thôi.
Giờ hỏi lại trong lớp thì cái câu này hỏi cho nó dài vậy thôi chứ... chứ lẽ kêu phát biểu input, output của bài toán mình. Mình nói là nói nhiều cái chủ đề á, không biết là các anh chị thích cái đồ án của anh chị nào. Thì trong số các đồ án anh chị em thích cái đồ án nào? Rồi thì theo em là cái bài toán gì đó nó hay nhất? Nói chứ em nói thì muốn nói bài gì đó mình nói. Thì sau đó mình sẽ nói input của nó là cái gì và output của nó là cái gì. Chắc được đúng không hả?

[17:54] **Giảng viên:** Anh... Ý tôi nói là đáp án tối thiểu của bài này là sẽ nói được cái mình làm. Chứ không thể... chứ không thể là anh thích kể bài của ai cũng được. Nhưng mà nhớ cái bài đó phải có trong danh sách đề tài của lớp mình nha. Rồi.

[18:11] **Giảng viên:** Rồi giả sử như cái câu hỏi mà để... để cho các anh chị ăn 1 điểm, là câu dễ các anh chị cũng làm được luôn. Đúng không?
Còn cái ở đây á là cái hỏi này là hỏi về dạng kiến thức nè, nhưng mà sau đó tôi bỏ nó rồi. Kiểu là hỏi bài toán phân loại input là gì, output là gì, rồi bài toán phát hiện đối tượng input là gì và output là gì. Thì thôi giờ cái này mình bỏ đi ha.

[18:36] **Giảng viên:** Tại vì lúc đó mình sẽ linh động, các anh chị thích làm bài toán gì đó thì các anh chị phát biểu lại cho nó đúng thôi. Có người á thì làm bài toán phân loại, có người thì làm bài toán phát hiện đối tượng. Đúng không? Ừm, có người á thì làm những bài toán phân đoạn. Vì cái môn này là thị giác máy tính thì nó có mấy cái bài toán vậy thôi à.

[18:56] **Giảng viên:** Còn giải nó bằng cách gì thì hỏi giờ YOLO26 hay là YOLO27 nó giải bằng cách gì, tôi không biết. Nói thiệt, chứ làm sao biết được? Một trong những tác giả đó cũng chưa chắc là biết được cái... nguyên cái... cái sơ đồ của YOLO26 nó vận hành sao cho nó đúng hết. Chỉ tham gia một phần trong đó thôi mà, đúng không?
Đó, nên cứ thực tế là vậy. Còn nếu như tôi thích á thì tôi ngồi đó tôi nghiên cứu để tôi sáng tạo ra cái YOLO28, bởi vì YOLO27 nó đã chuẩn bị xuất bản rồi. Đó.

---

### 5. Chữa Câu 3 — Phép toán tích chập (Convolution) và ảnh mức xám (`19:31` – `30:03`)

*(Lưu ý ngữ cảnh: Trong file ghi âm, giảng viên gọi theo số thứ tự đề cũ/nháp là "câu số 4", nội dung tương ứng với **Câu 3** trong [dethi.md](file:///e:/UIT/low-light-image-enhancement-cnn/ontap/tailieu/dethi.md).)*

[19:31] **Giảng viên:** Thì... cái câu số 4 này á thì chắc chắn là mình phải thi. Lý do mình phải thi á là tại vì nó sử dụng một cái phép biến đổi cơ bản ở trong cả hai cái nhóm luôn, là cái phép toán tính tích chập. Như vậy cái này nó có cái filter, thì cái filter đó nó sẽ liên quan đến một cái phép toán tính tích chập. Như vậy nếu mình sử dụng các cái phương pháp máy học, và trong mấy phương pháp máy học đó mình sử dụng cái mạng học sâu á, mạng CNN á, tức là mạng neuron á dựa trên tích chập á, thì mình cũng phải biết cách tính tích chập.

[20:04] **Giảng viên:** Giờ hỏi lại có anh chị nào không biết cách tính đó không? Mình ghi ra coi A nó tính làm sao, B nó tính làm sao, C nó tính làm sao, mình ghi ra chỗ này. Thì á, để làm cho nó nhanh á, mình nhập cái này trong Excel, mình nhập cái này trong Excel sau đó mình kéo nó đi được không? Thì nó sẽ ra được cái giá trị kết quả đúng, đúng không? Nhưng mà thi á thì mình sẽ ghi nó ra lại ở đây, chỗ nào $0$ á thì không cần ghi tại vì cái hệ số mà bằng $0$ nhân qua với thằng kia nó cũng bằng $0$ thôi. Đúng không?

[20:32] **Giảng viên:** Thì giả sử mình ghi cái chỗ A thôi còn cái B, cái C với lại cái D thì tương tự, mắc mớ gì phải ghi làm chi cho nó cực vậy? Hiểu không ạ? Thì ý là thi á, khi thi tôi sẽ ghi ra cái A nè. Ví dụ chỗ vị trí của A là bằng bao nhiêu thì tôi sẽ ghi là $-1$ nhân cho $10$, $-3$ nhân cho $20$, $-1$ nhân cho $30$, rồi cái hàng số $0$ này bỏ đi, chứ số $0$ nhân qua nó cũng vậy thôi à. Sau đó là $1$ nhân cho $40$, $3$ nhân $50$, $1$ nhân $60$. Cái mình ghi cái dòng đó sau đó mình cho cái dòng này bằng vậy đúng không? Rồi sau đó cái B nó bằng bao nhiêu kéo Excel ra thì nó ra, còn ai đó muốn tính thì tính. Ai đó muốn ghi tính lại cũng được, còn ai mà nhanh á thì dùng Excel đó mình kéo ra. Đúng không? Chủ yếu là nhập cái bảng đó vô Excel sau đó các anh chị kéo ra thôi.

[21:28] **Giảng viên:** Nó dễ đúng không ạ? Nhưng mà cái này hôm trước có nói rồi, nhớ là vì cái ảnh này là ảnh xám cho nên nếu nó ra giá trị mà lớn hơn $0$, ơ xin lỗi nhỏ hơn $0$, hoặc là lớn hơn $255$ á, thì nhớ cho nó lại bằng... bằng $0$ hoặc là $255$. Chứ nó không được ra số thực, nó cũng không được ra số âm và nó cũng không được ra hơn $255$ luôn. Được không? Rồi vậy nhớ lưu ý chỗ cái vụ tính A, B, C đó.

[21:58] **Giảng viên:** Mai mốt cho ở đây [không rõ] giá trị âm luôn đi cho dễ luôn nè. Giờ nói nè. À... lưu ý... Rồi, hay là tính ra số thực gì đó, mình cũng không biết làm gì cho số thực chẳng hạn.

[22:24] **Giảng viên:** Thường thì... thường thì chủ yếu là để cho các anh chị biết cái phép tính cơ bản thôi, chứ còn cũng không cần thiết gì phải tính chi. Do máy tính á, thì cái hệ số của nó sẽ tự động nó học và chắc chắn nó sẽ là số thực chứ nó không phải là số nguyên. Đúng không? Nhưng mà mấy cái ông filter mà làm theo kiểu thủ công á, đa số mấy cái ông đó thiết kế là theo số nguyên hết, chứ không có xài số thực. Được không? Đó.

[22:49] **Giảng viên:** Rồi còn máy tính nó học á thì do là người ta nói là trên cái card GPU á, thì cái việc giá trị nó từ $0$ đến $1$ nó sẽ tính hiệu quả hơn so với cái việc giá trị số nguyên. Vì sau mỗi lần tính á mình làm tròn thành số nguyên thì nó sẽ bị mất giá trị đi, cho nên lúc đó người ta sẽ tính trên số thực hết trơn rồi. Rồi khi tính trên số thực thì cái filter này nó cũng sẽ ra cái kết quả... số thực luôn. Rồi vậy cái câu đó chắc chắn là sẽ phải thi. Lý do phải thi là bởi vì nó là một phép toán rất cơ bản ở trong xử lý ảnh và trong thị giác máy tính.

[23:22] **Giảng viên:** Rồi giờ có anh chị nào cần hỏi lại chỗ này không?

[23:27] **Học viên:** [không rõ]

[23:28] **Giảng viên:** Hả?

[23:28] **Học viên:** Nếu số thực thì sao [không rõ]?

[23:30] **Giảng viên:** Ờ nếu số thực thì nó sẽ là số nguyên lại chứ. Tại vì ở đây ghi sẵn luôn là ảnh mức xám mà. Ảnh mức xám là miền giá trị của nó sẽ là số nguyên từ $0$ đến $255$ thôi. Nếu... nếu ví dụ... tại vì ở đây đã nói thẳng là cái ảnh kết quả sau khi thực hiện cái bộ lọc là một cái ảnh mức xám mà.

[23:55] **Giảng viên:** Đừng... đừng quan tâm cái chỗ sai chính tả nha, mai mốt cái câu tôi sẽ ghi là... sai chính tả trong đó là cố tình nha, nên các anh chị tự... tự biết là nó sẽ sai thì tự các anh chị sửa lại. Lý do là tại vì muốn tránh cái việc là copy đó đưa con AI nó chạy luôn á. Giống... giống như là Bầu Cua Cá Cọp thì cái chữ Cá đó mình đổi thành chữ [không rõ] gì đó, thì các anh chị hiển nhiên phải biết cái chữ [không rõ] đó là chữ Cá chứ đúng không? Nhưng mà đối với con AI nó sẽ hiểu đó là một cái lớp mới. Vậy để tránh trường hợp các anh chị copy nguyên cái đó cho con AI rồi các anh chị chép ra kết quả từ AI á...

[24:30] **Giảng viên:** Mình đem máy tính theo mình sử dụng, nhưng không có nghĩa là mình copy hết từ cái máy tính đó xuống. Đó, ý tôi là vậy thôi. Mục đích là để gợi nhớ coi là cái cách đó tính làm sao. Bài này hiển nhiên mình copy vô thì con AI nó sẽ giải ra được kết quả. Bình thường thôi, có gì đâu, đúng không ạ? Tại vì nó là cái phép cơ bản thôi mà, nên cho nó là một điểm thôi à, để tính. Còn các anh chị ngồi đó bấm máy làm chi, đã nói là nhập cái này vô rồi kéo cái Excel ra là nó sẽ ra kết quả rồi. Đó.

[25:07] **Giảng viên:** Rồi, thì cái câu đó chắc chắn là mình sẽ thi nó ha. Ở trên này thì mấy cái câu ở trên này mình chọn lại thôi chứ không thi hết, kiểu giống như là hỏi xử lý ảnh là gì, thị giác máy tính là gì, cho ví dụ chẳng hạn, đúng không? Rồi cái này bỏ đi, thôi xóa đi ha, để mất công... Xóa nó đi cho nó xong.

[25:39] **Giảng viên:** Vậy nhớ lưu ý giùm tôi là chỗ ngay mấy cái giá trị này nha, có anh chị nào mà cần hỏi lại hay gì chỗ đó không? Đa số mình hay bị sai chỗ đó. Có nghĩa là các anh chị có thể tính A đúng, tính B đúng, mà C với D thì các anh chị tính sai. Các anh chị cứ ra số âm cái anh chị để vậy luôn à. Là không đúng, được không?

[26:02] **Giảng viên:** Lý do là đã nói nó là ảnh xám rồi thì cái kết quả đó nó sẽ ra những giá trị phải là từ $0$ cho đến $255$. Nó sẽ là số nguyên chứ không được là số thực nữa. Lý do là trong cái ảnh xám á thì người ta định nghĩa là một cái bit như vậy... xin lỗi, một cái điểm ảnh á, một cái pixel á, thì nó sẽ ứng với một cái số lượng bit khi mình lưu trữ. Nếu mà người ta xài $8$ bit á thì nó sẽ gọi là ảnh xám, cho nên là $8$ bit thì giá trị từ $0$ đến $255$ thôi. Đúng không?

[26:32] **Giảng viên:** Vậy mình tính á là mình tính tạm thôi, chứ còn cái kết quả cuối cùng của nó phải là nằm trong cái khoảng từ $0$ đến $255$. Quá hợp lý rồi đúng không? Được không? Nên cái câu đó thi là cũng làm được mà đúng không? Có anh chị nào không có biết làm hay là hỏi gì lại không ạ?

[26:54] **Học viên:** [không rõ] ...chỗ đó là số thực... là số âm [không rõ]...

[27:02] **Giảng viên:** Hồi nãy tôi nói rồi, sợ là lúc mà cho đề không biết đang suy nghĩ gì lỡ phết thành số thực mà tính ra $2$ phẩy mấy gì đó thì nhớ làm tròn nó thôi, đừng để là số thực thôi. Nếu nó kết quả ra số thực thì phải biến nó thành số nguyên. Ví dụ như tính ra là $2.5$ thì mình cho nó ra là $2$ hoặc là $3$ gì đó cũng được. Hiểu không?

[27:21] **Giảng viên:** Tại vì ví dụ như bây giờ á là giả sử như cái số này bây giờ tôi sẽ đổi thành là $0.1$, $0.3$, $0.1$ chẳng hạn, thì lập tức cái kết quả đó nó sẽ ra thành số thực hết. Ví dụ giờ cái hệ số đây nó không phải là số nguyên mà nó sẽ là $0.1$ đi, đúng không? Đó, biết đâu lỡ trong quá trình gõ gõ cái nó bị nhầm. Đó, ví dụ như $-0.1$ đi, chỉ cần đó là $-0.1$ thôi thì tất cả cái kết quả đó nó sẽ ra số thực, đúng không?

[27:53] **Giảng viên:** Rồi, khi nó ra số thực thì nhớ làm tròn lại số nguyên, tức là mình tính ra xong rồi mình... Ý là, tránh cái trường hợp các anh chị copy cái này các anh chị paste vô trong cái thằng AI á, nó sẽ tính ra những cái con số, thì đối với cái con AI nó sẽ hiểu là cái ảnh bên kia đó sẽ là cái ảnh số nguyên — ơ xin lỗi ảnh số thực — vì các cái mô hình khi mình xử lý đó ở trong cái tích chập này nè, là người ta sẽ giả định cái ảnh đầu tiên nó sẽ là những giá trị số thực luôn, cái nhân tích chập đó là số thực luôn, nên kết quả nó sẽ ra là số thực luôn, vậy nó sẽ giữ nguyên kết quả hết.

[28:27] **Giảng viên:** Được không? Rồi cho nên là ý ở đây á: bỏ vô cái chữ là ảnh xám thì mình phải làm thêm một cái bước là mình chuyển cái giá trị đó thành số nguyên. Lý do là tại vì cái ảnh mình là ảnh xám chứ không phải là cái ảnh số thực. Đó, là ý là gài cái câu vô như vậy để ai đó mà [không rõ] không có đi học gì hết trơn đó, là copy cái đó bỏ lên cái con AI chạy thì đáp án đó là sai. Đó, ý vậy thôi. Được không à?

[29:01] **Giảng viên:** Ý lý do... thì lý do sao tôi kêu làm như vậy là có cái ý ở chỗ đó như vậy. Có nghĩa là nếu các anh chị không có đi học á, thì các anh chị có thể dùng cái AI để các anh chị chạy cũng được, nhưng ra kết quả đó thì nó sẽ sai. Vậy thôi, được không? Rồi. Chắc hiểu rồi ha.

[29:24] **Giảng viên:** Hay nếu mà nói vậy thôi mình cho số thực nó luôn đi, cho nó dễ. Đúng không? Thí dụ mình nói vậy thôi, mai mốt mình cho nó là $0.1$ hay gì đó đi. Mà nếu mà cho vô chỗ này mà $0.1$ hay là $0.3$ gì đó, các anh chị cũng đừng có đi vụ là bấm máy mà bấm số thực nha. Hiểu không? Cứ tính ra số nguyên đi cuối cùng mình chia cho $10$ thôi.

[29:54] **Giảng viên:** Rồi, nói chung thì cái đó các anh chị linh động để các anh chị tính ở trên trên... ra kết quả ha.

---

### 6. Chữa Câu 4 — Bài toán Phân loại: Confusion Matrix, Accuracy, Precision, Recall (`30:03` – `45:00`)

*(Tham chiếu bảng số liệu Bầu–Cua–Cá–Cọp trong **Câu 4** của [dethi.md](file:///e:/UIT/low-light-image-enhancement-cnn/ontap/tailieu/dethi.md) và hình bảng lớp [bang.jpg](file:///e:/UIT/low-light-image-enhancement-cnn/ontap/giaide/bang.jpg).)*

[30:03] **Giảng viên:** Rồi. Giờ cái này là bắt đầu vô cái câu này là vô cái câu về thị giác máy tính. Thì đầu tiên á, mình sẽ làm cái bài đó là cái bài ở trên... bài toán phân loại. Thấy tại sao mà hay cho sai nó như vậy? Đừng có nghĩ là, là do đánh sai chính tả nha, hay là copy cái cũ gì không. Cái này nhớ là cố ý cho sai nha. Được không? Cố ý cho nó tên nó bị sai.

[30:29] **Giảng viên:** Ví dụ bầu, cua, cá, cọp, ở đây thì cái, cái... cái con cá đó thì mình có thể cho nó là cái chữ *fish* nè. Rồi chỉ cần mà thêm cái chữ này vô là con AI nó sẽ bị sai được không? Rồi. À ví dụ như là cái chỗ con cua đó, thì mình sẽ để nó vầy là nó sẽ bị sai được không? Ờ, cua là chữ *crab*. Rồi, đó, ý như vậy.

[30:55] **Giảng viên:** Được không ạ? Nói, nói trước nha, chắc chắn là mình cũng sẽ thi cái bài này luôn. Tên lớp đó thì nó sẽ lẫn lộn giữa cái tên tiếng Anh với tiếng Việt, để á mà ai đó lấy cái bài này kêu cái con AI nó giải, thì cái kết quả của nó giải ra là sai. Còn ai đó hiểu được cái ý cái bài này á là đang làm cái gì đó, thì sẽ tự động biết làm cho nó đúng. [không rõ] Được không? Được không?

[31:26] **Giảng viên:** Rồi. Thì đầu tiên á là cái bài phân loại á thì cái bài toán đó là để đánh giá hiệu quả của cái bài toán đó người ta có hai cái nhóm độ đo. Một cái nhóm... xin lỗi, ba nhóm độ đo. Cái nhóm thứ nhất á, là loại này nè, là đo đó đó, thì dựa trên cái độ chính xác ACC. ACC nó đo hiệu quả chung thôi, nó không có nói là cái lớp nào với lớp nào hết trơn á. Thì người ta mới nghĩ ra cái độ đo Precision nè, Recall nè, với F1, đó là một cái nhóm thứ hai. Cái nhóm thứ ba á, cái này là đo hiệu quả từng lớp, cái này đo hiệu quả chung. Rồi cái này á là nó sẽ đo cái, cái sự nhầm lẫn giữa các cái lớp, thì nó có ba cái nhóm trong cái bài toán phân loại.

[32:11] **Giảng viên:** Thì dựa trên cái ma trận nhầm lẫn này mình có thể tính được tất cả những cái giá trị ở đằng trước. Cho nên cái câu a nó sẽ khá là quan trọng, mình phải xác định được cái ma trận nhầm lẫn đó. Giờ có ai không biết cách xác định cái ma trận đó không? Rồi bây giờ đừng có, đừng có suy nghĩ gì cho nó phức tạp hết. Cái ma trận đó đó, nhớ là khi mình xét á... mình xét cái ma trận nhầm lẫn ở đó, mình nên biểu diễn nó dưới dạng một cái ma trận. Ở đây á là Ground Truth mình biết trước, ở đây là Predict. Ở trên mạng nó có nhiều cái cách khác nhau, cái Ground Truth nó có thể là trên đây, có thể là ở dưới đây ha, nhưng mà chuẩn nhất á là mình sẽ chọn ở dưới đây. Ví dụ...

[32:56] **Giảng viên:** Với cái bài ở trên bảng đó... Đó là trong cái đề mà hôm trước gửi các anh chị rồi, cái này chỉ bổ sung thêm số câu để các anh chị chốt lại là mình có thể thi mấy cái câu đó không thôi. Còn cái câu nào mà chắc chắn thi á thì mai mốt tôi chỉ đổi số thôi, với lại đổi chữ thôi. Ví dụ như thay vì thi bầu cua cá cọp rồi thì mai mốt các anh chị thích thi con gì ta? Hồi trước thì có cho cái bàn, cái ghế, cái sofa gì đó. Ờ, mai mốt mình muốn con gì? Con gì ạ? Con gì đó anh chị gợi ý, gợi ý cái tên luôn đi. Con gì ạ?

[33:35] **Học viên:** [không rõ] mấy lớp thầy?

[33:37] **Giảng viên:** Muốn mấy lớp? Ba hay bốn?

[33:40] **Học viên:** Ba.

[33:41] **Giảng viên:** Ba, rồi chốt ba. Tôi dễ lắm, các anh chị thích ba chọn ba. Rồi lớp đó tên gì? Muốn tên gì? Ba lớp tên gì? Đó, tên gì đó tự... không cho thì mai mốt cho đại.

[34:06] **Giảng viên:** Rồi thì ví dụ như cái ma trận đó đó mình sẽ đọc từ trái qua phải. Ừ, mình nói là có 31 cái con ơ... 31 cái quả bầu. Vậy á, đầu tiên bước số một tôi vẽ ra cái hình đó, cái, cái bài đó, cái câu số 4 đó nha, nó quan trọng nhất là chỗ cái ma trận này nè. Thì mình cứ theo cái thứ tự mà người ta cho đi. Rồi mình đừng có chế ra cái gì khác hết, đừng có đổi thứ tự nó nha. Đổi thì cũng được nhưng mà mất công lúc tôi chấm dễ chấm sai á.

[34:35] **Giảng viên:** Rồi cứ nhớ là cái, cái dòng là cái gì biết trước, còn cái này là do mô hình dự đoán ha. Thì 31 cái quả bầu được dự đoán là bầu, vậy đầu tiên cứ bầu, cua, cá, cọp. Rồi bầu, cua, cá, cọp đi ha. Thì 31 cái quả bầu nó dự đoán đúng. Sau đó là 20 con cua nó dự đoán là 20 con cua.

[35:00] **Giảng viên:** Sau đó ha, 26 con cá nó dự đoán ra 26 con cá. Ờ sau đó 50 con cọp nó dự đoán ra 50 con, tương tự. Rồi sau đó đọc tiếp, mình cứ đọc từng dòng mình điền vô cái bảng đó thôi, mình kẻ bằng tay được, cũng được nha, đừng kẻ bằng thước chi cho mất công nha.

[35:18] **Giảng viên:** Sau đó là đến 8 cái bầu nó vô cua, ờ sau đó là 8 cái... 5 con cá... ờ 6 con cua nó vô con cá hả, 6 con cua nó vô con cá. Ờ sau đó tới 5 con cá nó vô con cọp. Rồi ý là do mình copy từ cái kia nó ra nên nó điền vậy thôi. Vậy á 5 con cá nó vô con cọp, ờ 7 cọp nó vô quả bầu. Rồi đó, đọc, đọc đại. Ờ sau đó 2 quả bầu nó vô con cá, 2 quả bầu vô con cá. Ừm sau đó 9 con cua nó vô con cọp, 9 con cua nó vô con cọp. Sau đó 2 con cá nó là quả bầu. Ờ sau đó 3 cọp thành cua. Rồi, đó, ý là điền như vậy.

[36:08] **Giảng viên:** Thì mình cứ điền nó vậy thôi, chỗ nào không có là bằng 0. Ví dụ như vậy được không? Rồi có ai không biết điền này không? Tại vì cái bảng này nó sẽ quyết định 2 câu sau luôn. Thì, thì độ chính xác nó sẽ được tính bằng cách gì? Thì ACC nó sẽ được tính bằng cách: tổng cái đường chéo này nè là dự đoán đúng đúng không, True Positive. Vậy mình cứ để là $31 + 20 + 26 + 50$ chia cho cái đống ở dưới. Thì đống ở dưới là cứ ghi hết đi. Các anh chị chịu khó ghi cũng được mà không chịu khó các anh chị ghi hết cái tổng số lượng ở đây cũng được. Rồi... cộng 6, cộng 9, rồi ở dưới là 2, ơ cộng 2 cộng 26 cộng cho 5, ở dưới là 7 cộng cho 3 cộng cho 50.

[36:59] **Giảng viên:** Rồi nói chung ra cái gì đó, $x / y$, thì các anh chị đừng có chia ra giùm tui ha, cứ để $x / y$, đừng có chia ra nha. Không có chia ra nha. Thi là không có chia. Chừng nào mình muốn so sánh phương pháp này với phương pháp khác thì mình chia. Ví dụ nó ra $\frac{1}{2}$, các anh chị cứ để là $\frac{1}{2}$, đừng có chia nó ra là $0.5$. Nếu nó ra $\frac{4}{8}$, các anh chị cứ để $\frac{4}{8}$, đừng có để ra là $0.5$ luôn. Được chưa? Nó ra con số gì cứ xài con số đó.

[37:28] **Giảng viên:** Cái con số đó đó, nó hàm ý là: mình đem $y$ cái ảnh đi dự đoán, trong $y$ cái ảnh đi dự đoán nó chỉ có $x$ cái đúng thôi. Đó, ý nghĩa của nó là như vậy, nha. Nói lại ha, nếu nó ra $\frac{4}{8}$ thì cứ để $\frac{4}{8}$, nó ra $\frac{1}{2}$ cứ để $\frac{1}{2}$, không có chuyển cái này xuống đây nha, không có chơi rút gọn, không có gì hết á. Được chưa? Ý như vậy, rồi. Ví dụ như nó ra $167 / 345$ đi thì cứ để $167 / 345$. Nó ra $\frac{20}{40}$ cứ để $\frac{20}{40}$. Đúng không? Hàm ý là có 40 cái ảnh đem đi dự đoán thì chỉ có 20 cái ảnh được dự đoán đúng thôi.

[38:10] **Giảng viên:** Nhưng mà do là cái độ đo đó nó không có phản ánh là cái nào đúng hết, đúng không? Ví dụ như nó ra ở đây, ở đây nó ra là $\frac{20}{40}$ thì nó sẽ nói là có 40 cái ảnh đem đi dự đoán thì chỉ có 20 cái đó đúng thôi. Thì đó là đo độ chính xác. Nhưng mà ở đây nó không có nói là cái lớp nào đúng hết trơn á. Vì thế người ta mới có cái nhóm độ đo thứ hai là Precision, Recall, được chưa?

[38:35] **Giảng viên:** Rồi vậy thì cái câu ở dưới á mới nói là: ờ dựa trên cái ma trận đó đó, mình có tính được cái Precision, Recall của nó không? Rồi thì các anh chị lưu ý á là cái Precision á nó sẽ tính theo cột, còn cái Recall á nó sẽ tính theo dòng. Ví dụ như á cái cột này có tất cả là 41 đúng không? Ơ xin lỗi... nhiêu ta? 40. Cái cột đó 40, cái dòng á là 41. Cái này là 40.

[39:05] **Giảng viên:** Thì cái cột Precision của quả bầu kia kìa, nó sẽ bằng $31 / 40$, đúng không? Có nghĩa là trong số 40 kết quả dự đoán là quả bầu thì thật ra chỉ có 31 cái là chính xác thôi. Rồi, cái đó là cái Precision. Recall á nó sẽ nói là $\frac{31}{41}$. Ý nó nói là mình đem 41 cái quả bầu đem đi dự đoán thì chỉ có 31 cái là đúng thôi. Cái này là đem đi dự đoán, còn cái này là kết quả dự đoán. Trong số 40 kết quả dự đoán là quả bầu thì có 31 cái đúng. Cái này trong số 41 cái quả bầu đem đi dự đoán thì chỉ có 31 cái đúng. Đúng không? Recall là nó đo như vậy, còn Precision nó sẽ đo theo cột này.

[39:52] **Giảng viên:** Còn cái F1 đó chỉ là cái cách tính mà trung bình điều hòa giữa hai cái Precision, Recall thôi. Thi thì mình chỉ điền cái bảng Precision, Recall là đủ rồi. Tại vì F1 chỉ là lấy tích chia cho trung bình thôi. Khỏi phải tính chi mất công. Đó, ý là cái nhóm độ đo thứ hai. Vậy thì cái bài phân loại là mình sẽ xài hết cả ba cái nhóm độ đo đó. Cái này là phản ánh cái mức độ nhầm lẫn.

[40:15] **Giảng viên:** Ví dụ như đây là... à, cái tỉ lệ nhầm lẫn của nó là $8/41$. Có nghĩa là trong 41 cái ảnh đem đi dự đoán thì có 8 cái ảnh nó bị nhầm vô cái lớp con Cua, ờ 2 cái ảnh nhầm vô cái lớp con Cá, và không có cái ảnh nào là nhầm cái lớp quả Bầu vô cái con Cọp hết. Đó, ý của cái ma trận này là như vậy.

[40:47] **Giảng viên:** Vậy rồi, thì cái câu đó cũng chắc chắn có thi luôn. Câu đó hình như là 2 điểm phải không? Hay mấy gì đó. Thì nãy giờ là hết là đủ điều kiện để đậu môn học rồi đó. Vậy các anh chị có hỏi gì thêm không?

[41:05] **Giảng viên:** Vậy có hỏi gì thêm không?

[41:08] **Học viên:** [không rõ]

[41:11] **Giảng viên:** Precision á? Thì cái bảng là tính Precision đó, thì cái Precision nó... nó sẽ bằng là $\text{True Positive} / (\text{True Positive} + \text{False Positive})$. Rồi Recall á thì nó sẽ bằng là $\text{True Positive} / (\text{True Positive} + \text{False Negative})$. À, False Negative. Đây là cái công thức của nó ha. False Negative là gì á? Là có nghĩa là mình nói nó là Negative nhưng mà mình nói đó là sai tại vì nó đang là Positive. Mà Positive là cái gì? Thì Positive là mình đang đứng ở cái lớp nào thì Positive sẽ là lớp đó. Ví dụ, mình đang đứng ở cái lớp quả Bầu đi, thì True Positive có nghĩa là nó là quả Bầu mà cũng là dự đoán là quả Bầu luôn. Đó là True Positive, có nghĩa là kết quả dự đoán là quả Bầu và kết quả đó thực sự nó là quả Bầu, thì nó chính là cái này là đang True Positive. Được không?

[42:02] **Giảng viên:** Rồi, cái False Positive là cái gì? False Positive là tất cả những cái gì dự đoán là quả Bầu, nhưng mà cái việc dự đoán đó là sai tại vì nó không phải quả Bầu cho nên nó mới sai. Vậy nó sẽ có 2 cái thằng dưới đây, 7 dưới đây. Vậy á cho nên là cái Precision nó sẽ là $31 / (31 + 2 + 7)$. Rồi. Rồi thì 31 nó ra $31/40$ thì cứ để $31/40$. Nhớ là mấy cái số ở đây đừng có chia ra, các anh chị đừng có chia hay là rút gọn gì ha. Nói lại ha, nó ra số nhiêu mình cứ để đúng số đó, đừng có chia hay rút gọn gì hết. Rồi. Thì mai mốt mà ai đi chia ra hay là rút gọn gì thì bị trừ điểm, tại vì những cái đó là tôi nói là không có yêu cầu á. Phải không?

[42:49] **Giảng viên:** Vì... vì ý nghĩa của nó là... nó là... ví dụ như mình ra lỡ như là 20 đi ha, hồi nữa đến cái con số của cái Cua á, thì cái Precision của Cua á, nó sẽ là True Positive là 20 nè. À, False Positive là tất cả những cái gì dự đoán con Cua nhưng mà là sai. Vậy ở đây là có 8 với lại 3. Vậy cái Precision của nó sẽ là $20 / (20 + 8 + 3)$, tức là 20 chia cho... ờ, nhiêu ta? 31. Đó, thì thường có ai đó người ta nghĩ ra cái cách là thôi mình cứ điền thẳng đi để hồi nữa mình điền xuống so thôi.

[43:27] **Giảng viên:** Tức là tôi đọc cái ma trận này nè, tổng dòng nó nhiêu, tổng cột nó nhiêu. Ví dụ ở đây là... 4, 35. Rồi, ở đây nó sẽ là 8 với 3... 33 hả. Rồi, cái này 10 là 60. Đó, ví dụ như vậy nha. Rồi cái này tôi sẽ điền cái số này luôn: 26, 24, 34... này là 64.

[43:53] **Giảng viên:** Đó, thì cái Precision tôi sẽ biết chắc là $31/40$, Precision của con Cua nó sẽ là $20/31$, Precision của con Cá là $26/34$, Precision của con Cọp là $50$ chia cho $64$. Recall của con Cua là sẽ là $20/35$, cái này là $26/33$, cái này là $50/60$, đúng không? Rồi $50/60$ cứ để là $50/60$, không có rút gọn nha. $50/60$ không có rút gọn ha.

[44:21] **Giảng viên:** Ý... ý là ý nghĩa của việc không rút gọn là mình nói là đem 70 cái con Cọp đi dự đoán thì trong 70... xin lỗi, đem 60 cái ảnh con Cọp đi dự đoán thì trong 60 cái đó có 50 cái dự đoán đúng thôi à. Đó, là không chia ra là ý... ý tôi muốn nói là như vậy. À mình chỉ chia ra khi nào mình muốn so sánh cái người này với lại người khác, phương pháp này với lại phương pháp khác thì mình mới chia ra thôi, chứ còn bình thường thì không có chia.

[44:50] **Giảng viên:** Đó, ý vậy. Không biết các anh chị có hỏi gì không? Tại vì cái câu đó với câu này chắc chắn sẽ thi, câu này cũng thi luôn nè. Còn mấy cái câu kia là phụ thì linh tinh 3, 4 cái gì đó. Phải không? Còn cái phần cơ bản chắc chắn là thi lại đó. À tôi nói thi là nói thiệt nha, mai mốt tôi chỉ đổi số thôi nha.

---

### 7. Dặn dò quy chế thi và lưu ý phòng thi (`45:00` – `48:21`)

[45:15] **Giảng viên:** Các anh chị cứ rớt thì các anh chị muốn không muốn thi thôi. Muốn... muốn không muốn đậu thôi.

[45:28] **Giảng viên:** Nhớ là một cái môn ở trong sau đại học á, muốn đậu là hình như là phải... nhiêu ta? Năm điểm rưỡi hả? Năm điểm rưỡi mới đậu nha, chứ không phải là năm điểm nha.

[45:46] **Giảng viên:** Rồi, ai hỏi câu đó trừ nửa điểm. Ai hỏi câu là đi thi có mang tài liệu không là chứng tỏ là bữa đó bữa đầu tiên mới đi học. Muốn trừ nửa điểm chuyên cần.

[46:03] **Giảng viên:** Rồi giải thích lại đề thi. Thôi, do là lỡ rồi, ai muốn hỏi gì cứ hỏi ha. Thứ nhất là làm bài trực tiếp trên đề thi cũng vậy. Thứ hai là mình sử dụng bất kỳ cái gì đó cũng được, nhưng tuyệt đối không được chép cái bài của bạn. Được không? Được rồi.

[46:23] **Giảng viên:** Cán bộ coi thi á có nói gì á kệ mình, mình cứ chấp nhận mình đừng có nghe gì hết là được rồi. Cổ nói là ừ không được sử dụng này, không được sử dụng kia gì đó. Ừ thì chắc là không có đâu, nhưng mà đừng có... Lần trước cô Minh cổ gọi điện mắng vốn tôi là cổ nói là học trò của thầy nói vậy đó. Nói là trong đề thi cán bộ coi thi không được giải thích gì thêm cho nên cô không được có ý kiến. Nói nói vậy chi? Chắc nó phiền nữa, nói thiệt luôn á.

[46:53] **Giảng viên:** Thì thì mình cứ nói là giáo viên nói vậy đó thì cho nên là nếu cô có thắc mắc gì thì cô gọi điện cho giáo viên đi cho dễ chứ em không có biết, đúng không? Em cứ làm theo đề thi, thầy có dặn như vậy.

[47:07] **Giảng viên:** Rồi các anh chị đem máy vi tính nè. Lý do tôi ghi thêm mấy cái này là tại vì chính xác là cô Diễm Thúy đi coi thi, cổ nói là trong đề thi ghi cái chữ máy vi tính là sử dụng cái máy Casio á, nên là mấy bạn không được sử dụng laptop. Được chưa? Đó chính xác là cô Thúy cổ... cổ bắt như vậy.

[47:29] **Giảng viên:** Rồi mấy bạn đó cũng tin luôn. Thì mấy bạn tin thì mấy bạn làm bài không được ráng chịu chứ giờ môn học là Thị giác máy tính và Xử lý ảnh, hỏi chữ máy tính này là máy tính nào? Đúng không? Thì nói là cái máy vi tính đó, hỏi máy vi tính là máy gì thì máy laptop hay là cái gì đó cũng được tính là máy vi tính nói chung, máy để bàn hay máy server gì đó.

[47:51] **Giảng viên:** Đúng không? Phải không? Rồi đó là lý do tôi phải bổ sung thêm chữ laptop nè, tài liệu giấy nè, rồi chẳng những vậy còn để ba chấm nữa, vân vân vân vân. Chứ giờ hỏi mấy bạn đem cái... cái notebook theo mấy bạn xài rồi không lẽ không cho? Đúng không? Tại vì nó không có nằm trong danh mục này.

[48:12] **Giảng viên:** Rồi đó, đó lý do là vậy thì... Các anh chị muốn đem gì đó thì đem, chép bài của bạn cũng được nhưng mà nhớ chép đúng đừng có chép sai, chứ cái câu này...

---

## Phần 2 — Nội dung ghi âm 2 (`CV thi 2.m4a`)

*(Ghi chú: Các mốc `[MM:SS]` trong Phần 2 được tính từ đầu file `CV thi 2.m4a`, tiếp nối ngay sau điểm ngắt `[48:21]` của Phần 1.)*

### 8. Tiếp nối dặn dò làm bài & Độ đo phân loại / Phát hiện đối tượng (`00:00` – `05:03`)

[00:00] **Giảng viên:** ...mà thấy hai cái bài kế bên nhau mà nó sai mình gọi là khó chịu [không rõ] á. Phải không? Chứ giờ hỏi cái bài này nó ra là bằng $5$, thì cái bạn kế bên làm ra bằng $5$ không lẽ hai bạn đó sai? Phải không? Đó, ý là vậy thôi. Cái câu của cái ý này á là nó nói là chép bài của bạn nhưng mà đừng có chép sai. Đó. Thiệt mà, tôi nói thiệt chứ không nói chơi đâu, đúng không? Ý của cái câu đó là vậy. Chứ cái câu đó hỏi bây giờ bạn này ra kết quả $A = 10$ không lẽ tôi làm kết quả ra $A = 10$ tôi chép bài của bạn sao? Phải không ạ?

[00:36] **Giảng viên:** Nhưng mà nếu như á, nếu mà người ta nói là ra $A = 10$ mà bạn làm ra $A = 11$, cái mình kế bên mình cũng làm $A = 11$ giống hệt bạn luôn thì nó sai. Ý câu đó vậy thôi, nha.

[00:52] **Giảng viên:** Rồi vậy chỗ đây có anh chị nào hỏi gì nữa không? Đó, thì cái lý do làm sao tôi nói, lý do làm sao thi cái nào thì chắc chắn nói luôn. Vì lý do là cái bài toán phân loại là một cái bài toán rất là cơ bản, cho dù mình có làm bài toán phân đoạn hay là mình làm bài toán phát hiện đối tượng thì trong cái module của nó luôn luôn cần cái chức năng là phân loại.

[01:16] **Giảng viên:** Đó. Rồi cái ví dụ như hôm trước mình có mở mấy cái trang của YOLO hay là gì đó. Mình sẽ thấy là cái kết quả của nó... Giờ chọn YOLO26 đi. Không biết sao nó để cái mũi tên này ha. Ý là nó nói nhanh hay sao thôi tôi cũng không biết.

[01:38] **Giảng viên:** Thì đó, giả sử như cái YOLO26 mình coi đây thì người ta sẽ ra được các cái bảng kết quả. Rồi thì cái kết quả đó nó sẽ đo theo cái độ đo gì? Độ đo mAP. Rồi cái mình kéo lên cái hình này nó nói là YOLO là làm cho bài toán phát hiện đối tượng đi, hay là phân đoạn gì không? Rồi cái mình coi coi cái bài toán phân đoạn là bài toán làm cái gì á? À xin lỗi, phân loại hay là bài toán phát hiện đối tượng.

[02:10] **Giảng viên:** Thì giả sử như nó nói là cái Bounding Box này có con chó nha $99\%$, thì $99\%$ đó là cái gì là mình phải biết đúng không ạ? Ý tôi là muốn nói vậy thôi. Thì tại vì á cái bài đó là phân loại, còn cái số này là cái số xác suất hay là cái độ tin cậy á của cái kết quả phân loại, chứ không phải là cái kết quả tin cậy của cái Bounding Box. Bounding Box là nó là của một cái nhánh riêng. Vậy người ta làm bài phân loại là sẽ cho cái... à xin lỗi, phát hiện đối tượng. Thì nó sẽ là dựa trên cái nền tảng của cái bài phân loại, cho nên khi report cái kết quả đó, nó sẽ có các cái trường hợp report riêng cái kết quả phân loại luôn, chứ không phải chỉ có report ra cái Bounding Box này. Được chưa? Đó.

[02:51] **Giảng viên:** Thì bản thân cái độ đo của cái bài mà phát hiện đối tượng đó, thì chỗ cái mAP của nó nè, là khi tính như vậy đó, là nó có con số $50$ với $95$ gì kìa, cái đó là cũng cần phải hiểu luôn. Được chưa? Còn nó tính làm sao á, hỏi tôi tính làm sao á thì thư viện nó có tính sẵn luôn cho mình. Được chưa? Vậy á nhưng mà mình muốn tính đó, mình chạy YOLO nó ra được con số đó, vậy mình có hiểu ý nghĩa con số đó nó đo cái gì không? Đó thường thì, thì tôi, tôi cần là vậy thôi. Chứ còn mà để lập trình ra cái hàm tính cái đó thì cái thư viện nó đã hỗ trợ cho mình hết rồi, mình không cần phải viết lại nữa.

[03:34] **Giảng viên:** Vậy á, giả sử như trong cái bài phân loại đi đúng không? Nó nói là cái lá cây gì đó này minh họa đó. Lá cây này khỏe mạnh với cái xác suất là $98.1\%$. Rồi á khi mình làm đó, thấy không? Người ta nói là từ dấu chấm trở về sau nếu cái này xài một chữ số thì mấy thằng kia xài một chữ số hết, không có vụ thằng đó xài một chữ số, mình xài hai chữ số, hay người ta xài hai chữ số mình xài một chữ số đúng không? Không có được vậy.

[04:02] **Giảng viên:** Đó, nếu có chia á là phải chia cho thống nhất [không rõ], còn nếu không thì thôi cứ để [không rõ] đừng có chia nha, mà thi nhớ đừng có chia. Rồi cái này nó cho vô cái lá này hỏi là cái lá này khỏe hay cái lá này bị bệnh hay cái lá này bị gì đó, nấm nâu ha, bạc lá gì đó nói chung không biết. Thì cái bài đó là bài phân loại. Nó sẽ cho ra cái nhãn và cái... cái... cái độ chính xác... cái... cái độ tin cậy.

[04:26] **Giảng viên:** Và khi report đó, ví dụ như ở đây nó dùng là ACC top 1 nè, hay là ACC top 5. ACC top 1 thì mình hiểu là mình lấy cái kết quả đầu tiên thôi, thì cái kết quả đó là đúng hay sai. Còn top 5 có nghĩa là trong 5 kết quả đó có thằng nào đúng không, đúng không? Vậy ACC là nó đo cái gì vậy? Thì cái ACC này nó đo cái độ chính xác của cái mô hình, đúng không? Vậy cái độ chính xác đó tính làm sao? Thì tính làm sao bên kia kìa, mình phải biết cách tính. Đó, ý vậy, phải không?

[04:54] **Giảng viên:** Còn mình muốn đo á, mình muốn đo là cái hiệu quả của từng cái lớp đó thì mình sẽ đo Precision với Recall, đó, hoặc là F1.

---

### 9. Parameters vs FLOPs & Kiến trúc mạng CNN (`05:03` – `09:37`)

[05:03] **Giảng viên:** Rồi sẵn ở đây nói lại, cái parameter là nó sẽ nói là cái số lượng tham số nè, ở đây nó có giải thích ở dưới nè, tại vì nhiều khi á mình không để ý thôi. Ví dụ như parameter á là nó sẽ đo cái số lượng tham số của cái mô hình đó, tại vì trong cái quá trình mình tính đó thì mình hay tính tích chập rồi gì đó, thì mình cần phải học cái tham số đó. Như vậy cái số lượng tham số đó nó phản ánh cái độ phức tạp của cái mô hình khi nó huấn luyện, hiểu không? Khi huấn luyện. Còn cái FLOPs á là nó sẽ phản ánh cái chi phí của cái mô hình đó khi sử dụng. Hai thằng đó là khác nhau: một thằng á là để nói là lúc huấn luyện, một thằng á là để nói lúc nó sử dụng nha.

[05:44] **Giảng viên:** Đó, thì nhớ lưu ý cái độ đo bên đây với bên đây. Bên đây là nói: mô hình nào có nhiều tham số cần phải được học hơn thì mô hình đó sẽ được huấn luyện lâu hơn. Còn bên đây nói là cái chi phí tính toán khi mình sử dụng mô hình. Vì sao chi phí này nó không đi kèm gì với bên kia hết vậy? Tại vì thường mình huấn luyện tham số nó lớn nhưng mà chưa chắc là cái chi phí nó lớn, do là mô hình có nhiều tham số nhưng lúc sử dụng thì chỉ có một vài tham số thôi. Đó, rồi, đó, ý là như vậy ha.

[06:19] **Giảng viên:** Vì sao mấy cái mô hình sau này nó có thể thực hiện được rất là nhiều bài toán như vậy? Là tại vì nó dựa trên cái mô hình học ra cái đặc trưng cơ bản ha, nên nó giải được nhiều bài toán. Trở lại đây cái bài phân loại này, còn anh chị nào thắc mắc gì không ạ? Thi thì các anh chị muốn ba lớp gì đó thì mình sẽ cho ba lớp. Chắc là mèo, chuột với lại con chó. Trong phim Tom và Jerry á, có ba con đó ha: mèo, chuột, con chó. Hoặc là mình chọn ba con gì đó cho nó khác để tránh trùng với mấy con cũ ha.

[06:57] **Giảng viên:** Rồi. Vậy hai cái câu số đó ha, thì mình nhớ là câu đó mình giữ nguyên nha. Nghĩa là ba lớp ha. Rồi câu này chắc là cũng dễ ha. Chắc câu này giảm số điểm lại đi ha. Năm điểm thôi, quá dễ. Ha? Câu đó chắc thấy dễ quá à. Hồi trước thì không nói chứ giờ chắc thấy dễ.

[07:28] **Giảng viên:** Rồi, tiêu biểu của các cái phương pháp máy học hiện đại á là cái mô hình dựa trên cái nền tảng của phép tính tích chập. Thì cái mô-đun ở đằng trước này nè, là mô-đun ở đây á là để học ra các cái vector đặc trưng. Còn cái mô-đun ở đằng sau á là mô-đun của cái bài toán phân loại truyền thống sử dụng cái mạng nơ-ron nhân tạo. Mô-đun ở đằng trước là sử dụng cái phần gọi là học cái đặc trưng. Thì khi mà nó học đặc trưng như vậy á, càng về sau thì thường á cái số lượng filter nó càng lớn. Rồi để giảm cái kích thước của nó thì nó sẽ kết thúc bởi một max pooling thì nó sẽ tính ra là một cái... cái block tích chập. Một block tích chập nó sẽ gồm có một vài cái biến đổi tích chập và kết thúc bởi một cái pooling. Như vậy cái này nó sẽ có hai cái block tích chập.

[08:15] **Giảng viên:** Hỏi cái mạng này á, nếu đặt tên ABC số mấy á thì sẽ dựa trên cái số lượng tham số nó có trong đây. Ví dụ như ở đây có tham số phải học, ở đây có tham số phải học, ở đây có tham số phải học, ở đây có tham số phải học, ở đây có tham số phải học. Thì có tất cả là năm cái layer có tham số cần phải được học. Cho nên cái mạng này có tên là ABC 5. Được không? Nhưng mà cái ông Google LeNet người ta đặt tên rồi, nó tên là LeNet số 5. Đó, số 5 hay số 7 hay số 10 hay số 152 hay số 18 gì đó là ý nó nói là cái số lượng cái layer mà có cái giá trị tham số cần phải được... cần phải được học.

[08:57] **Giảng viên:** Thì ví dụ như mình nói là VGG16 thì có nghĩa là cái kiến trúc mạng đó nó có 16 cái layer cần phải học cái giá trị tham số trên đó. Thấy không? Có cái tham số cần phải được học. Thì à, bên cái phương pháp truyền thống á là mấy cái filter này là do mấy cái ông đó ổng tự nghĩ ra, nhưng mà trong cái này á thì mấy cái filter đó tự động phải xác định. Cho nên cái việc sử dụng các cái kỹ thuật tích chập để mình xây dựng một cái mạng giải quyết một cái bài toán nào đó, cho số... trong số ba bốn cái bài toán ở thị giác máy tính, thì nó chỉ khác nhau cái chỗ đầu ra này thôi. Được không? Nó khác nhau chỗ đầu ra này thôi.

---

### 10. Kiến trúc U-Net cho Phân đoạn ảnh & Tỉ trọng điểm môn học (`09:37` – `15:00`)

[09:37] **Giảng viên:** Cho nên cái phần đó được xác định là một cái phần cơ bản để giải cái bài toán ở trong xử lý ảnh hay là thị giác máy tính. Tôi muốn làm cái bài khử nhiễu, thì cái đầu ra của nó ở đây chính là một cái ảnh. Phải không? Vậy để khử nhiễu mà đầu ra một cái ảnh thì làm sao mà được ta?

[10:00] **Giảng viên:** Thì cho nên cái ông nào đó ổng mới nghĩ ra cái cách này nè, đây là một cái thuyết... giả thiết thôi nha. Do cái mạng học sâu á nó làm rất, rất là tốt. Thế thì ờ nó phân biệt được con chó với con mèo. Vậy cái câu hỏi hỏi là nếu tôi muốn biết cái điểm ảnh nào thuộc con chó, điểm ảnh nào thuộc con mèo thì tôi sẽ làm sao? Thì từ cái vector đặc trưng này nè, nó sẽ đi ngược lên, nó đi ngược lên lại.

[10:20] **Giảng viên:** Có nghĩa là ở đây á mình duỗi nó ra thành vector đặc trưng đúng không? Thì từ vector đặc trưng này mình phân biệt được con mèo, con chó rất là tốt. Vậy nếu như tôi có cái vector đặc trưng này tôi có làm ngược lại cái ảnh đầu vào nó là cái gì không? Được chưa? Thế thì khi đó cái ông đó đó ổng mới thiết kế ra một cái mạng có cái tên là U-Net. Là nó sẽ có một cái nhánh đối xứng đi ngược lên lại.

[10:40] **Giảng viên:** Vậy khi đi ngược lên lại đó, là nó sẽ bắt từ cái vector đặc trưng này nè, nó sẽ đi ngược lên. Thì cái này là đang là pool đúng không? Pool là giảm kích thước, vậy nó sẽ đi ngược lên nó sẽ up lên. Tại vì kia là down là giảm thì nó up lên, gấp đôi kích thước lên. Thì mỗi lần mà có cái lần pooling đó thì bên kia nó sẽ up lên một lần, để cái đầu ra cuối cùng cái ảnh của nó đó, nó sẽ tương ứng với cái ảnh đầu vào là $128$ thì đầu ra của nó cũng là $128$ luôn.

[11:06] **Giảng viên:** Đó. Thì ngoài cái chuyện mà cái ông đó ổng làm được như vậy á, ổng còn làm được cái việc là nếu mình muốn highlight cái vùng nào ứng với con chó thì cái ông đó ổng vẫn có thể thiết kế cái đầu ra tương ứng, và khi đó nó huấn luyện cái mạng đó để nó thực hiện. Thì cái mạng đó có tên là U-Net. Thấy không? Cái mạng có dạng chữ U á. Đó, thì ví dụ như vầy.

[11:30] **Giảng viên:** U-Net đâu? Thiệt mà. Đâu mất tiêu đâu ta? [không rõ]. Đó, là cái mạng có cái tên là chữ U này nè. Là một cái kiến trúc mạng khá là tiêu biểu cho cái bài toán áp dụng trong cái vấn đề là phân đoạn á.

[11:53] **Giảng viên:** Thì ờ với cái ảnh đầu vào đó mình sau khi mình biến đổi, biến đổi, biến đổi gì đó, cuối cùng mình ra được cái vector đặc trưng có độ dài là $1024$. Thế một chuyện đặt ra hỏi là: nếu như tôi có cái vector đặc trưng này rồi thì liệu tôi có thể sinh ra ngược lại cái ảnh đầu vào đó hay không? Đúng không? Thế thì tôi mới đi qua cái nhánh ngược lại nè, đi cái nhánh ngược lên. Thì cái đầu ra của nó đó, bên kia á đầu vào của nó là... là $527$, $527$ gì đó, thì cái đầu ra này nó có thể biến thành một cái ảnh có kích thước giống như bên kia, hoặc là theo cái kích thước mình... mình muốn cũng được luôn. Nhưng mà thường á là nó sẽ giống kích thước đầu vào á.

[12:26] **Giảng viên:** Thì nó sẽ sử... sử dụng trong cái bài toán là phân đoạn nè. Thấy không? Nó sẽ chỉ ra được cái vùng nào luôn. Đó, nhưng mà khi nó đi lên như vậy á thì cái thông tin đó nó tận dụng cái thông tin của thằng trước để nó điều chỉnh cho cái này nó đúng. Chứ tự nhiên cái ảnh mình đang là $512$, mình down xuống còn có $256$, thì cái việc up lên làm sao phục hồi lại cái ảnh $512$ được? Thì nó cần sử dụng cái thông tin của cái tầng ở đằng trước á, để nó ra. Thì đó chính là cái mạng có tên là chữ U á. Đúng không? Thì cái mạng này có tên là U-Net.

[12:59] **Giảng viên:** Rồi ờ sẵn tới đây nói luôn, mỗi một cái mạng nó có cái hình đặc trưng của nó. Thì cái hình đặc trưng của nó là nó sử dụng cái chữ... chữ này nè, chữ đó tôi hay hỏi cái sinh viên cái bắt đầu đi trả lời tầm bậy không à. Hỏi chữ đó là chữ "tỉ lệ" người ta viết sai đúng không? Cái cũng nói đúng luôn. Chữ "tile" đó là một cái từ hiếm, đúng không? Trong tiếng Anh nó có nghĩa là xếp chồng gì đó, hay mái ngói gì đó, dịch ra kiểu như vậy. Nhưng mà ý ở đây người ta nói là cái ảnh đó mình có thể mình cho nó vô cái ảnh màu là có ba cái layer là Red, Green, Blue á. Thì ý của ông này chỉ nói vậy thôi, chứ không phải là muốn nói cái gì đặc biệt lắm. Nhưng mà do bài báo ổng sử dụng cái chữ đó nên là hình vẽ đúng á thì là chữ đó. Đúng không? Đó, ý ý vậy thôi chứ không có gì.

[13:45] **Giảng viên:** Rồi cái việc mà nó đi xuống á thì giờ nó up lên lại nè, giống như tôi nói đó. Đúng không? Max pooling thì đi xuống $2 \times 2$ thì giờ là up lên $2 \times 2$ để nó tăng kích thước lại. Rồi, đó là cái phần của cái mạng nơ-ron tích chập.

[14:06] **Giảng viên:** Mấy câu hỏi phụ khác, kiểu là... Bài này bữa trước các anh chị làm rồi hết. Chắc là được mà hả? Thì ờ hồi đầu á có nói là, hồi đó cũng có cho các anh chị làm bài thực hành rồi đó, đa số các anh chị cứ dùng con AI giải không à cho nên thôi giờ tăng lên là: thi lý thuyết á mình sẽ là $50\%$, rồi làm đồ án là $50\%$ số điểm nữa, để cho nó nhẹ khi nhập vô cái bảng điểm, khỏi phải chấm từng bài thực hành nữa, đúng không?

[14:38] **Giảng viên:** Rồi. Thì cái bài mà tính cái này liên quan đến cái bài phát hiện đối tượng. Với lại trong thị giác máy tính là mình sẽ xét cái bài phân loại... tính ở trên, rồi mình tính cái bài phát hiện đối tượng. Là tính cái... cái Precision với lại Recall trong bài phát hiện đối tượng.

[14:58] **Học viên:** Dạ.

[14:59] **Giảng viên:** Rồi còn nữa.

---

### 11. Thống nhất câu hỏi thi cuối kỳ & mAP@50 vs mAP@95 (`15:00` – `20:04`)

[15:00] **Giảng viên:** Thì mấy cái này là cái câu hỏi phụ nữa thôi đúng không? Giờ cái đề này có cần thi không hay bỏ? Tại các anh chị chọn nha. Ở dưới đây thì chắc chọn hai câu thôi.

[15:11] **Giảng viên:** Mấy cái bounding box á thì có nhiều cái cách mô tả: VOC, COCO với lại YOLO, đúng không? Giờ câu này các anh chị có cần thi không? Thi mà hay bỏ?

[15:26] **Giảng viên:** Vậy thi chọn hai câu cho nên các anh chị sẽ chọn ra ba, và tôi sẽ bỏ một cái. Cho nên thôi người ta nói là mình biết trước đề thi, đúng không? Luôn luôn là cho vậy. Còn cái câu ở trên kia chắc chắn thi, thì mai mốt mình đổi số thôi, chứ chắc chắn nó không sử dụng số đó được rồi.

[15:46] **Giảng viên:** Thì đổi số, thay vì nó cho số $10$ thì sửa thành số $11$, thế là đổi số rồi, đúng không?

[15:53] **Giảng viên:** Câu này thi được chưa? Được không? Hay bỏ?

[16:03] **Học viên:** [không rõ]

[16:04] **Giảng viên:** Bỏ hay thi? Em muốn sao?

[16:10] **Giảng viên:** Có thể làm được. Vậy thôi hỏi thử chị bạn áo thun sọc đi. Ừ chị ơi, câu đó thi chị làm được không?

[16:21] **Giảng viên:** Được, rồi. Vậy mấy anh chị khác còn lại làm được không ạ?

[16:26] **Học viên:** [không rõ] YOLO...

[16:31] **Giảng viên:** Vậy theo ý kiến là bỏ luôn hay là hỏi tất cả chỉ YOLO thôi?

[16:38] **Học viên:** Bỏ.

[16:41] **Giảng viên:** Rồi.

[16:50] **Giảng viên:** Ừm, câu này mấy đợt trước thi rồi, chắc thôi ha. Bỏ không? Bỏ ha? Rồi.

[17:03] **Giảng viên:** Câu này cũng dễ nè. Vì sao cái mAP ở cái ngưỡng là $50\%$ á nó luôn luôn lớn hơn giá trị mAP ở cái ngưỡng là $95\%$? Thì đơn giản là tại vì khi cái giá trị ngưỡng nó càng tăng á, thì cái True Positive nó càng ít.

[17:23] **Giảng viên:** True Positive càng ít thì dẫn đến là cái AP nó càng nhỏ. AP nó càng nhỏ thì dẫn đến là mAP nó càng nhỏ, đúng không? Ý là, ý là mAP mà $50$ á, có nghĩa là $50\%$ trở lên thì mới tính là True Positive. Còn cái này là phải từ $95\%$ trở lên mới tính là True Positive, đúng không?

[17:46] **Giảng viên:** Cho nên là, hai cái cửa sổ mà nó giao nhau từ $95\%$ trở lên mới tính là đúng á, thì nó rất là hiếm. Vậy có nghĩa là khi cái ngưỡng này mà nó càng tăng á, thì cái giá trị True Positive nó càng ít. Giá trị True Positive nó càng ít thì kéo theo là cái AP nó càng giảm. Rồi cái AP nó càng giảm thì suy ra cái mAP nó càng nhỏ, đúng không? Ờ, thì ý của cái bài đó là làm vậy. Kéo theo gì đó thì các anh chị ghi cái mũi tên được rồi.

[18:20] **Giảng viên:** Rồi. Giờ xài luôn cái số đó là $20$ luôn đi cho nó dễ ha. Người ta ghi ở trển $5$ hay là $50$ cũng như nhau ha. Rồi vậy là mới có hai câu, thêm câu nữa.

[18:40] **Giảng viên:** Rồi, trong hai câu này các anh chị chọn câu nào? À, mạng học sâu là gì thì vẽ cái hình minh họa thôi, sau đó liệt kê cái tên nào mà các anh chị biết gọi là mạng học sâu. Hay là có hai cái vector đó rồi hỏi tính tương đồng với lại tính độ đo khoảng cách?

[19:01] **Giảng viên:** Rồi chọn cái nào?

[19:04] **Học viên:** Cả hai.

[19:05] **Giảng viên:** Ờ đó là bạn chọn cả hai. Rồi, ví dụ như chị Yến chọn câu nào chị? Hay là cả hai? Cả hai câu đó thi vẫn được đúng không? Rồi, chị Yến chọn cả hai. Tôi không có ép nha.

[19:21] **Giảng viên:** Rồi vậy thôi, mỗi câu là cứ là $5$ điểm. Ơ xin lỗi, ờ...

[19:28] **Học viên:** $4$ câu $2,5$.

[19:30] **Giảng viên:** Ờ đó, là tổng $10$ điểm. $10$ điểm đó thì mình làm đâu đó khoảng là $8$ điểm đi. Làm được $4$ điểm, môn học, đồ án mình làm $8$ điểm nữa thì coi như điểm thi cỡ khoảng $8$ điểm chắc được. Điểm giữa...

---

### 12. Điều kiện qua môn, lịch thi & Kinh nghiệm viết bài báo nghiên cứu (`20:04` – `25:26`)

[20:04] **Giảng viên:** Thì cái này có ai rớt không? Có. Thứ nhất là... ờ... các anh chị ờ... hỏng đi thi thì chắc chắn là rớt rồi. Ờ... hoặc là các anh chị không báo cáo đồ án cũng chắc chắn rớt luôn. Đúng không? Thiếu một trong hai. Tại vì tỷ lệ 50%. Không có cái chuyện mà... bỏ một cái mà đậu đâu.

[20:28] **Giảng viên:** Vì nếu mà ai mà bỏ một cái thì [không rõ] trừ điểm lại cho nó rớt luôn chứ... để chi năm điểm, thì nó cũng hỏng đậu, đúng không?

[20:37] **Giảng viên:** Đó, thì muốn mà hỏng có muốn đậu môn này, nếu các anh chị suy nghĩ lại nói thôi bỏ đi, thì ờ... các anh chị không làm đồ án hoặc là các anh chị không đi thi, thì các anh chị sẽ bỏ.

[20:49] **Giảng viên:** Nếu ai đó muốn... bận công tác gì đó mà thi ngày khác thì nhớ báo cho cái cô là cô gì nãy tự nhiên quên... cô Kim Cương. [không rõ] cũng có chị thi... có người thi lại ngày khác tại vì ngày thi đó các anh chị bận á. Ờ... thì có trường hợp đó.

[21:13] **Giảng viên:** Rồi nếu cái ngày báo cáo mà các anh chị có bận gì đó thì các anh chị cũng phải báo trước để... sắp xếp sau cái tuần thi đó mình sẽ báo cáo online hay gì đó. Đúng không?

[21:27] **Giảng viên:** Rồi, các anh chị còn hỏi gì về cái... thi kết thúc không ạ? Các anh chị chọn vậy thì mai mốt mình sẽ... lấy trên đó mình chọn lại thôi. Rồi đó, là đề thi hồi tháng 11 năm 2026 ha.

[21:44] **Giảng viên:** Thì ghi vậy, tại vì đề trước là tháng 5. Này cũng nghĩa là tháng 11 tới tháng 12, chắc là tháng 12 sẽ thi.

[21:51] **Giảng viên:** Nhớ nói cô Kim Cương sắp cái đợt thi trước Tết nha, để thôi á... cổ hay quên lắm nha. Nói lại các anh chị ha, cô Kim Cương hay quên lắm nha. Nên... để ý.

[22:04] **Giảng viên:** Biết cô Kim Cương mà đúng không? Liên quan đến vụ làm luận văn hay gì đó là hỏi cô [không rõ], liên quan đến điểm với lại thi cử thì hỏi cô Kim Cương. Rồi vậy thôi. Có anh chị nào còn hỏi gì nữa không?

[22:24] **Giảng viên:** Có dễ hiểu không?

[22:34] **Giảng viên:** Rồi cái này á thì... mang tính chất là... giới thiệu với lại khoe, chứ hỏng có gì. Ví dụ... anh này đi ha... hỏng biết mã số là 25 là... 25 là khóa trước hả?

[22:47] **Giảng viên:** Rồi, anh này ảnh làm đồ án đúng không? Đồ án môn học. Sau khi ảnh làm đồ án môn học xong, ảnh muốn ờ... làm cái... luận văn theo hướng nghiên cứu. Ok, [không rõ]. Rồi viết cái bài báo submit đi, thì ảnh làm bài đó ảnh thực nghiệm trên ba dataset đúng không ạ? Thường thì mình hay làm trên khoảng là ba, có khi làm hai. Thì khi mình làm trên đây xong rồi, mình submit lên kết quả thì chỉ cần cái kết quả của mình nó có tốt hơn kết quả trước chút xíu thôi.

[23:17] **Giảng viên:** Ở đây là ảnh dựa trên cái bài ICCV năm 2025, đúng không? Đó là lý do mới kêu các anh chị đi tham khảo cái bài báo đó đó. Thì ờ... sau đó mình sẽ công bố ra kết quả. Ờ thì nếu mà cùng làm cái weakly-supervised á, thì cái của mình tốt hơn cái người ta chút xíu nè, đúng không? Tốt hơn chút xíu được rồi chứ giờ muốn tốt hơn gì nữa.

[23:38] **Giảng viên:** Thì hôm trước có nói rồi đó, các anh chị đừng có đi dại dột so sánh với cái bài 2026 tại vì mình dựa trên bài này để mình làm, thì mình lấy cái này mình so thôi. Chớ lỡ như á... ở năm 2026 có cái nhóm nào đó công bố cái bài đó luôn rồi, thì cái ờ... mình làm mình so vô năm 2026 cái mình hỏng lại người ta thì thôi mình bỏ [không rõ] cái dòng đó đi, [không rõ] để cái dòng đó vô. Hiểu không? Rồi thì lúc đó khi review á, thì người ta sẽ nói là ừ cái của tui nè là tốt hơn cái baseline đang tham khảo nè là được rồi.

[24:05] **Giảng viên:** Còn mấy cái ở trên á là tại vì nó không có cùng cái họ đúng không? Nhưng tại sao mình làm cái bảng này nhiều vậy? Làm bảng nhiều vậy để cho nó đẹp thôi, chứ mình làm cái bảng chỉ có hai dòng này thì... bị reject là chắc cú.

[24:18] **Giảng viên:** Đúng không? Đó thì ý là, ý là nói là... cái dataset này có thể giải nhiều phương pháp là: supervised, semi-supervised, unsupervised hoặc là weakly-supervised. Nếu như giải bằng supervised thì có cái ông nào đó ổng làm rất là tốt, nhưng tôi làm weakly-supervised chứ tôi đâu có làm supervised đâu nên tôi đâu có so với ổng chi, đúng không? Đúng không ạ?

[24:40] **Giảng viên:** Ý là vậy, ý là mình tách ra cái nhóm là mình làm weakly-supervised, còn ở trên là supervised. Thì khi làm supervised có nghĩa là cái nhãn nó đầy đủ rồi thì cái độ chính xác nó khá là cao. Thì trong năm 2026 có cái ông CVPR kìa, ổng công bố ổng nói là làm vậy, mình lấy này mình đọ với ổng sao mình đọ được. Đúng không? Cho nên là tôi không có... làm theo cái ông đó được, tôi sẽ làm theo cái kiểu weakly-supervised.

[25:03] **Giảng viên:** Thế thì khi tôi hiển thị ra cái bảng này có nghĩa là... so với mấy cái phương pháp trước... Này mình copy từ bài báo khác ra mình chịu khó mình gõ lại thôi, đúng không? Thì để chi? Để cho cái bài mình nó có cái kết quả... khá là đẹp, vậy thôi. Mà thật ra là chỉ nhỉnh hơn thằng này thôi, đúng không?

[25:22] **Giảng viên:** Đó, thí dụ vậy, đó là cái kỹ thuật thôi chứ không có biết [không rõ] nha. Rồi...
