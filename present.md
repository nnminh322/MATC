# Kịch bản trình bày Paper MATC (Modality-Aware Ticket Calibration)

---

## 1. Bối cảnh & Research Gap: Bất đối xứng trong Continual VLM RLVR

Trong Continual Learning (CL) không lưu dữ liệu cũ (*replay-free*) cho VLM dưới RLVR, một thực hành rất phổ biến là **đóng băng (freeze) toàn bộ ViT** và chỉ huấn luyện LLM, bởi vì mở ViT theo cách thông thường gây quên (*catastrophic forgetting*) nặng hơn rất nhiều so với chỉ cập nhật LLM.

Tuy nhiên, dù phần Vision đã được pretrain và align tốt với ngôn ngữ, khi gặp task mới chứa những **chi tiết thị giác đặc trưng cục bộ** mà ViT gốc phân biệt chưa tốt (như ký hiệu hình học tinh vi, chữ nhỏ trong ảnh, đặc trưng ảnh y khoa hay thuộc tính tổ hợp mới), việc đóng băng cứng ViT sẽ tạo ra một **trần thích nghi cứng** khiến mô hình không thể học lên nổi.

khi đi sâu vào các nghiên cứu mà huấn luyện CL cho VLM thì tồn tại một phát hiện research gap:
* **Nhánh Vision cần chọn lọc tham số khắt khe nhất:** Một bức ảnh chứa mật độ thông tin rất dày đặc (đồng thời vật thể, chữ viết, màu sắc, hình học, bố cục không gian), và ViT vốn **đã được pretrain tương đối tốt** để mã hóa toàn bộ thông tin đó *độc lập với câu hỏi* thành biểu diễn dùng chung cho mọi task. Trong khi đó, câu hỏi ở task mới chỉ giám sát một lát cắt rất nhỏ. Vì phần lớn năng lực thị giác nền đã tốt sẵn và được chia sẻ chung, mọi cập nhật thiếu chọn lọc rất dễ làm xê dịch các chiều biểu diễn không được hỏi tới ($\Pi_\perp$), phá vỡ kiến thức nền đã pretrain và gây quên dây chuyền sang toàn bộ các task cũ. Chính vì vậy, nhánh Vision đòi hỏi sự **chọn lọc thông tin và tham số cực kỳ khắt khe** (chỉ tinh chỉnh đúng lát cắt cục bộ đang thiếu).
* **Nhưng nhánh Vision lại nhận tín hiệu học kém tin cậy nhất:** Trong RLVR, toàn bộ chuỗi suy luận (CoT) và phần thưởng đều nằm ở đầu Text, kéo theo hai tầng suy biến của tín hiệu trước khi chạm tới ViT:
  1. *Lan truyền ngược xa và suy hao tín hiệu:* Để quay về ViT, tín hiệu phần thưởng phải truyền ngược xuyên qua toàn bộ hàng chục tầng giải mã của LLM và khối chiếu (projector), nên vừa bị lệch thang đo, suy yếu độ lớn vừa tích lũy nhiễu loạn mạnh hơn nhiều so với các trọng số nằm gần đầu ra Text.
  2. *Bất đối xứng thông tin ở cấp token:* Trong một chuỗi CoT dài hàng trăm token, **chỉ có một số ít text token thực sự truy cập vào không gian biểu diễn ảnh** (tại những bước đọc hình, đọc chữ hay đối chiếu chi tiết thị giác); phần lớn các token còn lại là lập luận ngôn ngữ hoặc biến đổi ký hiệu thuần văn bản. Tuy nhiên, vì cơ chế softmax attention không bao giờ triệt tiêu hoàn toàn về $0$, hàng trăm token không dùng ảnh này vẫn rò rỉ gradient nhiễu ngược về các token ảnh, **pha loãng tín hiệu thật** và kéo tụt tỷ số tín hiệu trên nhiễu (SNR).
* **Hệ quả dưới bộ tối ưu Adam:** Khi tỷ số tín hiệu trên nhiễu (SNR $\rho$) rất thấp, lợi ích học mới tiến về $0$, nhưng Adam vẫn chuẩn hóa nhiễu thành bước nhảy có sàn phương sai $\eta^2 N > 0$ (*random walk*). Kết quả là mô hình **học mới gần như bằng $0$ nhưng lại đẩy trôi biểu diễn ảnh cũ** — tệ hơn cả việc đóng băng ViT.
* **Điểm mù ở đầu task mới:** Gradient ở đầu task còn bị lọc qua cách đọc ảnh *cũ* của LLM. Do đó, các kênh đang giữ đặc trưng của task cũ (không bị hỏi tới) lẫn các kênh tiềm ẩn cần cho task mới (nhưng LLM chưa biết chú ý tới) đều cho gradient gần bằng $0$, khiến mọi phép chọn tham số một lượt ở đầu task đều thất bại.

---

## 2. Định vị vùng cần tinh chỉnh trên Vision: Các kênh MLP cục bộ

Từ cấu trúc của VLM, không cần và không nên mở toàn bộ ViT hay khối chiếu:
* **Khóa cứng vĩnh viễn** `patch_embed`, toàn bộ `ViT Self-Attention` và `Projector/Merger` để giữ nguyên cách trộn không gian toàn cục và hệ quy chiếu align ảnh–ngôn ngữ đã học từ pretrain.
* **Chỉ chọn lọc trên từng kênh (channel) của khối MLP trong ViT:** Trong Transformer, các lớp MLP hoạt động như tập hợp các bộ dò đặc trưng cục bộ độc lập nhau theo kiểu *key–value memory*. Mỗi kênh $q$ gom trọn **hàng vào (`W_in` + bias)** — quyết định phát hiện chi tiết thị giác cục bộ nào — cùng **cột ra (`W_out`)** — quyết định ghi đặc trưng đó vào vector ảnh.

$\Rightarrow$ Bài toán chuyển thành: **cần một quy trình và bộ thước đo chính xác để xác định đúng vài kênh MLP nào của ViT thực sự đáng tinh chỉnh cho task mới, và khóa chết phần còn lại.**

---

## 3. Phương pháp đề xuất: MATC (Modality-Aware Ticket Calibration)

Tận dụng nền tảng chọn mạng con thưa (*ticket*) của hướng IAT cho nhánh Text, MATC tách quá trình học mỗi task $t$ thành **quy trình phân tầng 2 giai đoạn**, đặt một bước **rollout hiệu chuẩn trung gian riêng cho Vision** kèm bộ lọc tín hiệu sạch và cổng an toàn:

```text
Đầu task t
  │
  ├─► [Bước 1: Nhánh Text — kế thừa IAT]
  │     Rollout thử lần 1 ──► Chọn ticket Text (kênh MLP của LLM)
  │     Train thật chỉ ticket Text trong T_0 bước (ViT vẫn khóa)
  │     ⇒ Mục đích: LLM thích nghi định dạng & xoay "bộ lọc đọc ảnh" sang hướng mới
  │
  ├─► [Bước 2: Rollout trung gian & Lọc token nhìn ảnh cho Vision]
  │     Rollout thử lần 2 tại trạng thái LLM đã thích nghi
  │     Thêm 1 lượt forward (không backward) trên ảnh đã làm phẳng Z̄_v(I)
  │     ⇒ Đo độ nhạy ảnh từng token δ_msu → Gán trọng số mềm w^vis (triệt tiêu token thuần văn bản)
  │     ⇒ Chạy backward có trọng số để lấy gradient "sạch" về từng kênh MLP của ViT
  │
  ├─► [Bước 3: Chấm điểm kênh Vision (Gain − λ·Cost kép) & Cổng an toàn]
  │     • Gain: dự báo mức giảm loss dưới bước nhảy Adam (chia đôi batch A/B không chệch)
  │     • Cost kép: Fisher hành vi cũ (Ω^π) + Độ nhạy Jacobian biểu diễn ảnh (Ω^Z)
  │     • Safe Gate: so sánh trực tiếp trên tập ảnh giữ riêng; không đủ lời ⇒ mở 0 kênh (Frozen-ViT)
  │
  └─► [Bước 4: Train chung thưa & Cập nhật thống kê không replay]
        Train RLVR chung trên (ticket Text ∪ ticket Vision), khóa tuyệt đối phần còn lại
        Xong task: cập nhật (Ω^π, Ω^Z) và xóa hết dữ liệu cũ
```

### Diễn giải nhanh 3 điểm then chốt ở Bước 2 & Bước 3 (phần khó và đắt giá nhất)

1. **Làm sạch tín hiệu bằng 1 lượt `forward` tìm text token thực sự "nhìn" vào ảnh:**
   * Vì nghịch lý ở mục 1, tác giả cần biết chính xác **text token nào trong chuỗi trả lời đang thực sự dựa vào ảnh** để không lấy nhiễu từ hàng trăm token suy luận thuần chữ.
   * Cách làm rất gọn: thay mọi token ảnh bằng vector trung bình không gian của chính bức ảnh đó ($\bar{Z}_v(I)$, xóa sạch chi tiết hình dạng) rồi chạy **thêm 1 lượt `forward` không cần `backward`**.
   * Đo độ chênh lệch log-xác suất $\delta_{msu}$ giữa ảnh thật và ảnh làm phẳng: token thuần văn bản gần như không đổi ($\delta \approx 0 \rightarrow$ bị triệt tiêu trọng số), còn token nhìn vào ảnh bị lệch mạnh ($\delta$ lớn $\rightarrow$ giữ trọng số cao). Sau đó mới chạy `backward` có trọng số về ViT để thu gradient sạch.

2. **Chấm điểm kênh bằng lãi ròng `Gain − λ·Cost` (với `Cost` kép đặc thù cho Vision):**
   * **`Gain` (lợi ích học mới):** Chia tập rollout hiệu chuẩn thành hai nửa độc lập $A, B$ rồi lấy tích vô hướng chéo giữa gradient sạch và bước nhảy Adam thực tế. Kênh chỉ có nhiễu có kỳ vọng `Gain = 0`, ngăn mở nhầm kênh gây random-walk.
   * **`Cost` kép (rủi ro quên cũ, không lưu dữ liệu):**
     * Giống nhánh Text, giữ **Fisher hành vi cũ ($\Omega^\pi$, kiểu EWC)** để phạt các trọng số làm lệch câu trả lời của task cũ.
     * Riêng nhánh Vision **cộng thêm độ nhạy Jacobian của chính đầu ra ảnh ($\Omega^Z$)** — ước lượng siêu nhẹ chỉ chạy qua ViT bằng chiếu ngẫu nhiên Rademacher (mỗi kênh chỉ lưu đúng 1 số thực). $\Omega^Z$ bảo vệ cả những đặc trưng ảnh nền mà các câu hỏi cũ chưa từng hỏi tới (kể cả ngay ở task đầu tiên khi $\Omega^\pi = 0$).

3. **Lịch `Text-First` + Cổng chọn lọc an toàn (`Safe Selective Gate`):**
   * Train ticket Text trước $T_0$ bước (nằm ngay trên quỹ đạo học thật, không bỏ phí bước nào) giúp LLM biết cách nhìn vào chi tiết ảnh mới trước khi chấm kênh ViT, đánh thức đúng các kênh tiềm ẩn bị mù ở đầu task.
   * Không ép mở ViT ở mọi task: ứng viên ticket Vision được kiểm định ghép cặp trên một tập cụm ảnh giữ riêng (`gate`) so với phương án chỉ tiếp tục train Text. Nếu mở ViT không tạo ra cải thiện được xác thực, cổng đóng lại $\implies$ **tự động thu về `Frozen-ViT`** an toàn.

---

## 4. Chốt lại 3 Đóng góp cốt lõi của Paper

1. **Phân tích cơ chế bất đối xứng trong Continual RLVR:** Lý giải bằng mô hình giao diện ảnh–ngôn ngữ và sàn nhiễu của Adam vì sao mở ViT ngây thơ gây quên nặng hơn đóng băng ViT và vì sao hiệu chuẩn một lượt ở đầu task bị mù.
2. **Bộ thước đo hiệu chuẩn riêng cho kênh MLP của Vision:** Kết hợp lọc trọng số token nhìn ảnh qua 1 lượt `forward` ($\delta_{msu}$), ước lượng `Gain` chia đôi theo bước nhảy Adam, và chi phí quên kép ($\Omega^\pi + \Omega^Z$) không cần replay.
3. **Quy trình phân bổ 2 tầng `Text-First` kèm Cổng an toàn:** Mở đường bằng ticket Text trước rồi mới hiệu chuẩn và kiểm định mở khóa chọn lọc kênh ViT, bảo toàn khóa cứng tuyệt đối ngoài ticket và tự động quay về `Frozen-ViT` khi không cần cập nhật thị giác.
