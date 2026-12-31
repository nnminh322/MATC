# Khi nào lịch sử thích nghi của Text giúp chọn đúng ticket Vision?

**Chọn nhóm tham số thị giác trong học liên tục bằng RLVR khi cách LLM sử dụng ảnh còn thay đổi**  
Đề xuất nghiên cứu · Phiên bản 5 · 15/12/2026

## Tóm tắt

Một biểu diễn ảnh có thể phục vụ nhiều câu hỏi, trong khi phần thưởng cho một câu trả lời chỉ phản ánh phần bằng chứng mà chính sách hiện tại đã sử dụng. Nếu LLM chưa biết khai thác một hướng thay đổi của biểu diễn ảnh, gradient rollout có thể khiến nhóm ViT tạo ra hướng ấy bị đóng băng suốt task. Hiệu chuẩn lại sau khi LLM học một thời gian là đối chứng tự nhiên và có thể đã đủ. Khoảng trống còn lại xuất hiện khi **thứ tự các nhóm Vision tiếp tục thay đổi sau thời điểm khóa ticket**.

Chúng tôi đề xuất giữ nguyên ViT trong đoạn đầu học Text, rồi đo giá trị của các bước cập nhật Vision ở cả đầu và cuối đoạn này. Tại cùng một mức lợi ích hiện tại, một nhóm có thể đã hữu ích từ đầu, trong khi một nhóm khác vừa trở nên hữu ích khi LLM thay đổi cách đọc ảnh. Nếu xu hướng này kéo dài, nhóm thứ hai có thể vượt lên trong những bước tiếp theo. Chúng tôi xây dựng một điểm đo phần lợi ích mới xuất hiện, suy ra cách dự báo lợi ích ở một chân trời ngắn và kiểm tra các ticket ứng viên bằng huấn luyện RLVR thật. Phương pháp chỉ sử dụng ảnh, câu hỏi, chính sách và verifier sẵn có.

Chúng tôi chứng minh một cận sai số cho phép ước lượng giá trị mới xuất hiện và một điều kiện đủ để lịch sử giúp chọn ticket tốt hơn hiệu chuẩn muộn. Chúng tôi cũng đưa ra trường hợp lịch sử gây sai khi xu hướng bão hòa. Thí nghiệm chính sẽ so sánh hai bộ chọn có cùng checkpoint Text, cùng số ticket được thử và cùng chi phí tính toán. **Đây là đề xuất và kết quả phân tích trên mô hình minh họa. Hiệu quả trên VLM thực chưa được xác nhận.**

## 1. Vấn đề nghiên cứu

### 1.1. Bất đối xứng giữa biểu diễn dùng chung và giám sát theo câu hỏi

Giả sử một ảnh chứa một vật thể nhỏ, chữ viết và quan hệ vị trí giữa các vật thể. Câu hỏi nhận dạng vật thể có thể được trả lời mà không cần đọc chữ hay xác định vị trí chính xác. Nếu ViT mã hóa ảnh độc lập với câu hỏi, một lần cập nhật ViT thay đổi cùng tập token ảnh được cung cấp cho cả ba loại câu hỏi. Mỗi câu hỏi lại chỉ đánh giá một phần tác động đó.

Trong đề xuất này, *modality mismatch* là sự bất đối xứng về **độ phủ và thời điểm xuất hiện của tín hiệu học**. ViT cung cấp đặc trưng có thể dùng lại. LLM chọn bằng chứng theo câu hỏi và lịch sử sinh, sau đó tạo chuỗi được verifier chấm. Những token dẫn dắt chung có thể đóng góp nhiều vào biến thiên của ước lượng gradient, dù chỉ vài quyết định sinh thực sự phụ thuộc ảnh. Đường truyền ngược dài tự nó không chứng minh gradient luôn suy hao.

Bất đối xứng này có hai hệ quả cần kiểm tra trong học liên tục không replay.

- **Khả năng học mới.** Nếu LLM chưa dùng một loại bằng chứng, một nhóm ViT có khả năng làm bằng chứng ấy hữu ích hơn có thể nhận gradient rất nhỏ. Việc khóa nhóm từ đầu khiến nó không còn cơ hội học khi cách suy luận thay đổi.
- **Khả năng giữ kiến thức cũ.** Những hướng biến đổi thị giác không được câu hỏi mới kiểm tra vẫn có thể ảnh hưởng đến câu hỏi cũ. Mở thêm Vision có chi phí cơ hội về số trọng số được phép học và rủi ro làm trôi biểu diễn.

Việc LLM thích nghi trước có giúp ích hay không và nhánh nào gây quên nhiều hơn là câu hỏi thực nghiệm. LLM cũng có thể làm mất khả năng dùng ảnh khi ViT cố định.

### 1.2. Ba nguyên nhân khiến rollout xếp một nhóm ViT quá thấp

| Nguyên nhân | Dấu hiệu cần tìm | Đối chứng có thể giải quyết |
|---|---|---|
| Lệch thang giữa hai nhánh | Nhóm Vision biến mất khi xếp chung với Text | Tách ngân sách, chuẩn hóa trong từng nhánh và từng tầng |
| Nhiễu lấy mẫu, ít chuỗi có chênh lệch thưởng | Thứ tự thay đổi mạnh khi đổi seed hoặc batch | Tăng rollout, dùng prompt độc lập để kiểm tra hướng cập nhật |
| Cách LLM đọc ảnh thay đổi trong lúc học | Một can thiệp ViT cố định có lợi ích khác nhau trước và sau khi chỉ học Text | Đo tại hai trạng thái Text, rồi kiểm tra xem phần thay đổi có dự báo được giá trị tương lai hay không |

Chúng tôi tập trung vào hàng cuối. Dù ước lượng hoàn hảo gradient của chính sách đầu task, ta vẫn chưa quan sát được độ nhạy của một chính sách đã học cách sử dụng bằng chứng khác. Trong khi đó, một đầu dò độc lập có thể tự học cách đọc một hướng mà projector và LLM không bao giờ khai thác. Vì thế, phép đo chính dùng reward của chính VLM sinh tự do. Đầu dò dự đoán đáp án chỉ còn vai trò đối chứng.

### 1.3. Tại sao cần so với hiệu chuẩn lại sau khi Text thích nghi?

Đặt $T$ là thời điểm kết thúc đoạn chỉ học Text. **Hiệu chuẩn muộn** có quyền quan sát checkpoint tại $T$, sinh rollout mới, thử cùng bước optimizer và chọn nhóm có lợi ích tức thời cao nhất. Khi chỉ cần tối ưu một bước nhỏ với Text cố định, ước lượng chính xác lợi ích tại $T$ là một tiêu chí rất mạnh. Việc biết một nhóm đã từng yếu không tự làm nhóm ấy tốt hơn.

Khác biệt xuất hiện vì ticket thường được giữ qua nhiều bước, trong khi Text vẫn học. Hai nhóm có thể có lợi ích gần nhau ở $T$ nhưng đi tới mức đó theo hai quá trình khác nhau. Một nhóm đã ổn định. Nhóm kia đang được LLM khai thác ngày càng nhiều. Nếu xu hướng kéo dài đủ lâu, thứ tự ở $T$ sẽ đảo trước khi kết thúc giai đoạn sử dụng ticket. Nếu xu hướng dừng lại, hiệu chuẩn muộn có thể thắng vì tránh ngoại suy và dùng được nhiều mẫu hơn tại $T$.

> **Câu hỏi trung tâm.** Sau khi đã biết giá trị cập nhật tại $T$, lịch sử thay đổi cách đọc ảnh có giúp dự đoán nhóm ViT nào sẽ đem lại reward cao hơn sau $H$ bước học chung, với cùng chi phí và mức quên chấp nhận được hay không?

| Khoảng trống | Quyết định thiết kế | Phép kiểm tra |
|---|---|---|
| Tín hiệu ban đầu có thể chưa phản ánh cách LLM sẽ đọc ảnh | Học Text trước, luôn cho toàn bộ nhóm Vision cơ hội được chấm lại | So chọn sớm với chọn muộn tại cùng lịch học |
| Một checkpoint chưa cho biết xu hướng | Đo cùng bước Vision ở hai trạng thái và so cả với hướng tốt nhất ban đầu | Kiểm tra tác động chéo Vision–Text và giá trị dự báo sau khi khớp điểm muộn |
| Lợi ích mới xuất hiện có thể vẫn thấp hơn lợi ích đã có | Giữ ứng viên theo điểm muộn, tạo thêm ứng viên theo lịch sử | So chất lượng danh sách với số vị trí dự tuyển bằng nhau |
| Ngoại suy có thể sai khi hai nhánh cùng cập nhật | Cho các mask học thử từ cùng checkpoint và chọn theo reward độc lập | Tách tác dụng của lịch sử khỏi tác dụng của thử thêm mask |
| Mở ViT có thể làm mất chức năng không được task mới giám sát | Giữ cùng giới hạn thay đổi theo lịch sử trong tất cả đối chứng cơ chế | So mức quên ở cùng mức tiếp thu và cùng ngân sách |

### 1.4. Đóng góp dự kiến

1. **Nhận diện cơ chế.** Định nghĩa giá trị cập nhật Vision mới xuất hiện sau khi Text thích nghi và phân biệt nó với lợi ích tức thời. Đo tác động chéo trên reward bằng can thiệp giữ nguyên thay đổi ViT.
2. **Chọn tham số.** Sử dụng cả lợi ích hiện tại và thay đổi đã quan sát để đề xuất một tập nhỏ ticket cho giai đoạn học chung. Nêu điều kiện đảo thứ hạng và cận sai số do ngoại suy, độ cong và đồng thích nghi.
3. **Kiểm định.** Thiết kế thí nghiệm tách ba nguyên nhân có thể cải thiện kết quả, gồm chờ Text thích nghi, sử dụng lịch sử và thử nhiều ticket. Kiểm tra cả trường hợp mask ngẫu nhiên đã đủ tốt.

## 2. Vị trí so với nghiên cứu liên quan

**Bất đối xứng giữa hai nhánh.** [AIM](https://arxiv.org/abs/2604.14779) nghiên cứu masking bất đối xứng trong continual VQA, nhấn mạnh độ dễ tổn thương của projector. [Zhang và cộng sự](https://arxiv.org/abs/2610.23983) quan sát trong các môi trường agent rằng độ chính xác của đầu dò ViT khá ổn định trong khi LLM thay đổi mức sử dụng token ảnh sau RL. Hai kết quả thúc đẩy đối chứng mở riêng giao diện và giữ ViT cố định. Chúng chưa cho biết nhóm ViT nào sẽ hữu ích sau khi Text học.

**Phụ thuộc thị giác và phân bổ tín hiệu học.** [VDA](https://arxiv.org/abs/2608.26095) khai thác sự không đồng đều về phụ thuộc ảnh giữa các token trong continual post-training. [VEPO](https://arxiv.org/abs/2606.03937) kết hợp độ nhạy thị giác với entropy để điều chỉnh việc chọn token khi học bằng RL. Đề xuất này chọn **nhóm tham số Vision** và xét thay đổi của giá trị cập nhật qua các trạng thái Text. So với chọn token nhạy ảnh là cần thiết để loại giải thích rằng toàn bộ lợi ích đến từ giảm nhiễu rollout.

**Ticket và học liên tục.** [Gradient-based Parameter Selection](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhang_Gradient-based_Parameter_Selection_for_Efficient_Fine-Tuning_CVPR_2024_paper.pdf) minh họa cách chọn tham số bằng gradient. [Multiple Ticket Hypothesis](https://arxiv.org/abs/2602.01599) cho thấy các mask ngẫu nhiên rất khác nhau có thể đạt kết quả tốt trong các thiết lập RLVR đã thử. [CPO](https://arxiv.org/abs/2607.04364) nghiên cứu quên khi thích nghi VLM liên tục bằng RLVR và hạn chế dịch chuyển tham số trong điều kiện không replay. Đóng góp cần chứng minh ở đây là giá trị tăng thêm của thông tin trước $T$ đối với lựa chọn Vision **sau khi đã kiểm soát** checkpoint muộn, mask Text, cơ chế bảo vệ và số lần huấn luyện thử.

## 3. Từ cách đọc ảnh đến giá trị của một ticket

### 3.1. Thiết lập và mục tiêu thật

Xét chuỗi task có ranh giới đã biết. Với task hiện tại, thuật toán nhận checkpoint, thống kê theo nhóm từ các task đã kết thúc, ảnh $I$, câu hỏi $Q$ và verifier $r$ có sẵn. Chỉ verifier cần truy cập đáp án nếu giao thức yêu cầu. Không cung cấp nhãn vùng ảnh, thuộc tính trung gian, lời giải mẫu hay tên task cho bộ chọn Vision.

Ký hiệu $v$ là dịch chuyển tham số ViT so với đầu task, $\ell$ là trạng thái tham số LLM. $Z_v(I)$ gồm các token tại tất cả đầu ra ViT đưa vào giao diện thị giác. Gộp các phép chiếu cố định vào chính sách $\pi_\ell$. Reward kỳ vọng khi sinh tự do là

$$
J(v,\ell)=\mathbb E_{I,Q}\mathbb E_{Y\sim\pi_\ell(\cdot\mid Z_v(I),Q)}
[r(I,Q,Y)] .
\tag{1}
$$

Một ticket là tập nhóm trọng số được phép thay đổi. Các nhóm ngoài ticket vẫn tham gia suy luận. Gọi $L$ là mask Text, $S$ là mask Vision và $c_g$ là số trọng số trong nhóm. Giới hạn tổng là $c(L)+c(S)\le K$ với $c(S)=\sum_{g\in S}c_g$. Để so thứ hạng bên trong Vision, trước hết giữ $L$ và ngân sách Vision cố định.

Sau $T$ bước đầu chỉ học Text, tất cả ứng viên xuất phát từ $(0,\ell_T)$ với cùng trạng thái optimizer. Ký hiệu $(v_H^S,\ell_H^S)$ là kết quả của $H$ bước học chung tiếp theo với mask $S,L$. Nhánh tham chiếu giữ nguyên ViT và chỉ học cùng mask $L$, thu được $(0,\ell^0_{T+H})$. Đặt

$$
V_H(S)=\frac{J(v_H^S,\ell_H^S)-J(0,\ell^0_{T+H})}{H}.
\tag{2}
$$

Đây là **lợi ích ở checkpoint cuối đoạn thử**, chia cho $H$ để cùng thang với một bước. Không cộng reward dọc quỹ đạo. Khi cố định ngẫu nhiên huấn luyện, (2) so các checkpoint cụ thể. Khi đánh giá thuật toán, lấy trung bình trên các lần chạy ghép cặp. Ngoài $V_H$, cần đo điểm khi học xong cả task và sau các task kế tiếp.

### 3.2. Một nhóm có thể bị bỏ sót dù ước lượng rollout ban đầu chính xác

Trong đoạn chỉ học Text, đặt $J_t(v)=J(v,\ell_t)$, $p_{t,g}=\nabla_{v_g}J_t(0)$, $D_g(I)=\partial Z_v(I)/\partial v_g|_{v=0}$. Gọi $e_t(I,Q)$ là gradient của reward kỳ vọng có điều kiện theo $Z$ tại $Z_0(I)$. Khi đạo hàm đổi được với kỳ vọng, quy tắc dây chuyền cho

$$
p_{T,g}-p_{0,g}
=\mathbb E_{I,Q}\left[D_g(I)^\top\big(e_T(I,Q)-e_0(I,Q)\big)\right].
\tag{3}
$$

$D_g$ giữ nguyên do ViT cố định. Nếu thay đổi token mà nhóm $g$ có thể tạo ra ban đầu trực giao với tín hiệu từ decoder, rồi trở nên cùng hướng sau khi LLM học, $p_{0,g}$ có thể bằng 0 trong khi $p_{T,g}$ lớn. Khi đó tăng số rollout tại thời điểm 0 chỉ ước lượng số 0 chính xác hơn.

Đẳng thức (3) tách sự thay đổi ở nhánh đọc ảnh khỏi thay đổi của chính bộ mã hóa. Nó chưa xác định nội dung mà LLM đã học. Thay đổi độ tự tin, phân phối tiền tố khi sinh hay cách định dạng câu trả lời cũng có thể làm $e_t$ đổi. Phần 6 kiểm tra riêng mức phụ thuộc vào ảnh.

### 3.3. Phân biệt nhóm đang tốt với nhóm vừa trở nên có ích

Tại $T$, dùng một batch độc lập để optimizer đề xuất bước Vision $d_g$ cho từng nhóm. Bước này bao gồm learning rate, trạng thái optimizer và giới hạn dịch chuyển. Giữ nguyên $d_g$ khi so hai thời điểm. Đặt $r_g=\|d_g\|_2$, $d_S$ ghép các bước trong $S$ và bằng 0 ở ngoài. Định nghĩa

$$
A_t(u)=J_t(u)-J_t(0),\qquad
\mathcal C_S=\{u:u_{-S}=0,\ \|u_g\|_2\le r_g,\ g\in S\}.
$$

Một phép đo chặt cho phần lợi ích mới xuất hiện là

$$
\Psi(S)=A_T(d_S)-\max_{u\in\mathcal C_S}A_0(u).
\tag{4}
$$

Vì $0$ và $d_S$ cùng thuộc $\mathcal C_S$, nếu $\Psi(S)>0$ thì $A_T(d_S)>0$ và $A_T(d_S)>A_0(d_S)$. So với bước tốt nhất ban đầu giúp tránh gọi một nhóm là mới hữu ích chỉ vì lần thử đầu tiên chọn sai dấu. Một nhóm vốn tốt và đang tốt hơn nữa cũng có thể đạt $\Psi>0$. Để kết luận có điểm mù ban đầu, cần thêm bằng chứng ở §6.2.

**Mệnh đề 1 — Điểm theo nhóm cho phần lợi ích mới.** Giả sử các nhóm rời nhau, $d_g$ không phụ thuộc các nhóm khác được chọn, và gradient theo $v$ của $J_t$ là $L_t$-Lipschitz trong vùng thử. Đặt

$$
\underbrace{q_g=\langle p_{T,g},d_g\rangle}_{\text{giá trị tức thời tại }T},
\qquad
\underbrace{s_g=q_g-r_g\|p_{0,g}\|_2}_{\text{phần lợi ích mới ở bậc nhất}} .
\tag{5}
$$

Khi đó

$$
\left|\Psi(S)-\sum_{g\in S}s_g\right|
\le\frac{L_0+L_T}{2}\sum_{g\in S}r_g^2 .
\tag{6}
$$

*Chứng minh.* Tính trơn cho $|A_t(u)-\langle p_t,u\rangle|\le L_t\|u\|^2/2$. Tại $T$ áp dụng cho $d_S$. Tại 0, sai lệch giữa hai cực đại bị chặn bởi sai lệch lớn nhất trên $\mathcal C_S$. Cực đại tuyến tính trên tích các quả cầu là $\sum_g r_g\|p_{0,g}\|$. Cộng hai cận và dùng tính rời nhau của các nhóm.

Một bộ chọn muộn có thể tính $q_g$ từ checkpoint $T$. Để tính $s_g$ còn cần độ nhạy đầu task. Tuy nhiên, (6) chỉ xếp hạng **phần lợi ích mới**. Chưa có lý do từ (6) để khẳng định tối đa $s_g$ sẽ tối đa (2).

## 4. Khi nào lịch sử giúp chọn tốt hơn hiệu chuẩn muộn?

### 4.1. Lợi ích tức thời và lợi ích khi khóa mask qua nhiều bước

Xét nhánh tham chiếu tiếp tục chỉ học Text cho tới $T+H$. Với cùng $d_g$ đã xác định ở $T$, đặt

$$
z_g(t)=\langle\nabla_{v_g}J(0,\ell^0_t),d_g\rangle,
\qquad \ell^0_t=\ell_t\quad (0\le t\le T).
$$

$z_g(T)=q_g$. Sau $T$, $z_g(t)$ là đại lượng dùng để phân tích và kiểm định, không được đưa vào bộ chọn. Nếu giá trị của cùng bước Vision tiếp tục thay đổi gần tuyến tính trên đoạn ngắn, ngoại suy từ hai mốc cho

$$
z_g(T+H)\approx q_g+\frac HT\big(q_g-z_g(0)\big).
$$

Tại thời điểm 0, theo Cauchy–Schwarz, $z_g(0)\le r_g\|p_{0,g}\|$. Thay bằng cận trên này làm dự báo thận trọng hơn khi bước $d_g$ tình cờ ngược hướng gradient ban đầu. Chúng tôi đề xuất điểm

$$
\boxed{f_g=q_g+\beta s_g,\qquad \beta=H/T.}
\tag{7}
$$

Hệ số $H/T$ xuất phát từ thời điểm **cuối** đoạn cần dự báo. Phần tăng thêm chỉ có cơ sở khi xu hướng còn tiếp diễn. Nếu hướng gradient ban đầu quay mạnh, dùng chuẩn có thể phạt quá mức. Vì vậy thí nghiệm sẽ so (7) với ngoại suy trực tiếp dùng $z_g(0)$ và với việc chỉ dùng $q_g$.

**Quy tắc đảo hạng.** Hai nhóm $a,b$ cùng chi phí, $q_a<q_b$. Bộ chọn dự báo ưu tiên $a$ khi

$$
\beta(s_a-s_b)>q_b-q_a .
\tag{8}
$$

Một nhóm từng bị bỏ sót chỉ được ưu tiên khi phần tăng dự báo bù được chênh lệch hiện tại. Với $H/T$ nhỏ, hoặc các nhóm có cùng $s_g$, tác động của phần lịch sử lên thứ hạng giảm hoặc triệt tiêu. Nếu $p_{T,g}=0$ và optimizer không tạo bước, $f_g=0$. Phương pháp không nhận diện được hướng vẫn bị chặn ở cả hai thời điểm chỉ bằng tín hiệu bậc nhất.

### 4.2. Điều kiện đủ để thắng bộ chọn muộn ở cùng chân trời

Cần nối dự báo về một bước cố định với **quỹ đạo học chung thật**. Ba nguồn sai số chính là sự thay đổi xu hướng, sai lệch của cập nhật Vision tích lũy so với bước đầu và việc mở Vision làm quỹ đạo Text thay đổi.

**Mệnh đề 2 — Cận cho giá trị sau $H$ bước.** Cố định một cặp quỹ đạo huấn luyện như trong (2). Giả sử trên đoạn từ 0 tới $T+H$, sai phân bậc hai của $z_g(t)$ có trị tuyệt đối không quá $C_g$. Giả sử tại $\ell^0_{T+H}$, gradient theo Vision là $L_V$-Lipschitz trong vùng đi tới $v_H^S$, và $J(v_H^S,\cdot)$ là $B_L$-Lipschitz giữa hai trạng thái Text cuối. Đặt

$$
\begin{aligned}
p_* &= \nabla_v J(0,\ell^0_{T+H}),\\
a_g &= r_g\|p_{0,g}\|-z_g(0)\ge 0,\\
E(S) &=
\sum_{g\in S}\left[\frac{H(T+H)}2 C_g+\beta a_g\right]\\
&\quad+\|p_{*,S}\|\,\|v_H^S/H-d_S\|
+\frac{L_V}{2H}\|v_H^S\|^2
+\frac{B_L}{H}\|\ell_H^S-\ell^0_{T+H}\|.
\end{aligned}
$$

Với $F(S)=\sum_{g\in S}f_g$, ta có

$$
|V_H(S)-F(S)|\le E(S).
\tag{9}
$$

*Chứng minh.* Viết $w_t=z_g(t)-z_g(t-1)$. Hiệu giữa $z_g(T+H)$ và ngoại suy trực tiếp bằng $H$ lần hiệu giữa trung bình $H$ sai phân tương lai và trung bình $T$ sai phân quá khứ. Từ $|w_i-w_j|\le C_g|i-j|$ và khoảng cách chỉ số trung bình giữa hai đoạn bằng $(T+H)/2$, sai số không vượt $C_gH(T+H)/2$. Dùng (7) thay cho ngoại suy trực tiếp thêm sai lệch $\beta a_g$.

Trong (2), cộng rồi trừ $J(v_H^S,\ell^0_{T+H})$. Chặn phần thay đổi Text bằng tính Lipschitz. Khai triển phần Vision quanh 0 tại $\ell^0_{T+H}$ cho hạng tuyến tính $\langle p_*,v_H^S/H\rangle$ và phần dư bậc hai. Thay $v_H^S/H$ bằng $d_S$ trong tích vô hướng tốn nhiều nhất $\|p_{*,S}\|\|v_H^S/H-d_S\|$. Tổng còn lại là $\sum_{g\in S}z_g(T+H)$. Áp dụng cận ngoại suy vừa chứng minh.

**Hệ quả cho phép so trực tiếp.** Gọi $S_Q$ là mask tối ưu tổng $q_g$ và $S_F$ là mask tối ưu tổng $f_g$ trên cùng tập khả thi. Nếu

$$
F(S_F)-F(S_Q)>E(S_F)+E(S_Q),
\tag{10}
$$

thì $V_H(S_F)>V_H(S_Q)$. Nếu hai mask trùng nhau hoặc chênh lệch dự báo quá nhỏ so với sai số, điều kiện không thỏa. Nếu dùng ước lượng thỏa $\|\hat p_{t,g}-p_{t,g}\|\le b_{t,g}$ đồng thời với $d_g$ cố định, cộng $\sum_{g\in S}r_g[(1+\beta)b_{T,g}+\beta b_{0,g}]$ vào $E(S)$ và thay $F$ bằng $\hat F$ trong phép so.

**Phạm vi của cận.** (9) là cận theo từng quỹ đạo. Những hạng liên quan đến tương lai không sẵn có ở $T$. Không dùng (10) như phép kiểm định trực tuyến. Trong mạng lớn, cận có thể rộng và xu hướng có thể đảo dấu. Giá trị của phân tích là nêu rõ những đại lượng cần đo để giải thích vì sao phương pháp thắng hoặc thua. Trên một phần checkpoint nghiên cứu, sẽ chạy thêm nhánh chỉ học Text để kiểm tra sai số ngoại suy, góc giữa bước đầu và dịch chuyển cuối, cùng chênh lệch quỹ đạo Text. Chi phí này được ghi riêng.

### 4.3. Ba trường hợp có cùng phép hiệu chuẩn muộn

Xét ảnh chứa thuộc tính $X=\pm1$ đồng xác suất, đáp án $X$, reward đúng/sai. ViT cho $Z=X(1,v_A,v_B,v_C,v_D)$. Decoder sinh $+1$ với xác suất $1/2+X\,b(v,\ell)$, trong đó

$$
b(v,\ell)=0{,}04\ell+0{,}08h(\ell)v_A+
0{,}10v_B+0{,}096v_C+0{,}092v_D.
$$

Trong miền đang xét, xác suất nằm trong $[0,1]$ và $J=1/2+b$. Cho Text đi từ $\ell_0=0$ tới $\ell_T=1$ trong $T=4$ bước, mỗi bước $+0{,}25$. Sau đó Text vẫn tăng như vậy trong $H=2$ bước. Chỉ được mở một nhóm Vision, mỗi bước $+0{,}05$. Đây là cập nhật theo dấu gradient thật vì các đạo hàm đang cập nhật đều dương trên quỹ đạo. Mô hình minh họa cơ chế, không mô phỏng đầy đủ optimizer GSPO.

**Trường hợp xu hướng tiếp diễn.** Đặt $h(\ell)=\ell$. Text có thể học nhờ đặc trưng ảnh đầu tiên luôn sẵn có. Lúc đầu $\partial_{v_A}J=0$. Tại $T$, nhóm A vẫn xếp cuối. Bảng dưới cho lợi ích kỳ vọng chính xác.

| Nhóm | $q_g$ tại $T$ | $s_g$ | Dự báo $f_g$ | Tăng reward sau $H$ bước so với chỉ học Text, tức $H V_H$ |
|---|---:|---:|---:|---:|
| A | 0,0040 | 0,0040 | **0,0060** | **0,0120** |
| B | **0,0050** | 0 | 0,0050 | 0,0100 |
| C | 0,0048 | 0 | 0,0048 | 0,0096 |
| D | 0,0046 | 0 | 0,0046 | 0,0092 |

Ngay cả khi biết chính xác $q_g$, thử ba ticket đứng đầu theo điểm muộn vẫn bỏ qua A. Một danh sách có cả B và A tìm được lựa chọn tốt hơn nếu phép xác nhận đủ chính xác. Các hạng sai số trong (9) đều bằng 0 trong trường hợp này.

**Trường hợp ổn định.** Đặt $h(\ell)=1$. Chính sách tại $\ell_T=1$ cho **cùng reward với mọi can thiệp Vision** như trường hợp trên. Nhưng A đã hữu ích từ đầu, $s_A=0$. Lợi ích cuối của A chỉ là 0,0080 và B thắng với 0,0100. Một bộ chọn chỉ quan sát bảng lợi ích tại $\ell_T$ không phân biệt được hai trường hợp. Lịch sử phân biệt được chúng. Lập luận này giới hạn bộ chọn chỉ quan sát hiệu ứng Vision ở một trạng thái Text. Bộ chọn có thể thử thêm trạng thái Text, đo đạo hàm hỗn hợp hoặc thử hết mọi mask có tập thông tin khác.

**Trường hợp xu hướng bão hòa.** Đặt $h(\ell)=\ell(5-2\ell)/3$. Hai mốc $0,T$ trùng với trường hợp xu hướng tiếp diễn, nhưng $h(1{,}5)=1$. Dự báo vẫn chọn A, trong khi B mới tốt nhất. Giữ B trong danh sách ngắn giúp bảo toàn cơ hội chọn đúng. Nếu phép xác nhận nhiễu, dự báo sai vẫn có thể gây hại. Đây là lý do không thay hoàn toàn điểm muộn bằng điểm lịch sử.

Có thể tái lập các con số bằng [chương trình kiểm tra mô hình minh họa](/Users/nnminh322/Desktop/personal/Continual/vlm/check_proposal_v5.py). Chương trình còn kiểm tra (6) và (9) cho toàn bộ 16 tập con trong từng trường hợp.

## 5. Thuật toán cho một task

### 5.1. Nhóm tham số, độ nhạy cũ và mask Text

**Nhóm.** Chia MLP của từng nhánh thành các nhóm channel rời nhau trong từng tầng. Một channel gồm hàng chiếu vào và cột chiếu ra tương ứng, bao gồm cả hai hàng gate và up nếu có. Ghép theo thứ tự channel cố định để các nhóm có chi phí gần nhau. Dùng tọa độ $x_g=(\theta_g-\bar\theta_g)/\sigma_g$ với $\bar\theta$ là checkpoint đầu task, $\sigma_g$ là căn trung bình bình phương trọng số nhóm ở mô hình gốc có sàn dương. $v$ là tập tọa độ Vision trong hệ này. Khóa attention, embedding, chuẩn hóa và giao diện thị giác ở cấu hình chính. Giao diện vẫn tham gia lan truyền ngược.

**Bảo vệ khi không replay.** Trước khi rời task $k$, đo độ nhạy hành vi trên cả hai nhánh và độ nhạy trực tiếp của biểu diễn trên Vision, kể cả nhóm chưa được mở. Với $Z^*$ là các token đầu ra ViT chuẩn hóa từng token về chuẩn đơn vị, chia mỗi tầng cho căn số token và ghép các tầng với trọng số bằng nhau, tính

$$
\begin{aligned}
w^\pi_{k,g}&=c_g^{-1}\mathbb E
\|\nabla_{x_g}\log\pi_k(y_j\mid I,Q,y_{<j})\|^2,\\
w^Z_{k,g}&=c_g^{-1}\mathbb E
\|\nabla_{x_g}\langle u,Z^*(I)\rangle\|^2 .
\end{aligned}
\tag{11}
$$

Lấy chuỗi từ chính sách cuối task, chọn đều một token hợp lệ $j$. Các phần tử $u$ độc lập nhận $\pm1$ đồng xác suất, nên dòng thứ hai ước lượng bình phương chuẩn Frobenius của Jacobian biểu diễn chia cho $c_g$. Chuẩn hóa từng loại độ nhạy theo trung bình có trọng số $c_g$ của từng nhánh, có sàn dương. Lưu trung bình qua các task dưới dạng $\Omega_g^\pi,\Omega_g^Z$, đặt 0 nếu chưa có lịch sử hoặc không áp dụng. Sau mỗi bước thật và thử, chiếu dịch chuyển **tính từ đầu task** về

$$
\|x_g\|_2\le \rho\sqrt{c_g}/\sqrt{1+\Omega^\pi_g+\Omega^Z_g}.
\tag{12}
$$

Đây là giới hạn cục bộ dùng chung cho các đối chứng. Độ nhạy cũ có thể phạt cả hướng vô hại. Không dùng (12) làm bảo đảm chống quên. Bộ nhớ tăng thêm qua các task là một số vô hướng mỗi nhóm. Xóa ảnh, rollout và checkpoint thử sau khi kết thúc task.

**Text.** Trên hai phần prompt độc lập của train dùng cho Text, tạo bước dự kiến bằng [GSPO](https://arxiv.org/html/2507.18071v2) ở phần thứ nhất và đo tích vô hướng với gradient reward ở phần thứ hai theo §5.2. Đổi vai, lấy trung bình hai chiều, ưu tiên nhóm dương theo chi phí và chốt $L$ trong ngân sách $K_L$. Mọi so sánh cơ chế dùng cùng $L$ và tách prompt dùng chọn $L$ khỏi các prompt đánh giá gradient Vision. Nếu không có chênh lệch reward, sinh thêm đến trần chung đã đăng ký. Nếu vẫn không có bước Text, ghi nhận trường hợp không thể kiểm tra cơ chế thích nghi, giữ nó trong thống kê toàn bộ task.

### 5.2. Ước lượng điểm Vision

**Tách dữ liệu.** Chia train hiện tại theo cụm ảnh hoặc bài toán gốc. Phần $D$ dùng chọn Text, học đoạn đầu và các bước thử tiếp theo. $A$ dùng tạo bước Vision tại $T$. $B$ dùng đo gradient reward ở hai mốc. $C$ chỉ mở một lần sau khi khóa mọi checkpoint ứng viên. Dành tập đánh giá khác cho báo cáo khoa học và kiểm tra cơ chế. Không dùng điểm task cũ hoặc test để điều chỉnh thiết kế. Dùng lại phần train hiện tại sau khi đã khóa ticket như nhau giữa các phương pháp.

**Đo và học.** Trên $B$, dùng cùng ảnh, câu hỏi và verifier ở cả hai mốc nhưng lấy mẫu mới từ đúng policy mỗi mốc. Theo [đồng nhất thức policy gradient](https://proceedings.neurips.cc/paper_files/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html), ước lượng

$$
\hat p_{t,g}=\frac1n\sum_{i=1}^n\frac1m\sum_{j=1}^m
(r_{ij}-b_{i,-j})\nabla_{v_g}
\log\pi_{\ell_t}(Y_{ij}\mid Z_0(I_i),Q_i).
\tag{13}
$$

$n$ là số prompt, $m\ge2$ là số rollout độc lập mỗi prompt. $b_{i,-j}$ là trung bình reward của các rollout khác cùng prompt, dừng gradient qua baseline. Dùng tổng log xác suất cả chuỗi dưới đúng phân phối lấy mẫu, kể cả nhiệt độ và điều kiện dừng. Giả thiết hỗ trợ ổn định và đổi được đạo hàm với kỳ vọng. Tại $T$, trên $A$ dùng optimizer GSPO thật để tạo $d_g$ sau khi xét (12). Không thay (13) bằng gradient surrogate có clipping, chuẩn hóa độ dài hay độ lệch chuẩn nhóm rồi mặc định vẫn không chệch cho (1).

Vì $A$ độc lập với $B$, $\langle\hat p_{T,g},d_g\rangle$ không chệch có điều kiện theo bước đề xuất nếu (13) hợp lệ. Tính mọi nhóm trong cùng lượt lan truyền ngược. Nếu clipping toàn mô hình làm bước mỗi nhóm phụ thuộc mask, dùng hệ số clipping chung khi xếp hạng, rồi tính lại đúng bước cho từng mask khi học thử. Báo độ lệch do thay đổi này.

**Nhiễu ở mốc đầu.** Chuẩn $\|\hat p_{0,g}\|$ dễ bị đẩy lên bởi nhiễu. Chia $B$ theo ảnh thành hai nửa độc lập, dùng

$$
\hat n_{0,g}=\sqrt{\max\left(0,\langle\hat p^{(1)}_{0,g},\hat p^{(2)}_{0,g}\rangle\right)}
$$

để thay $\|p_{0,g}\|$ trong (5). Chỉ tích vô hướng trước khi chặn và lấy căn là không chệch cho bình phương chuẩn. Ước lượng cuối có thể lệch. Với cận (9) khi dùng ước lượng này, $b_{0,g}$ phải chặn trực tiếp $|\hat n_{0,g}-\|p_{0,g}\||$. Kiểm tra độ ổn định theo phân hoạch và số rollout. Đo xong ở 0 có thể lưu một số mỗi nhóm. Đối chứng dùng $z_g(0)$ cần giữ hoặc tính lại gradient ban đầu vì $d_g$ chỉ biết tại $T$.

### 5.3. Tạo ứng viên, xác nhận và tiếp tục học

1. **Đo trước và sau.** Đo $\hat n_{0,g}$ trên $B$. Học $T$ bước chỉ với $L$, giữ chính checkpoint này. Tạo $d_g$ trên $A$, tính $\hat q_g,\hat s_g,\hat f_g$ trên mọi nhóm Vision. Không loại nhóm vì rollout đầu task cho điểm thấp.
2. **Tạo ba mask Vision.** Trong cùng hạn mức $K_V=K-K_L$, lần lượt tối đa hóa tổng $\hat q_g$, $\hat f_g$, $\hat s_g$ để có $S_Q,S_F,S_\Psi$. Chỉ nhận nhóm có $\hat q_g>0$ và điểm mục tiêu dương. Dùng top-$k$ với nhóm bằng chi phí, hoặc giải knapsack với chi phí thực. Ghi nhận ngân sách chưa dùng. Báo riêng thí nghiệm ép cùng số nhóm để loại ảnh hưởng kích thước.
3. **Giữ cố định số ứng viên.** Loại danh sách trùng và mask rỗng. Nếu thiếu vị trí, dùng các mask tốt kế tiếp theo $\hat q$ chưa xuất hiện, thay đổi nhóm ở ranh giới chọn theo thứ tự điểm. Nếu không đủ ứng viên khả thi thì so với đúng số đó ở đối chứng. Luôn có thêm nhánh tham chiếu chỉ học $L$.
4. **Học thử thật.** Từ cùng $(0,\ell_T)$ và trạng thái optimizer, cho từng mask cùng $L$ học $H$ bước. Dùng $A$ cho bước đầu và lịch prompt ghép cặp từ $D$ cho các bước còn lại. Lấy rollout mới theo mỗi policy sau khi chúng phân kỳ. Chỉ mở các nhóm của từng nhánh, chặn cả thay đổi ngoài mask do momentum hoặc weight decay. Xác minh độ lệch trọng số ngoài mask bằng 0.
5. **Chọn bằng hành vi.** Đóng băng các checkpoint vừa thử, đánh giá bằng sinh tự do trên $C$. Chọn checkpoint có reward trung bình cao nhất kể cả nhánh không mở Vision. Khi hòa, ưu tiên ít trọng số Vision hơn, sau đó thứ tự định trước. Giữ cả optimizer của nhánh thắng, tiếp tục học tới hết lịch task với cùng ticket. Không huấn luyện lại từ đầu.
6. **Kết thúc.** Đo (11), cập nhật thống kê, loại dữ liệu và trạng thái tạm. Suy luận chỉ dùng một VLM và không cần tên task.

**Khi đối chứng muộn cũng được thử nhiều mask.** Gọi $\mathcal L$ là danh sách của đối chứng muộn, bao gồm cả nhánh chỉ học Text. V5 có $M$ checkpoint, trong đó có $S_F$. Mọi checkpoint được khóa trước khi mở $n_C$ cụm đánh giá độc lập cùng phân phối, với điểm mỗi cụm trong $[0,1]$. Đặt $\epsilon_C=\sqrt{\log(2M/\delta)/(2n_C)}$. Theo bất đẳng thức Hoeffding hai phía và chặn hợp, với xác suất ít nhất $1-\delta$, checkpoint được V5 chọn kém checkpoint tốt nhất của chính danh sách đó nhiều nhất $2\epsilon_C$ trên thang reward. Áp dụng (9) cho $S_F$ và từng mask trong $\mathcal L$ từ cùng checkpoint Text, cùng nhánh tham chiếu, ta có điều kiện đủ mạnh hơn (10)

$$
F(S_F)-E(S_F)>
\max_{S\in\mathcal L}\{F(S)+E(S)\}+\frac{2\epsilon_C}{H}.
$$

Khi đó, với cùng mức tin cậy có điều kiện theo các checkpoint, V5 thắng cả checkpoint tốt nhất của danh sách muộn ở bước $H$. Với điểm ước lượng, đưa sai số gradient vào cận như §4.2. Điều kiện đủ này tách hai yêu cầu. Lịch sử phải đưa được ứng viên vượt danh sách muộn vào vòng thử. Chênh lệch phải đủ lớn để quyết định trên $C$ có thể phân biệt chúng. Nếu hai danh sách giống nhau và dùng cùng quỹ đạo, không còn lợi thế do chọn ứng viên.

Đây là cận bảo thủ. Với $M=4$, $n_C=512$, $\delta=0{,}05$, ta có $2\epsilon_C\approx0{,}141$, lớn hơn nhiều chênh lệch 0,002 ở ví dụ §4.3. Ví dụ chứng minh khả năng đảo hạng khi biết kỳ vọng chính xác. Để kết luận trong điều kiện lấy mẫu hữu hạn cần báo chênh lệch ghép cặp và độ bất định thực tế. Cận không bảo đảm duy trì thứ hạng tới cuối task.

**Chi phí.** Các bước Text đầu và $H$ bước trên nhánh thắng được giữ lại. Cần tính thêm rollout hiệu chuẩn ở hai mốc, $(M-1)H$ bước ở các nhánh bị loại, đánh giá $C$ và đo độ nhạy. Có thể chạy tuần tự các nhánh, lưu trọng số thay đổi và trạng thái optimizer. Thời gian lan truyền ngược qua ViT không giảm tỷ lệ thuận với số tham số được cập nhật.

## 6. Thiết kế thực nghiệm và tiêu chí bác bỏ

### 6.1. Đối chứng quyết định — Lịch sử có đem lại lợi ích ngoài hiệu chuẩn muộn?

Dùng hai loại thí nghiệm. **Thí nghiệm cơ chế** phân nhánh từ cùng checkpoint đầu task, dùng cùng $L$, cùng dữ liệu học Text và cùng $(0,\ell_T)$ để đo hiệu ứng cục bộ. **Thí nghiệm học liên tục** cho mỗi thuật toán chạy trọn chuỗi từ cùng mô hình gốc. Từ task thứ hai trở đi, các checkpoint của các thuật toán có thể khác nhau. Không gán mọi khác biệt cuối chuỗi cho một lần chọn mask.

| Phương án | Thông tin quyết định mask Vision | Điều cần kiểm tra |
|---|---|---|
| Chọn sớm | Dùng cùng công thức $q$ với bước thử và gradient đều đo tại 0, đợi tới $T$ mới mở Vision | Chỉ thay đổi thời điểm chấm điểm |
| Muộn một mask | Chọn $S_Q$ tại $T$ | Lợi ích khi đo lại bằng chính LLM đã thích nghi |
| Dự báo một mask | Chọn $S_F$ tại $T$ | Hiệu quả riêng của (7) khi không có bước chọn giữa nhiều mask |
| Muộn ba mask | Ba mask khác nhau từ điểm muộn, học thử và xác nhận như §5.3 | Đối chứng trực tiếp cho khả năng tìm đủ ứng viên tốt |
| V5 ba mask | $S_Q,S_F,S_\Psi$, cùng quy tắc bù trùng, học thử và xác nhận | Giá trị thêm của lịch sử ở cùng số vị trí |
| Muộn đa dạng | Giữ $S_Q$, tạo hai mask còn lại từ các lần lấy mẫu lại theo prompt hoặc thay nhóm gần ngưỡng, khớp độ chồng lặp với V5 bằng quy tắc khóa trên pilot | Lịch sử có tốt hơn đa dạng hóa đơn thuần không? |
| Hiệu chuẩn lại nhiều lần | Chỉ dùng điểm hiện tại để thay mask tại các mốc định trước, khớp tổng chi phí | Có cần dự báo khi được phép trì hoãn hoặc thay đổi quyết định không? |

Mọi phương án ba mask có thêm cùng một nhánh chỉ học Text. Ở đối chứng muộn ba mask, dùng ba nghiệm tốt nhất khác nhau theo tổng $\hat q$ cùng miền khả thi. Khi khớp số trọng số, thứ hạng riêng được so trên các mask cùng chi phí. Không buộc đối chứng muộn lãng phí lượt đo ở mốc 0. Trong chế độ khớp GPU-giờ, cấp phần chi phí đó cho thêm rollout độc lập tại $T$ hoặc cải thiện danh sách dựa trên dữ liệu muộn. Cố định cách dùng phần dư trước khi đánh giá. Chạy riêng chế độ cùng số rollout tại $T$ để đo giá trị thông tin khi giữ nguyên độ chính xác của phép đo muộn.

**H1 — Lợi ích dự báo.** Chỉ tiêu chính là chênh lệch reward trên tập đánh giá mới giữa checkpoint V5 ba mask và muộn ba mask sau $H$ bước, ở cùng tổng GPU-giờ. Kiểm tra lại với muộn đa dạng. So sánh thêm dự báo một mask với muộn một mask. Phân tách hai khả năng sau.

- **Chất lượng danh sách.** Có checkpoint tốt hơn trong danh sách V5 không? Dùng một tập đánh giá phụ để chọn ứng viên tốt nhất khi phân tích và một tập tách biệt để đánh giá lại, không đưa lựa chọn này vào huấn luyện.
- **Chất lượng quyết định.** Nhánh thắng thực tế trên $C$ có còn tốt hơn trên ảnh độc lập, ở cuối task và ở cuối chuỗi không? Nếu ứng viên tốt có mặt nhưng thường không được chọn, nút thắt nằm ở độ chính xác của bước xác nhận.

Làm ablation lần lượt bỏ $S_F$, bỏ $S_\Psi$, thay $s_g$ bằng $q_g-z_g(0)$, lấy trung bình điểm hai mốc, và hoán vị thống kê đầu task trong các nhóm cùng tầng, chi phí và phân vị $\hat q$. Giữ số ứng viên bằng nhau. Nếu hoán vị vẫn đạt kết quả tương tự, tín hiệu theo đúng nhóm chưa chắc là nguyên nhân cải thiện.

### 6.2. H2 — Có đúng là LLM đã thay đổi cách khai thác Vision?

**Chọn cặp kiểm chứng trước khi biết kết quả.** Từ cùng checkpoint, chọn các nhóm ngoài mask sớm nhưng thuộc 10% điểm $\hat s$ cao nhất và dương trong tầng tại $T$. Ghép với nhóm cùng tầng, số trọng số, bán kính bảo vệ và điểm $\hat q$ gần nhau nhưng $\hat s$ thấp. Dành một lượt rollout độc lập tại $T$ để kiểm tra lại mức khớp, vì $\hat q$ xuất hiện ở cả hai điểm. Giữ nguyên phần chung của mask, thay riêng nhóm tranh chấp và so (2). Báo độ phủ, số nhóm không ghép được, độ đảo hạng và chênh lệch trên từng task. Nếu không có cặp, không nới ngưỡng sau khi xem điểm.

**Đánh giá tại bốn trạng thái.** Khóa một thay đổi $d_S$ và giữ nguyên nó giữa hai hàng.

| | ViT gốc | ViT cộng $d_S$ |
|---|---:|---:|
| Text ban đầu | $J_0(0)$ | $J_0(d_S)$ |
| Text sau thích nghi | $J_T(0)$ | $J_T(d_S)$ |

Đặt $\Delta\ell=\ell_T-\ell_0$. Nếu $J$ khả vi liên tục hai lần trên miền tích phân, áp dụng hai lần định lý cơ bản của giải tích cho

$$
\begin{aligned}
\Gamma(S)&=A_T(d_S)-A_0(d_S)\\
&=\int_0^1\!\!\int_0^1
d_S^\top\nabla^2_{v\ell}J(a d_S,\ell_0+b\Delta\ell)
\,\Delta\ell\,\mathrm{d}a\,\mathrm{d}b .
\end{aligned}
\tag{14}
$$

Bốn ô đo tương tác hữu hạn mà không cần xây dựng Hessian. Cần đồng thời $A_T>0$ và $\Gamma>0$. Vì $\Gamma\ge\Psi$, bốn ô không đủ chứng minh đã thắng mọi bước khả thi ban đầu. Thử cả hướng do optimizer ở 0 chọn với cùng bán kính, kiểm tra thêm khi tăng rollout ở 0. Phân biệt **bị loại khỏi mask đầu** với **lợi ích đầu thực sự nhỏ**. Chỉ nhận kết luận thứ hai cho các bước đã thử nếu cận trên của lợi ích nằm dưới ngưỡng thực tiễn đã chốt trước. Nếu khoảng quá rộng, ghi nhận chưa xác định.

**Phép thử phụ thuộc ảnh.** Đặt $h_i=Z_{d_S}(I_i)-Z_0(I_i)$. Giữ ảnh nền, câu hỏi và verifier của mẫu $i$, so hai đầu vào $Z_0(I_i)+h_i$ và $Z_0(I_i)+h_j$ với ảnh $j$ độc lập có cấu trúc token tương thích. Làm lại ở cả hai trạng thái Text. Nếu thay đổi chỉ là một vector chung cho mọi ảnh, chênh lệch bằng 0. Nếu lợi thế đúng cặp tăng, có thêm bằng chứng rằng kết quả phụ thuộc ảnh cụ thể. Ghép sai có thể tạo đầu vào ngoài phân phối. Báo độ phủ của các cặp tương thích và không dùng phép thử này để tạo nhãn hay quyết định mask.

**Các giải thích cạnh tranh.** Chia kết quả theo độ dài chuỗi, phương sai reward trong nhóm và độ lặp lại thứ hạng. So với tăng rollout, chuẩn hóa gradient theo tầng, chỉ dùng token nhạy ảnh, chỉ mở projector và chỉ mở Text. Nếu chỉ học Text đã giải quyết lỗi hoặc chỉ projector cần thay đổi, không quy lợi ích cho ViT.

### 6.3. H3 — Lợi ích có giữ được qua nhiều task?

So với GSPO cập nhật toàn bộ, CPO theo cấu hình tham chiếu, mask ngẫu nhiên nhiều seed, chọn sớm rồi học chung ngay, chỉ học Text và dùng toàn bộ $K$ cho Text. Thử thêm mở đồng thời hai nhánh từ đầu để phát hiện trường hợp lịch Text trước cản trở đồng thích nghi. Giữa các bộ chọn đang so cơ chế, lần lượt dùng bán kính chung, chỉ $\Omega^\pi$, và đầy đủ (12). Khớp chuẩn dịch chuyển thực khi so hiệu ứng bảo vệ để tránh quy lợi ích của việc học ít hơn cho chọn đúng nhóm.

Gọi $a_{t,j}$ là điểm đánh giá task $j$ sau khi học task $t$, $a_{0,j}$ là điểm mô hình gốc. Với $N$ task, báo cả ma trận điểm cùng ba chỉ số

$$
\mathrm{Final}=\frac1N\sum_j a_{N,j},\quad
\mathrm{Learn}=\frac1N\sum_j(a_{j,j}-a_{j-1,j}),\quad
\mathrm{Forget}=\frac1{N-1}\sum_{j<N}(a_{j,j}-a_{N,j}).
\tag{15}
$$

Giữ dấu khi có chuyển giao ngược tích cực. So mức quên ở miền mức tiếp thu chồng nhau, không ngoại suy khi không có miền chung. Đo thêm thay đổi token ảnh, độ nhạy khi thay ảnh và điểm câu hỏi cũ theo từng loại. Bộ đánh giá độc lập giữ dữ liệu đo cũ, thuật toán học không truy cập. Token ảnh trôi mà hành vi cũ ổn định chưa đủ kết luận mất kiến thức.

### 6.4. Giao thức khởi điểm và tính tổng quát

Dùng [Qwen3-VL-4B-Instruct](https://arxiv.org/abs/2511.21631) với [MRCL đã hiệu chỉnh](https://huggingface.co/datasets/MaolinLuo/MRCL/blob/main/README.md). Chuỗi tham chiếu là MedBookVQA → Navigation → We-Math2.0 → Puzzle → FinMME. Ở kiến trúc có DeepStack, lấy tất cả đường cấp đặc trưng vào decoder. Giữ cùng verifier và quy tắc đánh giá của từng task cho các thuật toán. Verifier có thể khác giữa các task, **bộ chọn không phân tích cấu trúc đáp án và không gọi quy tắc riêng để tạo giám sát Vision**.

Các giá trị sau là cấu hình đề nghị cho pilot. Chốt trên dữ liệu phát triển tách biệt trước thử nghiệm xác nhận.

| Thành phần | Cấu hình khởi điểm |
|---|---|
| Ngân sách | $K$ bằng 1% trọng số MLP đủ điều kiện, nhóm gần 32.768 trọng số. Cố định $K_V=K/4$ để so phương pháp xếp hạng. Lặp riêng với $K/8,K/2$ và đối chứng $K_V=0$ |
| Lịch học | Tổng $N_{\rm step}$ theo cấu hình tham chiếu. $T=\lceil0{,}1N_{\rm step}\rceil$, $H=\lceil T/2\rceil$. Lặp với $H/T$ gần $1/4$ và 1. Các mốc tính vào tổng số bước của nhánh thắng |
| Dữ liệu | Lấy tối đa 1.024 cụm từ train cho $A,B,C$ theo tỷ lệ $1:3:4$, không quá 30% số cụm train. Phần còn lại vào $D$. Chia $B$ theo cụm. Dùng tối đa một prompt mỗi cụm cho mỗi lượt chấm điểm để giữ độc lập theo cụm |
| GSPO | Khởi điểm 8 rollout mỗi prompt, nhiệt độ 0,8, top-p bằng 1, tối đa 2.048 token, cùng optimizer giữa các nhánh thử. Đối chiếu [script huấn luyện cục bộ](/Users/nnminh322/Desktop/personal/Continual/vlm/CPO/scripts/GSPO-CL-4B/gspo.sh) và bổ sung cơ chế áp mask ngay từ task đầu khi triển khai |
| Chọn và xác nhận | Tối đa ba mask Vision và một nhánh đóng băng ViT. Khởi điểm $\rho=0{,}02$. Đo reward lấy mẫu riêng với điểm giải mã theo benchmark |
| Độ bất định | Pilot ba seed, xác nhận tối thiểu năm seed ghép cặp nếu pilot cho thấy đủ lực thống kê, tăng theo phương sai quan sát trước khi mở test. Báo từng seed, từng task và khoảng tin cậy 95% |

Tách cụm theo ảnh gốc hoặc họ bài toán trước khi chia dữ liệu. Khóa revision mô hình, dữ liệu, optimizer, ngưỡng ghép cặp, ngưỡng hiệu ứng thực tiễn, quy tắc xử lý thiếu rollout và tiêu chí dừng. Đo chênh lệch ghép cặp theo cùng seed, checkpoint và cụm ảnh. Xử lý task và thứ tự học như các điều kiện riêng, tránh coi mọi rollout là quan sát độc lập. Phân biệt chỉ tiêu chính đã đăng ký với phân tích thăm dò.

Giữ lại trọn một họ task khỏi quá trình chọn siêu tham số. Khi đến lượt học, cho phép dùng train hiện tại qua đúng một giao thức. Thử thêm thứ tự đảo, một bộ VQA độc lập và một backbone dùng giao diện thị giác khác. Chỉ thay ánh xạ tensor và tokenizer theo kiến trúc. Báo GPU-giờ, token sinh, số lượt qua ViT, bộ nhớ đỉnh, số mask khác nhau, mức chồng lặp, tỷ lệ giữ ViT đóng băng và phần ngân sách thực dùng. Quy tắc dùng được trên nhiều task là thuộc tính thiết kế. Hiệu quả chuyển giao phải được kiểm tra trên những điều kiện này.

## 7. Cách diễn giải kết quả và giới hạn

| Quan sát | Kết luận có thể bảo vệ |
|---|---|
| Chọn muộn thắng chọn sớm, V5 không hơn muộn ba mask | Thời điểm hiệu chuẩn có giá trị. Chưa có bằng chứng dùng lịch sử giúp chọn tốt hơn |
| Dự báo thắng muộn một mask, V5 thắng cả muộn ba mask và muộn đa dạng ở cùng chi phí | Có bằng chứng về giá trị dự báo tăng thêm của lịch sử đối với chân trời đã thử |
| Chỉ danh sách V5 tốt hơn, checkpoint được chọn không tốt hơn | Bộ tạo ứng viên có ích, độ chính xác hoặc chi phí của xác nhận còn hạn chế |
| Chỉ thắng khi được thử nhiều mask hơn, hoặc hoán vị lịch sử vẫn thắng tương tự | Chưa thể quy cải thiện cho tương tác đúng nhóm Vision–Text |
| $\Gamma$ tăng nhưng hiệu ứng không phụ thuộc ảnh và $V_H$ không tăng | Tương tác đầu ra chưa chứng minh khả năng khai thác bằng chứng thị giác hữu ích |
| Điểm tăng sau $H$ bước nhưng biến mất cuối task hoặc làm quên nhiều hơn ở cùng mức học mới | Thu hẹp kết luận vào thích nghi ngắn hạn |
| Lịch Text trước thua cập nhật đồng thời từ đầu | Hai nhánh có thể cần cùng thay đổi ngay từ đầu |

**Các giới hạn còn lại.** Khi mọi câu trả lời nhận cùng reward, cả hai nhánh có thể thiếu tín hiệu học. Nếu giao diện triệt tiêu một hướng trong toàn vùng thử, chờ Text thích nghi không phục hồi được hướng đó. Khi chuỗi dài gây nhiễu lớn, lấy chênh lệch hai mốc có thể làm ước lượng kém hơn dành toàn bộ rollout cho mốc muộn. Khi xu hướng đổi nhanh, hai mốc không đủ để phân biệt tiếp diễn với bão hòa. Việc dùng nhiều mốc hoặc thay mask liên tục sẽ phải chứng minh lợi ích ở cùng chi phí.

**Kết luận nghiên cứu.** Tín hiệu quan trọng cần kiểm chứng là khả năng dự báo của thay đổi trong cách LLM khai thác ảnh, sau khi đã biết nhóm Vision nào đang có ích. V5 chỉ có ưu thế thực tiễn so với hiệu chuẩn muộn khi lịch sử đưa được những ứng viên tốt hơn vào ngân sách thử hữu hạn, phép xác nhận chọn được chúng và lợi ích còn giữ được trong học liên tục.
