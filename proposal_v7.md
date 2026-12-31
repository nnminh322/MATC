# MATC — Chọn ticket Vision khi tín hiệu hiệu chuẩn đến từ Text

**Modality-Aware Ticket Calibration cho học suy luận đa phương thức liên tục, không replay**

Đề xuất nghiên cứu V7 · 31/12/2026 · Học liên tục không replay trên VLM sinh câu trả lời

[Hai gap](#gaps) · [MATC](#matc) · [Chọn benchmark](#benchmark) · [E1](#e1) · [E2](#e2) · [E3](#e3) · [Tiêu chí quyết định](#decision) · [Baseline](#baseline) · [Bảng chính](#metrics) · [MRCL](#mrcl) · [Trạng thái mã](#implementation)

<a id="gaps"></a>
## Tóm tắt

Khi học giải hình học, mô hình có thể cần đọc một con số nhỏ trên hình rồi suy luận qua nhiều bước. Đổi cách mã hóa nét và ký hiệu trong ViT có thể ảnh hưởng đến hàng loạt câu hỏi cũ. Nhưng phần thưởng đến ở cuối lời giải và chỉ một số quyết định sinh token có thể thực sự dựa vào con số ấy. **Nhánh có nguy cơ gây quên lớn hơn cũng có thể là nhánh mà rollout hiện tại chọn sai nhiều hơn.**

MATC cho Text thích nghi ngắn, chấm lại các nhóm Vision bằng gradient gốc và tín hiệu từ token nhạy ảnh, đồng thời tính rủi ro đối với hành vi và biểu diễn cũ. MATC thử tối đa hai ticket Vision và chỉ mở ViT nếu có bằng chứng cải thiện trên ảnh mới so với tiếp tục học cùng ticket Text. Mọi nhánh của MATC đều học bằng cùng loss GRPO. Điểm nhiệm vụ cũ chỉ được mở cho người đánh giá sau khi khóa quyết định.

| Khoảng trống nghiên cứu | MATC xử lý thế nào? | Bằng chứng cần có |
|---|---|---|
| **Gap 1 · Modality mismatch.** Sửa biểu diễn ảnh dùng chung có thể làm quên nhiều hơn sửa cách suy luận theo ngữ cảnh. | Giới hạn vùng ViT được mở. Phạt các nhóm dự kiến làm thay đổi mạnh hành vi hoặc đặc trưng ảnh từng nhạy trong quá khứ. Giữ lựa chọn đóng băng ViT. | **E1** so mức quên ở cùng mức học mới. **E3** đo giá trị riêng của thông tin lịch sử Vision. |
| **Gap 2 · Rollout calibration blind spot.** Tín hiệu qua Text có thể đánh giá sai nhóm Vision cần học hoặc cần giữ. | Xếp hạng riêng từng nhánh. Sau khi Text học, thử thêm cách chấm dựa trên token nhạy ảnh. Chỉ mở Vision khi học thử bằng loss gốc cho bằng chứng ngoài mẫu. Dùng lịch sử cho phần câu hỏi mới bỏ qua. | **E2** so chất lượng xếp hạng giữa hai nhánh và với hiệu chuẩn lại thông thường. **E3** đo thiệt hại khi chọn sai. |

**Kiểm chứng chính.** Giữ nguyên thứ tự bảy nhiệm vụ của [Lai và cộng sự, ICML 2026](https://proceedings.mlr.press/v306/lai26h.html). Chẩn đoán sâu ở GQA → Geometry3K và PathVQA → Super-CLEVR. Chạy MRCL riêng để kiểm tra khả năng chuyển sang loại suy luận và verifier khác. Các baseline bên ngoài đều lấy từ công trình đã được hội nghị nhận.

**Trạng thái bằng chứng.** Thử nghiệm nhỏ trên Mac dùng mô hình 256M, hai MLP và đường đi hai bước. ViT đóng cả ba seed, điểm cũ gần mức đoán đều và ảnh đúng chưa có lợi thế so với ảnh tráo. Kết quả này cho thấy cần đo năng lực cũ và mức dùng ảnh trước khi diễn giải E1–E3. Chưa có kết quả xác nhận MATC trên hai chuỗi đề xuất.

## 1. Tại sao phải chọn ticket Vision, và tại sao khó chọn đúng?

### 1.1. Bất đối xứng về phạm vi ảnh hưởng

Một ảnh chứa chữ, hình dạng, màu sắc, số lượng và quan hệ không gian. Mỗi câu hỏi chỉ yêu cầu một phần. Trong kiến trúc đang xét, ViT tạo các token ảnh độc lập với câu hỏi. Nhiều câu hỏi cùng sử dụng các token ấy. Chỉnh ViT để giải một câu hỏi có thể làm trôi biểu diễn dùng cho những câu hỏi còn lại.

LLM sinh lời giải theo ngữ cảnh. Nó có thể thích nghi bằng cách sửa một bước suy luận mà vẫn giữ nguyên đầu vào thị giác. Nó cũng có thể quên cách đọc ảnh cũ dù ViT đứng yên. Vì vậy, **Vision gây quên nhiều hơn ở cùng ngân sách và mức học mới** là giả thuyết so sánh cần E1 kiểm tra. Mật độ thông tin của ảnh tự nó chưa đủ để kết luận.

Nếu chỉ học Text đã đủ thì đóng băng ViT là đối chứng mạnh. Khi một nhiệm vụ cần phân biệt chi tiết mà biểu diễn hiện có chưa hỗ trợ tốt, ta muốn mở đúng phần ViT hữu ích và bảo vệ phần còn lại. Theo trực giác của Lottery Ticket Hypothesis, gọi **ticket** là tập nhóm tham số được phép cập nhật trên mô hình đã tiền huấn luyện. Phần bị khóa vẫn tham gia suy luận.

### 1.2. Bất đối xứng về tín hiệu chọn ticket

Trong học tăng cường với phần thưởng kiểm chứng được (RLVR), mô hình sinh câu trả lời và verifier chấm kết quả. Gradient đi từ quyết định sinh token qua decoder và giao diện ảnh–ngôn ngữ về ViT. Ba tình huống đòi hỏi ba phép kiểm tra khác nhau.

1. **Lệch thang hoặc nhiễu.** Gradient Vision có thể nhỏ, dao động hoặc bị lấn át khi xếp chung với Text. Tách ngân sách hai nhánh, thử chuẩn hóa và tăng số rollout. Độ sâu của mạng chưa chứng minh tín hiệu suy hao.
2. **Pha loãng theo token.** Một lời giải có thể dài dù chỉ vài quyết định phụ thuộc chi tiết ảnh. Kiểm tra xem nhấn mạnh những token nhạy với ảnh có cải thiện thứ hạng ticket so với trọng số đều hoặc trọng số tráo vị trí hay không.
3. **Điểm mù do chính sách hiện tại.** Một chi tiết chưa được LLM khai thác có thể hữu ích sau khi LLM thích nghi. Một chi tiết khác từng cần cho nhiệm vụ cũ có thể không được hỏi tới. Thêm mẫu tại cùng checkpoint có thể chỉ ước lượng chính xác hơn một gradient gần 0.

> **Câu hỏi trung tâm.** Làm sao xác định vùng Vision nên học và vùng nên bảo vệ khi nhánh dễ gây quên hơn cũng có thể nhận tín hiệu chọn vùng kém tin cậy hơn?

### 1.3. Từ chẩn đoán đến thiết kế

MATC phân biệt ba quyết định. Tín hiệu hiện tại và thống kê lịch sử giúp **đề cử** nhóm tham số. Lợi ích tăng thêm so với chỉ học Text quyết định **có mở ViT hay không**. Điểm cũ trên dữ liệu đánh giá độc lập sau khi khóa lựa chọn cho biết phương pháp **có thực sự giảm quên hay không**. Chỉ hai quyết định đầu thuộc thuật toán.

Đóng góp dự kiến gồm một chẩn đoán có thể bác bỏ cho hai bất đối xứng, một cách hiệu chuẩn ticket Vision có thể từ chối mở ViT và một giao thức đo đồng thời khả năng học mới (*plasticity*) cùng khả năng giữ kiến thức (*stability*). Cơ chế thăm dò đối tác hai chiều của V6 được giữ làm đối chứng khi học Text trước không làm lộ tín hiệu thị giác.

## 2. Vị trí của MATC và phạm vi đóng góp

**Gap 1.** [VAST, ECCV 2026](https://eccv.ecva.net/virtual/2026/poster/4357) đã quan sát bất đối xứng quên trong CLIP học tăng dần theo lớp. Ở đây, Text là decoder sinh lời giải và nhận thông tin từ ViT. [RCL, NeurIPS 2026](https://neurips.cc/virtual/2026/poster/153314) cho thấy độ đúng có thể che mất thay đổi trong cách dùng bằng chứng. E1 hỏi liệu cập nhật riêng ViT có làm giảm độ đúng cũ nhiều hơn cập nhật riêng decoder **khi hai bên học mới tương đương**, đồng thời tách vai trò của projector.

**Gap 2.** [VNG-CT, NeurIPS 2026](https://neurips.cc/virtual/2026/poster/149631) dùng mức cần ảnh của mẫu để định tuyến gradient. [VPPO, ICLR 2026](https://iclr.cc/virtual/2026/poster/10008609) dùng phụ thuộc ảnh của token để chỉnh tín hiệu RLVR. [Model-Dowser, ICML 2026](https://proceedings.mlr.press/v306/hwang26g.html) bảo vệ tham số quan trọng, kể cả khi mở ViT và decoder. MATC cần chứng minh rằng sau cùng một chặng Text, thông tin ảnh giúp **xếp đúng nhóm ViT cần cập nhật** và lịch sử giúp **giữ nhóm cần bảo vệ**. E2 và E3 kiểm tra trên cùng các nhóm bằng cập nhật thật.

**Đối thủ gần nhất.** [Lai và cộng sự](https://proceedings.mlr.press/v306/lai26h.html) thấy RFT có thể vốn đã ít quên trên một số chuỗi. [RaPO, NeurIPS 2026](https://neurips.cc/virtual/2026/poster/151854) thưởng các quỹ đạo ít trôi so với policy trước. V7 phải đo phần lợi ích tăng thêm của việc chọn tham số bên cạnh tác dụng của học on-policy, lọc mẫu và giữ hành vi. Từ [Lottery Ticket Hypothesis, ICLR 2019](https://openreview.net/forum?id=rJl-b3RcF7), V7 chỉ mượn ý tưởng chọn mạng con. Thí nghiệm không khởi tạo lại mô hình.

## 3. Điều có thể suy ra từ gradient và điều cần đo

### 3.1. Thiết lập

Tại nhiệm vụ $t$, thuật toán có checkpoint đầu nhiệm vụ $\theta_0=(v_0,l_0)$, dữ liệu huấn luyện hiện tại, verifier và thống kê tổng hợp từ các nhiệm vụ đã kết thúc. Không lưu ảnh, đặc trưng từng ảnh, câu hỏi, nhãn hay rollout cũ để huấn luyện. Khi suy luận dùng một mô hình, không cần mã nhiệm vụ. Ranh giới nhiệm vụ được biết trước.

Ký hiệu $Z_v(I)$ là toàn bộ đặc trưng ảnh đi vào decoder, kể cả các đường DeepStack nếu kiến trúc có dùng. Gộp các bộ chiếu cố định vào giao diện. Với câu hỏi $Q$, chuỗi $Y$ và reward $r\in[0,1]$, đặt $J_t(v,l)=\mathbb E_{I,Q}\mathbb E_{Y\sim\pi_l(\cdot\mid Z_v(I),Q)}r(I,Q,Y)$. Viết gọn $Z$ cho vector đặc trưng. Khi có thể đổi đạo hàm và kỳ vọng,

$$
\nabla_{v_i}J_t
=\mathbb E_{I,Q}\big[D_i(I)^\top e_l(I,Q)\big],
\quad D_i=\frac{\partial Z_v(I)}{\partial v_i},
\quad e_l=\nabla_Z\mathbb E_{Y\mid Z,Q}r(I,Q,Y).
\tag{1}
$$

$D_i$ mô tả những gì nhóm Vision $i$ có thể thay đổi trong ảnh. $e_l$ mô tả reward của câu hỏi này nhạy với hướng nào dưới cách đọc hiện tại của LLM. (1) là đạo hàm reward kỳ vọng. Trong pilot, $r$ dùng cho $J_t$, cổng và chẩn đoán là điểm đáp án. GRPO tối ưu surrogate với reward huấn luyện $r^{\rm train}$ có thể kèm điểm định dạng và thêm phạt KL (§5.1, Phụ lục A). Hai gradient không mặc nhiên cùng hướng.

### 3.2. Gap 1 — Trôi biểu diễn là một nguồn rủi ro

Với $h=D_i\Delta v_i$ và $e_l\ne0$, đặt $\Pi_\parallel=e_le_l^\top/\|e_l\|^2$ và $\Pi_\perp=\mathrm{Id}-\Pi_\parallel$. Khi ấy

$$
\|h\|^2=\|\Pi_\parallel h\|^2+\|\Pi_\perp h\|^2,
\qquad
\Delta J_{I,Q}=e_l^\top h+O(\|\Delta v_i\|^2).
\tag{2}
$$

Đẳng thức năng lượng là chính xác cho $h$. Khai triển reward giả định trơn cục bộ, giữ Text và đầu vào cố định. Thành phần song song có thể làm reward tăng hoặc giảm. Thành phần trực giao vô hình **ở bậc nhất đối với câu hỏi đang xét**. Khi $e_l=0$, mọi hướng đều vô hình ở bậc nhất và ta không tính phép chiếu.

**Phản ví dụ.** Câu hỏi mới dùng $z_1$, câu hỏi cũ dùng $z_2$. Hai dịch chuyển $(0,a,0)$ và $(0,0,a)$ có cùng năng lượng trực giao. Chỉ dịch chuyển thứ nhất chạm vào tọa độ mà câu hỏi cũ đọc. Ngay cả với nó, dấu thay đổi điểm cũ còn phụ thuộc cách đọc và chiều dịch chuyển. Vì vậy E1 đo riêng drift và hành vi, E3 kiểm tra khả năng dự báo quên của độ nhạy biểu diễn.

### 3.3. Gap 2 — Một gradient yếu có nhiều nguyên nhân

**Mô hình cục bộ.** Xét một tọa độ có tín hiệu cập nhật $g_n$ theo chiều tăng mục tiêu, trung bình $\mu$, phương sai $\sigma^2$, độc lập qua $N$ bước. Đặt

$$
s^2=\mu^2+\sigma^2>0,\qquad \rho=\mu^2/s^2\in[0,1].
\tag{3}
$$

Trong mô hình chuẩn hóa RMS cố định, bỏ qua quán tính, clipping, weight decay và số hạng ổn định, $\Delta=\eta\sum_{n=1}^N g_n/s$. Do kỳ vọng của tổng bằng $N\mu$ và phương sai bằng $N\sigma^2$,

$$
\mathbb E[\mu\Delta]=\eta N|\mu|\sqrt{\rho},
\qquad
\mathbb E[\Delta^2]=\eta^2\big[N^2\rho+N(1-\rho)\big].
\tag{4}
$$

Khi $\rho\to0$ với $|\mu|$ bị chặn, lợi ích tuyến tính tiến về 0, còn bình phương dịch chuyển tiến về $\eta^2N$. Nếu **giả sử thêm** tổn thất cũ cục bộ là $a\Delta^2/2$ với $a>0$, lợi ích ròng trong mô hình này âm khi $\rho$ đủ nhỏ. Nếu $a=0$ thì kết luận đó không theo sau. Với gradient đồng nhất bằng 0, (3) không xác định và bộ tối ưu khởi tạo mới có thể đứng yên.

(4) minh họa khả năng dịch chuyển dù tín hiệu yếu. Adam có moment thay đổi theo thời gian. Phương sai giữa các bước, phụ thuộc giữa token và việc policy liên tục đổi có thể làm (4) sai về độ lớn. MATC không dùng $\eta^2N$ làm sàn rủi ro cho Adam thật.

**Pha loãng theo token là giả thuyết.** Nếu $g=g_{\rm ảnh}+g_{\rm khác}$, phương sai có cả $2\operatorname{Cov}(g_{\rm ảnh},g_{\rm khác})$. Chỉ khi phần còn lại đóng góp ít cho trung bình nhưng làm tăng phương sai tổng thì việc giảm ảnh hưởng của nó mới có triển vọng. Trọng số ảnh có thể làm đổi cả trung bình lẫn phương sai. E2 đo hai đại lượng trên rollout độc lập và kiểm tra thứ hạng ngoài mẫu.

### 3.4. Text-First có thể làm lộ tín hiệu nào?

**Mệnh đề có điều kiện.** Giữ ViT và phân phối câu hỏi cố định. Với $p_i(l)=\nabla_{v_i}J_t(v_0,l)$, sau $T_0$ bước chỉ học Text ta có

$$
p_i(l_*)-p_i(l_0)
=\mathbb E\big[D_i^\top(e_{l_*}-e_{l_0})\big].
\tag{4a}
$$

Đây là hiệu của hai lần áp dụng (1). Nếu $p_i(l_0)=0$, tín hiệu kỳ vọng mới khác 0 khi và chỉ khi vế phải khác 0. Nếu $p_i(l_0)$ nhỏ, chuẩn mới ít nhất bằng chuẩn vế phải trừ $\|p_i(l_0)\|$. Điều kiện liên quan đến **đúng hướng** mà nhóm Vision điều khiển. Text học định dạng trả lời tốt hơn vẫn có thể để vế phải bằng 0.

Ví dụ cục bộ $J=\tfrac12+a l+b l v$ gần $(0,0)$ minh họa hai trường hợp. Nếu $ab\ne0$, một bước tăng theo gradient Text cho $l_*=\eta a$ và gradient Vision mới bằng $\eta ab$. Nếu $a=0$, cả hai gradient tại gốc bằng 0 dù $b\ne0$. Chọn đúng cặp cũng chưa tạo được bước đi nếu không có nguồn tín hiệu khác.

Các nhóm có cùng gradient kỳ vọng ban đầu có thể khác nhau về phân phối gradient mẫu, lịch sử và giá trị sau thích nghi. Mệnh đề chỉ nói về gradient kỳ vọng. Nó không bảo đảm Text-First tìm được đối tác thích hợp, gradient có trọng số sẽ tăng hay cả hai nhánh sẽ học tốt khi cùng mở. Đó là lý do cần xác nhận trực tiếp.

<a id="matc"></a>
## 4. MATC — Từ tín hiệu hiệu chuẩn đến quyết định mở ViT

### 4.1. Quy trình cho một nhiệm vụ

| Thời điểm | Quyết định | Thông tin được dùng |
|---|---|---|
| Trước khi học | Chọn ticket Text $L$, khóa ViT, học thật $T_0$ bước | Gradient gốc và độ nhạy hành vi cũ |
| Sau $T_0$ bước | Từ cùng checkpoint $\theta_*=(v_0,l_*)$, đề cử tối đa hai ticket Vision | Bước dự kiến theo loss gốc, tín hiệu token ảnh và hai loại độ nhạy lịch sử |
| Sau $H$ bước học thử | So từng ticket với tiếp tục chỉ học $L$ | Điểm đáp án mới trên cụm ảnh chưa dùng để đề cử hoặc học thử |
| Sau khi chọn | Giữ checkpoint thắng, tiếp tục học với mask cố định rồi cập nhật thống kê | Dữ liệu của nhiệm vụ hiện tại |

Ngân sách $K_L,K_V$ là số trọng số tối đa được mở. Có thể dùng ít hơn. Các nhóm trong mỗi nhánh rời nhau, chi phí $c_g$ bằng số trọng số thực. Dùng các bó kênh MLP trong cấu hình chính để có thể thay nhóm với chi phí gần bằng nhau. Mở rộng không gian tham số và đối chứng chỉ mở giao diện được xét riêng.

**Tách bước học, điểm đề cử và lợi ích thực.** Bước optimizer luôn sinh từ loss train gốc. Một batch độc lập đo xem bước ấy có đi theo chiều giảm loss gốc và có phù hợp với tín hiệu từ token nhạy ảnh không. Verifier trên tập xác nhận quyết định lợi ích tăng thêm của cả ticket. Chặng Text-First được giữ lại trên mọi nhánh.

### 4.2. Độ nhạy của token là tín hiệu đề cử

Giữ câu hỏi và tiền tố chuỗi sinh cố định. Với câu hỏi $m$, câu trả lời $s$ và token $u$, thay các token ảnh của từng ảnh bằng trung bình không gian của chính ảnh đó, riêng ở mỗi đường cấp đặc trưng. Ký hiệu kết quả là $\bar Z_m$. Tính ở trạng thái hiệu chuẩn, không truyền gradient qua phép đo,

$$
\delta_{msu}=
\left|\log\pi(y_{msu}\mid Z_m,Q_m,y_{ms,<u})
-\log\pi(y_{msu}\mid\bar Z_m,Q_m,y_{ms,<u})\right|.
\tag{5}
$$

Đại lượng này đo độ nhạy với việc xóa cấu trúc không gian. Một token dùng màu trung bình vẫn có thể có $\delta=0$. Giá trị lớn cũng có thể do đầu vào sau can thiệp nằm ngoài phân phối. E2 so với tráo ảnh tương thích về số token và tráo trọng số trong chuỗi. Không suy ra nhãn thị giác từ đáp án hay luật riêng của từng task.

Đặt $x_m=(I_m,Q_m)$, $\ell_{msu}(\theta)=\log\pi_\theta(y_{msu}\mid x_m,y_{ms,<u})$. Với GRPO, dùng tỷ số xác suất từng token so với policy sinh rollout $\theta_{\rm old}$,

$$
\tau_{msu}(\theta)=\exp\big(\ell_{msu}(\theta)-\ell_{msu}(\theta_{\rm old})\big),
\qquad w^0_{msu}=1,\quad w^w_{msu}=\operatorname{stopgrad}(w_{msu}).
\tag{6}
$$

$w$ là độ nhạy (5) được chặn và chuẩn hóa trong từng nhóm câu hỏi theo (20). Khi chấm Vis, nhân $w^w$ vào đóng góp của từng token trước khi cộng loss theo (19). Khi tính bước thử của optimizer, học thật và học xác nhận, luôn dùng $w^0$. V7 chuyển từ tỷ số cấp chuỗi sang tỷ số token để đặt MATC và các đối chứng của ICML trên cùng GRPO.

### 4.3. Tính Gain có dấu trên bước mà optimizer thực sự sẽ dùng

Ở mỗi lần hiệu chuẩn, tách cụm ảnh thành hai phần độc lập $A,B$ tại cùng $\theta$. Mỗi phần gồm $R$ minibatch, giữ cùng quy tắc sinh, kích thước batch, cách gom chuỗi và chuẩn hóa advantage như khi train. Không chia các câu trả lời của cùng câu hỏi sang hai phần. Mỗi bước thử dùng bản sao của cùng trạng thái optimizer đầu chặng, không nối các bước trong lúc hiệu chuẩn.

Gọi $g_{Xr,g}^{q}=\nabla_g\mathcal L^q_{Xr}(\theta)$ với $X\in\{A,B\}$. Gọi $u$ là thay đổi trọng số do optimizer đề xuất từ loss gốc trên mỗi batch.

$$
u_{Xr,g}=\operatorname{Step}_{g}(\theta,\mathrm{state},g_{Xr}^{0}),\qquad
\bar u_{X,g}=R^{-1}\sum_r u_{Xr,g},\qquad
\bar g_{X,g}^q=R^{-1}\sum_r g_{Xr,g}^q .
\tag{7}
$$

Step trả về trọng số sau trừ trước, gồm learning rate, moment, phép chặn và quy tắc decay thực. Dùng cùng learning rate dương ở bước đầu, khởi tạo Adam mới ở đầu mỗi chặng. Nếu gradient bằng 0, giữ nguyên quan sát đó. Nếu có global clipping phụ thuộc mask, phải tính lại bước cho toàn ticket đã đề cử hoặc dùng clipping theo nhóm thống nhất trong cả hiệu chuẩn và train. Không dùng bước tính với một mask để tuyên bố đúng cho mọi mask.

Điểm theo một chiều và điểm đối xứng là

$$
a_g^q(A,B)=-\frac{\langle\bar g_{B,g}^{q},\bar u_{A,g}\rangle}{c_g},
\qquad
S_g^q=\tfrac12\big[a_g^q(A,B)+a_g^q(B,A)\big].
\tag{8}
$$

$$
\mathrm{Gain}_g=S_g^0,\qquad
\mathrm{Vis}_i=S_i^w\quad (i\in\mathrm{Vision}),\qquad
\widehat d_{gk}^{\,2}=\frac{1}{2R}\sum_{X,r}u_{Xr,gk}^{\,2}.
\tag{9}
$$

**Gain** đo mức giảm tuyến tính của surrogate gốc trên batch độc lập. **Vis** đo độ phù hợp của cùng bước đó với surrogate nhạy ảnh. **Dịch chuyển** được ước lượng trực tiếp bằng bình phương bước gốc. Cả ba đều là đại lượng một bước. Nếu mọi bước gốc $u_{Xr,g}$ bằng 0, cả Gain lẫn Vis đều bằng 0. Khi đó việc đổi trọng số token ở phía chấm điểm không tự tạo ra một bước học khả thi. Không nhân điểm cục bộ với số bước còn lại rồi xem đó là dự báo reward dài hạn.

**Mệnh đề về nhiễu.** Cố định nhóm, checkpoint và trạng thái optimizer trước khi quan sát $A,B$. Nếu hai phần độc lập, cùng phân phối và có moment hữu hạn, ta có

$$
\mathbb E[S_g^q]=-\frac{1}{c_g}\langle\mathbb E[g_g^q],\mathbb E[u_g]\rangle .
\tag{9a}
$$

Nếu gradient gốc có trung bình 0, kỳ vọng của Gain bằng 0 ngay cả khi optimizer phi tuyến hoặc các tọa độ tương quan. Không cần giả định độc lập giữa tọa độ. Điều này không áp dụng tự động cho Vis khi chỉ gradient gốc có trung bình 0. Giữ nguyên dấu khi cộng theo nhóm. Việc chọn điểm lớn nhất trong nhiều nhóm vẫn có thể ưu tiên nhiễu. Do đó, **Gain dương không cấp quyền mở Vision**.

### 4.4. Đưa rủi ro quên vào khâu đề cử

Trước khi rời nhiệm vụ $s$, lấy mẫu trên dữ liệu còn được phép dùng, kể cả với các nhóm chưa mở. Với tọa độ $k$ trong nhóm $g$, lưu độ nhạy hành vi tích lũy

$$
\Omega_{t,gk}^{\pi}=\sum_{s<t}\mathbb E_{(I,Q)\sim\mathcal D_s,\,Y\sim\pi_{\theta_s}}
\left[(\partial_{\theta_{gk}}\log\pi_{\theta_s}(Y\mid I,Q))^2\right].
\tag{10}
$$

Với nhóm Vision $i$, lưu thêm độ nhạy của biểu diễn ảnh đã chuẩn hóa $\widetilde Z$. Ký hiệu $\widetilde D_i=\partial\operatorname{vec}(\widetilde Z)/\partial v_i$.

$$
F_{s,i}^Z=\frac1{c_i}\mathbb E_{I\sim\mathcal D_s}
\|\widetilde D_i(I)\|_F^2,\qquad
\Omega_{t,i}^Z=\gamma_0 F_{0,i}^Z+\sum_{s<t} F_{s,i}^Z .
\tag{11}
$$

$F_{0,i}^Z$ được đo trước khi học nhiệm vụ đầu, chỉ trên ảnh train của nhiệm vụ ấy. Nó phản ánh độ nhạy của mô hình ban đầu trên các ảnh này, không đại diện cho toàn bộ dữ liệu tiền huấn luyện. Đặt $\gamma_0=0$ nếu bỏ neo. Phụ lục C nêu cách đo mà không lập toàn bộ Jacobian.

Với $\Omega^Z=0$ cho Text, ước lượng chi phí trên mỗi tham số là

$$
C_g=\frac{1}{2c_g}\sum_{k=1}^{c_g}
\left(\Omega_{t,gk}^{\pi}+
\mathbf1_{g\in\mathcal P_V}\gamma_Z\Omega_{t,g}^Z\right)
\widehat d_{gk}^{\,2}.
\tag{12}
$$

$\Omega^\pi$ phản ánh độ nhạy của phân phối trả lời cũ. $\Omega^Z$ bổ sung độ nhạy ảnh theo mọi hướng, kể cả hướng từng ít được hỏi. Nó không cô lập riêng phần trực giao trong (2). Một nhóm rất nhạy vẫn có thể được cập nhật theo hướng vô hại. Cộng chi phí từng nhóm cũng bỏ qua triệt tiêu hoặc cộng hưởng liên nhóm. Vì vậy **Cost là chỉ dấu cần kiểm chứng**, không phải đơn vị điểm quên. E3 so nó với độ lớn bước đơn thuần và với chỉ dùng $\Omega^\pi$.

### 4.5. Xếp hạng để đề cử, so điểm đáp án với chỉ Text để quyết định

**Đề cử trong từng nhánh.** Gọi $P_g^0=\mathrm{Gain}_g$, $P_g^w=\mathrm{Vis}_g$. Với $m_+(x)$ là trung vị các phần tử dương trong tập nhóm còn tự do của cùng nhánh $M$, dùng

$$
R_g^q=\frac{P_g^q}{m_+(P^q)}
-\lambda_M\frac{C_g}{m_+(C)} .
\tag{13}
$$

Nếu toàn bộ chi phí bằng 0, bỏ số hạng chi phí. Nếu không có $P_g^q>0$, danh sách tương ứng rỗng. Với các nhóm có $P_g^q>0$, xếp giảm theo $R_g^q$ và lấy lần lượt nếu còn chỗ trong trần tổng và trần tầng. Khóa thứ tự giải hòa trước. Đây là quy tắc tham lam, không khẳng định tối ưu khi nhóm có kích thước khác nhau.

- **Text** dùng $q=0$ tại đầu nhiệm vụ. Học $T_0$ bước trên ticket $L$ đã chọn. Nếu $L$ rỗng, giữ checkpoint gốc, ghi chặng Text không hoạt động và hiệu chuẩn Vision tại đó.
- **Vision** chấm lại ở $\theta_*$. Một danh sách lấy từ Gain, một từ Vis. Bỏ danh sách rỗng và gộp mask trùng. Giữ cùng $L$ cho mọi thí nghiệm so sánh sau chặng Text. Danh sách Gain cho phép xét cả các ứng viên mà phép can thiệp ảnh bỏ sót.

Chuẩn hóa riêng làm mất thang tuyệt đối. Nhân mọi Gain dương với $10^{-9}$ không làm đổi thứ hạng hay điểm chuẩn hóa. **(13) chỉ trả lời nên thử vùng nào.**

**Xác nhận so với đóng băng ViT.** Trước khi xem tập xác nhận, khóa $M\le2$ ticket Vision khác rỗng. Từ cùng $\theta_*$ và trạng thái optimizer mới, chạy $H$ bước loss gốc trên từng $L\cup V_m$ và trên $L$ đơn thuần. Dùng cùng lịch prompt, sinh lại rollout theo từng policy. Nếu $M=0$, tiếp tục chỉ Text. Không dùng kết quả nhiệm vụ cũ ở bước này.

Tại mỗi cụm ảnh mới độc lập $b$ trong tập xác nhận, tính $d_{bm}$ bằng điểm đáp án trung bình của ứng viên $m$ trừ điểm của nhánh chỉ Text. Không cộng điểm định dạng hoặc thưởng giữ hành vi vào $d_{bm}$. Mỗi cụm có trọng số bằng nhau và $d_{bm}\in[-1,1]$. Chọn trước biên giả thuyết $0\le\delta_{\rm open}<1$, mức tăng quan sát tối thiểu $\delta_{\rm obs}\ge\delta_{\rm open}$ và mức sai số $0<\alpha<1$. Đặt $x_{bm}=(d_{bm}-\delta_{\rm open})/(1+\delta_{\rm open})$. Dùng phép kiểm định trung bình bị chặn ở Phụ lục B,

$$
E_m=\frac1{|\mathcal B|}\sum_{\beta\in\mathcal B}
\prod_{b=1}^n(1+\beta x_{bm}),\quad
\mathcal B=\{1/4,1/2,3/4,1\},\qquad
\mathcal A=\{m:E_m\ge M/\alpha,\ \bar d_m>\delta_{\rm obs}\}.
\tag{14}
$$

Ở đây $\bar d_m=n^{-1}\sum_b d_{bm}$. Ngưỡng $\delta_{\rm obs}$ chỉ áp dụng cho chênh lệch mẫu. Nếu $\mathcal A$ rỗng, giữ checkpoint chỉ Text. Nếu có nhiều phương án qua cổng, giữ các phương án cách $\max_{m\in\mathcal A}\bar d_m$ không quá $\delta_L$ rồi lấy phương án có tổng $\sum_{g\in V_m}c_g C_g$ thấp nhất. Giải hòa theo điểm đáp án rồi thứ tự đã khóa. Giữ nguyên trạng thái optimizer của phương án thắng và học tiếp số bước còn lại.

**Bảo đảm có giới hạn.** Gọi mở nhầm là chọn một ứng viên mà mức tăng điểm đáp án kỳ vọng trên nhiệm vụ mới so với chỉ Text tại bước $H$ không vượt $\delta_{\rm open}$. Theo các giả thiết độc lập ở Phụ lục B, xác suất mở nhầm trong một lần quyết định không quá $\alpha$. Không có bảo đảm về mức quên, về cuối nhiệm vụ hoặc về việc luôn đóng ViT trên tác vụ ký hiệu. Cổng có thể bỏ sót ticket đem lại lợi ích muộn hoặc chủ yếu giúp giữ kiến thức cũ. E3 đo cả hai loại bỏ sót.

## 5. Pilot — Hai bất đối xứng có thực sự gặp nhau ở Vision?

Ba thí nghiệm dùng chung checkpoint. E2 và E3 dùng chung thư viện ticket. Chạy chẩn đoán kể cả khi cổng MATC quyết định đóng ViT. Nếu chỉ đánh giá những nhóm đã được mở, ta sẽ không nhìn thấy chính các cơ hội bị bỏ sót.

| Thí nghiệm | So sánh chính | Kết quả làm thay đổi hướng nghiên cứu |
|---|---|---|
| **E1 · Nguy cơ quên** | Vision-only và Text-only ở cùng mức học mới | ViT không gây quên thêm hoặc giao diện mới là thành phần nhạy nhất |
| **E2 · Độ tin cậy của rollout** | Thứ hạng từ rollout và lợi ích học thực của từng nhánh | Chuẩn hóa, tăng rollout hoặc hiệu chuẩn lại sau Text đã đủ |
| **E3 · Hậu quả của chọn sai** | Thiệt hại học mới và giữ kiến thức khi đổi từng nhánh | Các ticket gần như học ngang nhau nhưng khác đáng kể về quên, hoặc ngược lại |

<a id="benchmark"></a>
### 5.1. Chọn bài thử từ cơ chế của MATC

**Benchmark chính** là chuỗi trong [Lai và cộng sự, ICML 2026, §4.1, Bảng 1 và Phụ lục A](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lai26h/lai26h.pdf). Giữ nguyên chiều học và trọng số đều theo nhiệm vụ khi tổng hợp.

**ScienceQA → TextVQA → VizWiz → GQA → Geometry3K → PathVQA → Super-CLEVR.**

MATC có cơ hội tạo khác biệt khi ba điều cùng xảy ra. Mô hình cũ đã khai thác được thông tin ảnh cần giữ. Nhiệm vụ mới có chi tiết thị giác mà chỉ học Text chưa khai thác hết. Rollout gốc khó chỉ ra đúng vùng Vision hữu ích, trong khi vẫn còn một số quyết định nhạy ảnh để hiệu chuẩn. **Ảnh khó hoặc lời giải dài riêng lẻ chưa đủ.** Nếu ViT hoàn toàn không truyền thông tin liên quan và mọi bước gốc bằng 0, Vis cũng thất bại theo (9).

| Ưu tiên chốt trước | Dự đoán từ phương pháp | Quan sát có thể bác bỏ |
|---|---|---|
| **P1 · GQA → Geometry3K** (4 → 5) | Cùng ảnh GQA có thể phục vụ nhiều câu hỏi về vật thể và quan hệ. Sửa ViT để đọc ký hiệu nhỏ trên hình học có thể ảnh hưởng cả các câu hỏi cũ khác nội dung. Nếu lời giải dài nhưng chỉ vài token nhạy ảnh, Vis có cơ hội hơn Gain. | Đề bài chữ đã đủ hoặc chỉ học Text đã giải được. Lời giải dài nhưng trọng số tráo cũng tốt ngang Vis. |
| **P2 · PathVQA → Super-CLEVR** (6 → 7) | Chuyển từ mô bệnh học sang tổ hợp thuộc tính và quan hệ trên ảnh tổng hợp. Kiểm tra chi phí đổi biểu diễn và chất lượng chọn nhóm khi không dựa vào đọc chữ. Đây cũng là cặp ở Bảng 12 của bài ICML. | PathVQA chủ yếu được giải bằng thiên lệch đáp án, hoặc Super-CLEVR chỉ cần đổi cách suy luận. Khi đó ít cơ sở để kỳ vọng mở ViT. |
| **Đối chứng · TextVQA → VizWiz** (2 → 3) | Theo dõi mất khả năng đọc chữ cũ. Trên ảnh mờ hay câu không thể trả lời, dự đoán lợi ích mở ViT nhỏ hơn nếu chỉ cần học cách từ chối. | Mở ViT vẫn giúp đọc được chi tiết trên ảnh kém chất lượng. Kiểm tra riêng mẫu trả lời được và không trả lời được nếu có nhãn. |
| **Đối chứng trong ScienceQA** | Theo [ví dụ chuẩn bị dữ liệu](https://github.com/zhhvvv/rft_vs_sft/blob/c97d5639a931324e9e4ff8ec1e1c4fb3a46c83d4/dataset_download_and_format_demo/dataproc.ipynb), dùng phần có ảnh. Nếu có bản không ảnh, chỉ dùng ở phân tích phụ về ngôn ngữ và định dạng. | Lợi ích tương tự trên mẫu không ảnh làm yếu cách giải thích dựa trên tín hiệu thị giác. |

P1 là phép thử chính cho **sự giao nhau của hai gap**. P2 kiểm tra phạm vi khái quát. Chạy hai pilot độc lập từ cùng mô hình nền, mỗi pilot chỉ học cặp đã định. Khi xác nhận, lặp phép so chính từ checkpoint sau **đủ bốn** và **đủ sáu** nhiệm vụ trước, đo quên trên toàn bộ lịch sử và riêng nhiệm vụ ngay trước. Hai cặp rút gọn không thể thay cho kết quả chuỗi bảy nhiệm vụ. Không thay cặp nếu kết quả âm.

**Huấn luyện và chấm điểm.** Dùng prompt CoT theo Hình 5, trả lời trong `\boxed{...}` sau khối `<think>...</think>`. Theo (7) của bài ICML, $r^{\rm train}=0{,}9r_{\rm acc}+0{,}1r_{\rm format}$. Verifier so đáp án sau chuẩn hóa theo giao thức đã khóa. $J$, (14) và E1–E3 chỉ dùng $r_{\rm acc}$ trên câu trả lời sinh mới. [Mã chấm của tác giả](https://github.com/zhhvvv/rft_vs_sft/blob/c97d5639a931324e9e4ff8ec1e1c4fb3a46c83d4/EasyR1/examples/reward_function/math.py) lấy đáp án từ khung nên lỗi định dạng vẫn có thể làm mất điểm. Báo tỷ lệ trích xuất được, điểm định dạng và phân tích phụ với bộ trích xuất đáp án cuối đã khóa, kể cả khi thiếu khung. Không dùng phân tích phụ để chọn ticket.

| Cấu hình pilot đề xuất | Quy tắc chung cho hai cặp |
|---|---|
| Mô hình và lịch | Qwen2.5-VL-3B-Instruct, BF16, ba seed ghép cặp. Học task cũ 128 bước GRPO toàn mô hình, lưu thống kê (10)–(11) khi còn quyền dùng train, nhân bản cùng checkpoint cho mọi nhánh của seed. Task mới có $N_T=64$ bước giữ lại, $T_0=10$, $H=4$, còn 50 bước. |
| Sinh và tối ưu | Mỗi bước có 16 prompt, $G=8$ rollout mỗi prompt, nhiệt độ 1, top-p 1, tối đa 1.024 token trả lời. GRPO (19), AdamW, learning rate $10^{-6}$ cố định, không warmup hay weight decay, $\beta_{\rm KL}=0{,}01$. Reset optimizer đồng bộ ở ranh giới chặng. |
| Ticket | Cho phép tái sử dụng, $K=1\%$ tổng số trọng số MLP đủ điều kiện, $K_V=K_L=K/2$. Ghép số trọng số thực. Giới hạn mỗi tầng theo tỷ lệ dung lượng MLP của tầng trong nhánh, làm tròn đến bó gần nhất trong trần tổng. |
| Hiệu chuẩn | $C_L,C_V$ mỗi phần 128 cụm, chia $A,B$ mỗi nửa 4 minibatch × 16 prompt. $\delta_{\max}=5$, $\varepsilon_w=0$, $\lambda_L=\lambda_V=1$, $\gamma_Z=1$, $\gamma_0=0{,}5$ với chuẩn hóa ở Phụ lục C. |
| Cổng | $M\le2$, $\alpha=0{,}05$, $\delta_{\rm open}=0$, $\delta_{\rm obs}=0{,}005$. So từng ứng viên với đúng nhánh $L$ ở bước 14. Không xem lại cổng khi thay đề cử. |

**Chia trước theo ảnh hoặc bài gốc.** Gộp các câu hỏi, bản sao và biến thể cùng nguồn trước khi chia. Kiểm tra trùng giữa các task, ưu tiên bảo toàn test và loại bản trùng khỏi train. Giữ một prompt cố định mỗi cụm khi đo, ngoại trừ phân tích nhiều câu hỏi E1. Dành các phần sau từ train của từng cặp. Bộ đánh giá chính vẫn được niêm phong.

| Phần | Số cụm mục tiêu | Ai dùng và dùng khi nào |
|---|---:|---|
| $O_A,O_B$ | 128 mỗi phần, task cũ | Chỉ bộ đánh giá giữ trước khi học task cũ. Không tham gia lịch sử. |
| $C_L,C_V$ | 128 mỗi phần, task mới | Thuật toán chọn $L$ và đề cử $V$. |
| $D_{\rm train}$ | Phần train còn lại | Học thật và học thử. Lặp prompt theo lịch chốt trước nếu cần. |
| $D_{\rm gate}$ | 512, task mới | Chỉ mở một lần sau khi khóa mọi ứng viên và đối chứng. |
| $D_{\rm lib},D_{\rm diag}$ | 64 và 128, task mới | Bộ đánh giá lập thư viện và chấm độc lập ở hai mốc E2. |
| $E_A,E_B$ | 128 mỗi phần, task mới | Bộ đánh giá đo Learn, tách hẳn khỏi cổng. |

Mục tiêu là 1.216 cụm task mới ngoài phần học. Kiểm kê số cụm thật trước, đặc biệt với Geometry3K. Nếu thiếu, ưu tiên giữ tối thiểu 256 cụm học và các tập chẩn đoán độc lập, giảm số cụm cổng trước khi xem điểm. Dưới 128 cụm cổng chỉ chạy chẩn đoán trước cổng trong pilot. Nếu vẫn thiếu, báo không đủ dữ liệu cho phép so tương ứng. Không mượn test hoặc tái sử dụng cụm để tăng cỡ mẫu. Mỗi cụm đánh giá trong pilot và cổng được chấm bằng điểm trung bình của bốn câu trả lời sinh mới. Đơn vị độc lập là cụm ảnh.

**Kiểm tra khả năng diễn giải.** Trước khi mở báo cáo E1–E3, khóa mask, seed, mọi mốc và quy tắc chạy dài. Bộ đánh giá đo điểm cũ trước và sau học cũ, so ảnh thật với ảnh tráo khớp kích thước, và so với đoán theo tần suất nhãn khi phù hợp. Ở task mới, báo tỷ lệ nhóm có cả đáp án đúng lẫn sai, khoảng còn có thể học và lợi ích thật của cập nhật chung so với chỉ Text. Khi điểm cũ sát sàn hoặc không thấy bằng chứng dùng ảnh, chưa đủ căn cứ kết luận về quên thị giác. **Không đòi hỏi mô hình đã dùng tốt ảnh mới từ đầu**, vì như vậy sẽ loại chính trường hợp có điểm mù. Báo cả các trường hợp thiếu tín hiệu.

Trong lúc học task mới, thuật toán chỉ có $C_L,C_V,D_{\rm train},D_{\rm gate}$ của task này và thống kê tổng hợp. Không chuyển kết quả chẩn đoán, dữ liệu cũ hay điểm cũ cho bộ chọn. Mọi thông tin từ câu hỏi phụ, nhãn loại ảnh và độ dài lời giải chỉ phục vụ diễn giải.

### 5.2. Đo học mới và quên trên cùng checkpoint

Với $m$ là quy trình cập nhật từ đầu nhiệm vụ $t$, ký hiệu $\theta_h^m$ là checkpoint sau $h$ bước thực giữ lại. Đặt

$$
L_h(m)=J_t(\theta_h^m)-J_t(\theta_0),\qquad
F_h(m)=\frac1{t-1}\sum_{s<t}
\big[J_s(\theta_0)-J_s(\theta_h^m)\big],\quad t>1.
\tag{15}
$$

Ở pilot, $J_s$ là kỳ vọng điểm đáp án ở cùng chế độ sinh trên các cụm giữ riêng. Learn cao hơn và Forget thấp hơn là tốt hơn. Forget âm nghĩa là điểm cũ tăng. Khi phân tích một thay thế từ $\theta_*$, báo thêm thay đổi so với $\theta_*$ để cô lập lợi ích sau Text-First. Mọi so sánh triển khai vẫn tính cả chặng Text từ $\theta_0$. Không đồng nhất $H$ bước sau khởi động với $H$ bước từ đầu nhiệm vụ.

So phương pháp $m$ với đối chứng $b$ bằng $\Delta L=L_h(m)-L_h(b)$ và $\Delta F=F_h(m)-F_h(b)$. Đề xuất $\tau_L=\tau_F=0{,}01$ cho cải thiện có ý nghĩa, $\delta_L=\delta_F=0{,}005$ cho mức suy giảm chấp nhận được. Đây là ngưỡng nghiên cứu, không phải kết quả.

| Kết luận | Điều kiện trên Learn | Điều kiện trên Forget |
|---|---|---|
| Học thêm và không quên quá dung sai | $\Delta L\ge\tau_L$ | $\Delta F\le\delta_F$ |
| Giảm quên và không mất quá nhiều khả năng học | $\Delta L\ge-\delta_L$ | $\Delta F\le-\tau_F$ |

Kiểm tra cả hai điều kiện trên cùng dòng bằng cận bất lợi của các khoảng bất định. Để gọi hai mức Learn tương đương, khoảng của $\Delta L$ phải nằm trọn trong $[-\delta_L,\delta_L]$. Không tìm thấy khác biệt chưa đủ để kết luận tương đương.

<a id="e1"></a>
### 5.3. E1 — Vision có dễ gây quên hơn ở cùng khả năng học?

**Gap 1.** Trên P1, học Geometry3K bằng ViT có làm GQA giảm nhiều hơn học bằng LLM ở cùng Learn dương? Đo $F_{\rm Vision\ only}-F_{\rm Text\ only}$ rồi lặp trên P2. Để ủng hộ Gap 1, cận dưới của chênh lệch Forget phải đạt 1 điểm phần trăm và hai mức Learn phải tương đương theo §5.2. Kiểm tra riêng việc thêm Vision vào một ticket Text có cải thiện cặp Learn–Forget hay không.

| Nhánh từ cùng $\theta_0$ | Phân bổ | Mục đích |
|---|---|---|
| Chỉ Text, ViT cố định | $K$ cho LLM | Mốc đóng băng ViT với đầy đủ ngân sách |
| Chỉ Vision | $K$ cho ViT khi đủ chỗ | So trực tiếp hậu quả sửa biểu diễn |
| Vision + Text từ bước đầu | $K_V+K_L=K$ | Lợi ích phân bổ cho Vision ở cùng ngân sách |
| Chỉ giao diện | Chỉ merger hoặc projector | Kiểm tra nút thắt trung gian. Báo số tham số thực |
| Cùng ticket Text $L$, có hoặc không mở Vision sau $T_0$ | Giữ nguyên $L$ | Lợi ích biên khi mở ViT. Ghi riêng vì ngân sách thực khác nhau |

Dùng cùng quy tắc xếp hạng theo Gain gốc, chưa phạt lịch sử, cho ba nhánh MLP đầu. Ghép số trọng số thực, số bước, learning rate, prompt, seed và lịch optimizer. Nếu không ghép được thì báo riêng. Đo thêm mask ngẫu nhiên khớp tầng và đối chiếu thư viện E3 để tránh kết luận ViT vô ích chỉ vì rollout chọn sai ViT. Đo riêng MATC đầy đủ khi đánh giá phương pháp.

**Ghép mức học.** Lưu các mốc 4, 10, 16, 32, 48, 64. Đặt trước các đích Learn +1, +2 và +4 điểm phần trăm. Trên $E_A$, với mỗi đích lấy mốc gần nhất của từng nhánh trong $\delta_L$, giải hòa bằng mốc sớm hơn. Phép so chính dùng đích chung cao nhất tìm được trên $E_A$. Kiểm tra trên $E_B$ rằng cả hai có Learn dương, chênh lệch tương đương theo §5.2 rồi mới diễn giải hiệu Forget trên $O_B$. Đổi vai hai nửa để kiểm tra độ bền. Báo cả đường Learn–Forget, so cùng số bước, cùng GPU-giờ và tỷ lệ ghép thành công. Nếu Vision không học được hoặc hai miền không giao nhau, đánh dấu chưa phân định.

**Kiểm tra cơ chế dùng chung ảnh.** Đo $d_Z=\mathbb E_I\|\widetilde Z_{v_h}(I)-\widetilde Z_{v_0}(I)\|^2$ trên ảnh cũ và mới. Khi có nhiều câu hỏi cùng ảnh, giữ câu hỏi phụ ngoài train. So mức giảm điểm trên câu phụ cần chi tiết khác với câu phụ dùng cùng chi tiết, rồi so chênh lệch đó giữa Vision và Text ở cùng Learn. Chỉ dùng phân nhóm có sẵn hoặc gán độc lập trước khi xem kết quả để đánh giá. Thiếu dữ liệu thì báo độ phủ, không sinh luật giám sát cho từng task.

Với giao diện cố định, chấm thêm bốn trạng thái $(v_0,l_0),(v_h,l_0),(v_0,l_h),(v_h,l_h)$ trên cùng dữ liệu cũ. Thay lại ViT cũ giúp kiểm tra đóng góp của trạng thái Vision. Đổi chéo không tái tạo đường học. Báo thêm thay đổi của chênh lệch điểm giữa ảnh đúng và ảnh tráo trên GQA và PathVQA. Nếu chỉ thấy drift lớn mà không thấy giảm điểm, chưa xác nhận Gap 1. Nếu tác động nằm chủ yếu ở merger, thu hẹp phát biểu về ViT.

<a id="e2"></a>
### 5.4. E2 — Rollout có xếp sai Vision nhiều hơn Text?

**Gap 2.** Với cùng quyền cập nhật, rollout có bỏ qua các bó Vision thật sự giúp trả lời tốt hơn khi học cùng Text? Trên P1, dự đoán mức bỏ sót tăng khi các quyết định cần ảnh tập trung trong ít token. P2 cho biết hiện tượng có còn khi bỏ yếu tố đọc ký hiệu.

**Thư viện chung với E3.** Trên $D_{\rm lib}$ ở đầu task mới, dùng một lượt dựng thư viện riêng đã khóa để xếp theo chuẩn gradient gốc chia căn số trọng số. Trong mỗi nhánh, cố định lõi $7/8$ ngân sách nhánh. Giữ một bó biên trong mask và bốc bốn bó thay thế ngoài mask, trong đó ít nhất hai bó từ nửa dưới thứ hạng. Phân tầng theo độ sâu, ghép số trọng số và ghi sai lệch. Mỗi lựa chọn gồm lõi và một bó. Dùng **cùng chỉ số tham số** qua hai mốc và các seed. Không dựng lại thư viện theo kết quả học thử.

Tại mỗi $\theta_a$, $a\in\{0,*\}$, chạy $H=4$ bước GRPO cho 25 tổ hợp $(V_i,L_j)$ với $i,j=1,\ldots,5$, thêm năm nhánh $(\varnothing,L_j)$ và năm nhánh $(V_i,\varnothing)$. **35 đường học** dùng cùng optimizer mới, lịch prompt và seed ghép cặp. Ký hiệu $\varnothing$ là khóa cả nhánh. Tại $\theta_*$ mọi ô thừa hưởng cùng trọng số Text sau khởi động. Đổi $j$ chỉ thay quyền cập nhật tiếp theo. Đây là phép đo chẩn đoán, còn MATC triển khai giữ nguyên $L$.

**Đo đúng bước dùng để cập nhật.** Trên các bó đã bốc trước, so $\widehat d_{gk}^{\,2}$ với bình phương dịch chuyển thực sau một bước trên minibatch mới. So Gain với mức giảm loss gốc trên một batch độc lập giữ cố định rollout, policy sinh và advantage. Đánh giá riêng reward từ chuỗi sinh mới sau bước 1 và bước 4. Lặp với dự báo từ gradient có trọng số ở cả hai phía như bản cũ để đo tác hại của lệch mục tiêu hiệu chuẩn và huấn luyện.

**Đích đánh giá độc lập.** Đặt $U^a_{ij}=J_t(\theta^a_{ij,H})-J_t(\theta_a)$. Đo lợi ích thêm Vision $B^a_{V,i\mid j}=U^a_{ij}-U^a_{\varnothing j}$ và thêm Text $B^a_{L,j\mid i}=U^a_{ij}-U^a_{i\varnothing}$. Với cùng đối tác, trừ đi mốc cố định giữ nguyên thứ hạng nhưng cho biết mở nhánh có lợi hay gây hại. Chấm bó biên bằng $D_{\rm diag}$, đánh giá lợi ích bằng $E_A,E_B$. Trước tiên dùng chuẩn gradient gốc trên mỗi căn tham số làm điểm $S$. Khi chuyển sang Gain hoặc Vis, lấy trung bình các nhóm theo số trọng số. Chưa trừ Cost khi chỉ xét Learn.

$$
r_V^a=\tfrac15\sum_j\operatorname{Spearman}_i(S^V_i,B^a_{V,i\mid j}),
\qquad
r_L^a=\tfrac15\sum_i\operatorname{Spearman}_j(S^L_j,B^a_{L,j\mid i}).
\tag{16}
$$

Phép so chính là $r_V^0-r_L^0$ với cách chấm gốc. Gap 2 được ủng hộ khi chênh lệch này âm ổn định, số lần bỏ sót hữu ích ở Vision cao hơn và kiểm soát thang đo, nhiễu chưa giải thích hết chênh lệch. Báo từng hàng, cột và độ lặp lại khi chia đôi đánh giá. Nếu thứ hạng thật phẳng hoặc đảo mạnh giữa hai nửa, ghi chưa phân định thay vì gán tương quan bằng 0. Năm lựa chọn chỉ phản ánh vùng thay thế đã lấy mẫu.

**Bỏ sót có hậu quả** xảy ra khi một bó ngoài mask thuộc nửa dưới thứ hạng ban đầu, sau cùng chặng Text lại có $B^*_{V,i\mid j}>0$ và hơn lựa chọn đầu của rollout ít nhất $\tau_L$ với cùng $j$, được kiểm lại ở nửa dữ liệu độc lập. Báo tỷ lệ trên số đối tác đủ độ phân giải và làm phép đối xứng cho Text. E3 kiểm tra liệu lợi ích này có phải trả bằng quên hay không.

| Nguồn sai số cần phân biệt | Can thiệp và dấu hiệu quyết định |
|---|---|
| Lệch thang giữa nhánh | Cùng rollout, so xếp chung, chia ngân sách và chuẩn hóa theo tầng. Đo tỷ trọng Vision được chọn lẫn thứ hạng nội bộ. Nhân toàn nhánh với một hằng số chỉ thay đổi cạnh tranh liên nhánh. |
| Nhiễu ước lượng | Trên cùng prompt, dùng 4, 8, 16 rollout lồng nhau và hai lượt sinh độc lập. Báo chuẩn gradient tại đầu vào decoder, giao diện và ViT, cosine giữa hai lần ước lượng cùng nhóm, tỷ số tín hiệu trên nhiễu và độ lặp lại thứ hạng. Suy hao qua các tầng là chẩn đoán phụ. Nếu tăng mẫu khắc phục được, thu hẹp phát biểu về điểm mù. |
| Pha loãng theo token | Chốt ngưỡng dài/ngắn theo trung vị độ dài trên $D_{\rm lib}$. Đo tỷ lệ tổng $\delta$ mà 10% token nhạy nhất chiếm, báo riêng chuỗi có tổng bằng 0. So Vis với Gain, trọng số tráo trong chuỗi và ảnh thay thế khớp số token. Đo thêm điểm trên từng nhóm độ dài đã ấn định từ rollout ban đầu của cùng prompt đánh giá, trước học thử. |
| Text làm lộ tín hiệu | So điểm ở 0 với $U^0$, điểm ở $*$ với $U^*$. Sau đó **dùng cả điểm cũ và mới dự báo cùng $U^*$**. Theo dõi từng bó đổi hạng, thay đổi lợi ích thật và độ nhạy ảnh. So thêm khi loại phần thưởng định dạng khỏi cách chấm gradient trên cùng rollout. |
| Hiệu chuẩn lại thông thường đã đủ? | Tại cùng $\theta_*$ so chuẩn gradient mới, Gain và Vis, cùng $L$, cùng lịch và chưa có Cost. Trong E3, cho đối chứng hai đề cử gốc độc lập và cùng cổng, hoặc dùng chi phí dư tăng số rollout. |

**Tách thời điểm mở khỏi thời điểm đo.** Giữ cách chấm gốc và tổng số bước. So mở cả hai từ đầu, chấm Vision ở đầu nhưng mở sau $T_0$, rồi chấm lại và mở sau $T_0$. Hai nhánh trì hoãn có cùng $L$, checkpoint và số bước Vision. So hai nhánh này để đo riêng giá trị của chấm lại. Chỉ sau đó mới thêm Vis.

**Đối chứng đúng ảnh.** Trên các bó bốc trước, lấy cùng một bước thử $v'-v_0$. Đo ảnh hưởng lên câu trả lời khi cộng vào $Z_{v_0}(I)$ phần thay đổi $Z_{v'}(I)-Z_{v_0}(I)$ của chính ảnh đó hoặc của ảnh khác khớp chuẩn và số token. Đối chiếu tại $l_0$ và $l_*$. Hiệu ứng đặc hiệu cho ảnh sau Text củng cố giả thuyết bộ đọc thay đổi. Can thiệp tráo có thể ra ngoài phân phối, nên kết luận chính dựa vào điểm trên ảnh thật.

**Điều kiện thu hẹp Gap 2.** Gradient Vision nhỏ nhưng thứ hạng tốt ngang Text không xác nhận bất đối xứng hiệu chuẩn. Nếu tăng rollout hoặc hiệu chuẩn lại thông thường đã đủ, ưu tiên giải pháp đơn giản hơn. Nếu sau Text chỉ cải thiện định dạng mà không cải thiện xếp hạng hoặc lợi ích đúng ảnh, chưa có bằng chứng cho cơ chế đánh thức tín hiệu.

<a id="e3"></a>
### 5.5. E3 — Chọn sai gây thiệt hại bao nhiêu và có dự báo được không?

**Nối hai gap.** Trên P1, có ticket đọc hình tốt hơn mà vẫn giữ GQA, hoặc giữ GQA tốt hơn ở cùng mức học hình học không? Lặp trên P2 với Super-CLEVR và PathVQA. Đo trên các ứng viên kể cả khi cổng đóng.

**Đo trên cùng các ô.** Gắn $(L_{ij},F_{ij})$ theo (15) cho cả 25 ô tại mỗi mốc. Với mỗi Text $j$ cố định, gọi $b$ là ô có Vision được rollout xếp đầu. Trong tập $\mathcal M_j$ gồm năm lựa chọn Vision, đo hai cơ hội bị bỏ lỡ,

$$
\begin{aligned}
R_L(b)&=\max_{m\in\mathcal M_j:\,F_m\le F_b+\delta_F}(L_m-L_b),\\
R_F(b)&=\max_{m\in\mathcal M_j:\,L_m\ge L_b-\delta_L}(F_b-F_m).
\end{aligned}
\tag{17}
$$

Làm ngược lại khi giữ Vision cố định. $R_L$ đo mức có thể học thêm khi hạn chế tăng quên. $R_F$ đo mức có thể giảm quên trong khi vẫn học đủ. So hai nhánh ở cùng chi phí và báo cả độ phân tán, độ lặp lại của từng hiệu số qua seed. Với mức quên, so thêm độ phân tán giữa các thay thế Vision và giữa các thay thế Text trong tập có Learn tương đương. Nếu các ticket Vision khác nhau rất ít thì xếp sai thường xuyên vẫn có thể gây hậu quả nhỏ.

**Giảm thiên lệch do chọn cực đại.** Dùng hai seed và $E_A,O_A$ để chọn ô tham chiếu cho từng mốc đã định, rồi kiểm lại cả ràng buộc và hiệu số trên seed còn lại với $E_B,O_B$. Luân phiên seed và đổi vai hai nửa. Báo ước lượng âm, ràng buộc không xác nhận được và tỷ lệ cặp đủ độ phân giải. Nếu bộ chọn thay đổi theo seed, cố định chỉ số mốc của seed được giữ lại khi chọn đối thủ tham chiếu. Không áp dụng cách ghép chỉ số qua seed cho các ticket ngoài thư viện không có cùng danh tính.

**E3 nối trực tiếp với E2.** Với mỗi bó Vision mà E2 đánh dấu bị bỏ sót trên $E_A$, theo dõi cùng bó qua bốn cột gồm thứ hạng sau Text, có lọt danh sách Gain hoặc Vis, có qua cổng, và hiệu số Learn–Forget trên $E_B,O_B$. Đếm cả trường hợp Vis đề cử được bó hữu ích nhưng Cost loại đúng vì gây quên, lẫn trường hợp Cost loại nhầm. Đổi vai hai nửa để kiểm tra độ bền. Qua đó có thể xác định MATC sửa đúng lỗi của rollout hay chỉ tình cờ tìm được một mask khác tốt hơn.

**Ba phép kiểm tra quyết định.** Giữ nguyên bộ chấm nhiệm vụ. So cặp có cùng ngân sách khi đo giá trị xếp hạng. Chỉ đưa mốc khóa cả nhánh vào phép đo lợi ích mở nhánh.

1. **Stability.** Với các cặp có Learn tương đương, so khả năng dự báo thứ tự Forget bằng độ dài bước, chỉ $\Omega^\pi$, chỉ $\Omega^Z$, và cả hai. So phương án thật khi bật hoặc tắt $\gamma_Z$, giữ cùng lịch Text, số ứng viên và cổng. Chỉ giữ thành phần thị giác nếu bổ sung thông tin ngoài hai mốc độ dài bước và hành vi, hoặc cải thiện kết quả triển khai được xác nhận độc lập.
2. **Sàng lọc và cổng.** Trên thư viện chẩn đoán, giữ $L_j$ cố định và áp dụng cùng quy tắc đề cử cho các bó Vision thay thế. Tính riêng từng $j$, dùng $(\varnothing,L_j)$ làm mốc. Các cổng mô phỏng này chỉ phục vụ phân tích, không được dùng để chọn $j$ hay mở lại cổng thật. Đối chiếu cơ hội theo (17) ở toàn bộ lựa chọn, ở tập đề cử và sau quyết định cuối, với cùng mốc chỉ Text được bổ sung vào từng tập. Giữ tách biệt kết quả của MATC chạy trên toàn mô hình. Báo số lần đề cử bỏ sót, cổng từ chối ứng viên thực sự hữu ích, mở khi không có lợi ích và từ chối vì thiếu độ chính xác. Điểm cũ chỉ phục vụ phân tích hồi cứu.
3. **Giá trị triển khai.** So checkpoint mà MATC thực sự giữ với chỉ Text, hiệu chuẩn lại sau cùng chặng Text, ticket ngẫu nhiên và cùng phương pháp bỏ từng thành phần. Đặc biệt, so với hai đề cử từ rollout gốc có cùng số lượt học thử để tách lợi ích của Vis khỏi lợi ích được thử thêm một lần. Báo cả số tham số mở thực, không chỉ trần ngân sách.

**Theo dõi đến cuối nhiệm vụ.** Chốt trước một bảng con $2\times2$ từ mỗi thư viện gồm một lựa chọn gốc và một bó ngoài mask bốc trước cho mỗi nhánh. Từ cùng mốc sau Text, học dài cho bốn ô này, hai ứng viên MATC nếu có, chỉ Text và đối chứng hiệu chuẩn lại. Giữ các đường E1 từ đầu nhiệm vụ để đối chiếu. Gộp đường học trùng hệt. Báo bao nhiêu ứng viên có lợi ở bước 14 còn giữ được lợi ích ở bước 64 và ngược lại. Học tiếp cả phương án bị cổng từ chối chỉ trong luồng đánh giá để phát hiện lợi ích muộn. Không suy kết quả dài hạn cho toàn bộ 25 ô.

<a id="decision"></a>
### 5.6. Chi phí, độ bất định và tiêu chí quyết định

**Chi phí.** Với $M$ ứng viên, các đường từ $\theta_*$ cần $(M+1)H$ bước. Giữ lại $H$ bước của nhánh thắng, nên phần huấn luyện phát sinh là $MH\le8$ bước khi $H=4$. Chi phí này chưa gồm sinh rollout, hai lần hiệu chuẩn, đo trọng số ảnh, tính lịch sử và chấm cổng. Hai bảng chẩn đoán trên hai chuyển tiếp và ba seed cần $2\times35\times4\times2\times3=1.680$ bước ngắn trước khi gộp các đường trùng, chưa tính khởi động, E1 hay học dài. Không chạy bảng khi triển khai. Báo GPU-giờ, token sinh và bộ nhớ đỉnh. So ở cùng số bước giữ lại và ở cùng tổng GPU-giờ.

**Độ phân giải.** Báo riêng từng task và seed. Lấy mẫu lại theo cụm ảnh, giữ ghép cặp qua các phương pháp, mốc và mask. Giữ các câu hỏi cùng ảnh GQA hoặc PathVQA trong cùng cụm, phân tích hai chuyển tiếp riêng. Lặp khâu chọn tham chiếu trong mỗi lần lấy mẫu lại. Khi xác nhận một so sánh chính, dùng khoảng hai phía 97,5% trên mỗi trục để kiểm soát đồng thời hai tiêu chí ở mức 95% nếu từng khoảng đạt độ phủ danh định. Với ba seed, các khoảng theo ảnh chỉ mô tả bất định có điều kiện trên các lần huấn luyện này. Báo riêng biến thiên qua seed. Lặp với thư viện mới khi xác nhận để đo độ nhạy với cách lấy bó. Dùng dữ liệu xác nhận mới khi chọn hướng sau pilot.

**Giới hạn của pilot.** Với độ lệch chuẩn ghép cặp theo cụm là $0{,}1$, khoảng 95% có nửa độ rộng $0{,}005$ cần xấp xỉ 1.537 cụm. Với 128 cụm, nửa độ rộng khi ấy vào khoảng 1,73 điểm phần trăm. Vì vậy E1–E3 chủ yếu giúp phát hiện hiệu ứng lớn. Dùng phương sai từ pilot để chốt số cụm đánh giá độc lập cho lần xác nhận ở §6. Nếu thiếu, báo chưa phân định và không nới dung sai sau khi xem điểm.

**Giới hạn của cổng.** Khi $M=2$ và $\delta_{\rm open}=0$, AM–GM cho $E_m\le\tfrac14\sum_{\beta\in\mathcal B}(1+\beta\bar d_m)^n$. Để vế phải đạt 40, mức tăng quan sát cần ít nhất khoảng **0,93 điểm phần trăm ở 512 cụm** và **3,75 điểm ở 128 cụm**. Đây là cận cần, độ phân tán của hiệu số có thể khiến yêu cầu thực tế cao hơn. Trong mô phỏng B.4, với lợi ích thật 1 điểm và 512 cụm, một ứng viên chỉ qua cổng khoảng 20% số lần. Trước khi khóa $n$, mô phỏng lại với phân phối sai khác từ lượt kỹ thuật độc lập. Luôn báo điểm trước cổng và kết quả khi học tiếp. Cổng đóng thường xuyên chưa đủ để suy ra ViT vô ích.

**Nếu cần kiểm tra nhanh**, chạy P1 trước. Sau khi kiểm tra điểm cũ và ảnh tráo, chạy E1 cùng hai bảng E2 trên một seed, tổng cộng 280 bước ngắn cho phần bảng. Tái sử dụng chính các ô đó để đo E3 trước cổng. Chỉ dùng lượt này để kiểm tra tín hiệu và chi phí. Hoàn tất ba seed, P2 và các đường học dài trước khi quyết định về hai gap.

| Quan sát lặp lại trên dữ liệu độc lập | Quyết định tiếp theo |
|---|---|
| E1 thấy rủi ro lớn hơn, E2 thấy xếp sai nhiều hơn và E3 thấy tổn thất thực ở Vision | Hai gap gặp nhau. Chỉ tiến tới tuyên bố cải thiện continual learning nếu phương án giữ lại đạt §5.2 ở cuối nhiệm vụ. |
| Vision hữu ích nhưng không gây quên nhiều hơn | Giữ câu hỏi hiệu chuẩn. Thu hẹp phát biểu về bất đối xứng quên. |
| Chỉ Text đủ tốt ngay cả khi đối chiếu với thư viện hỗn hợp có độ phủ thích hợp | Hạ ưu tiên mở Vision trong miền đó. |
| Hiệu chuẩn lại sau Text ngang MATC ở cùng chi phí | Chưa thấy giá trị riêng của cách chấm Vision mới. Ưu tiên biến thể đơn giản. |
| Các ticket học gần ngang nhau nhưng quên khác nhau | Ưu tiên dự báo rủi ro. Nếu cổng thường loại phương án giảm quên, đánh giá một biến thể cho phép không kém về Learn trong nghiên cứu tiếp theo. |
| Gain hoặc Cost không dự báo được nhưng thư viện có cơ hội | Sửa đại lượng dự báo tương ứng. Nếu tín hiệu chỉ xuất hiện với đối tác khác, kiểm tra Phụ lục E. |
| Khoảng bất định quá rộng, thứ hạng không lặp lại hoặc kết quả đảo chiều cuối task | Chưa kết luận. Tăng độ phân giải đúng chỗ hoặc điều chỉnh chân trời đo trên lượt phát triển khác. |

## 6. Xác nhận trên chuỗi đầy đủ

### 6.1. Bảy nhiệm vụ ICML 2026 là kết quả chính

[Bảng 9 của Lai và cộng sự](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lai26h/lai26h.pdf) báo cáo **AvgAcc / FM** lần lượt là **60,0 / −2,3** cho GRPO, **57,5 / −4,5** cho RIF-RFT và **54,0 / −10,4** cho SFT, đơn vị %. GRPO đã quên ít theo trung bình này. Vì thế cần chứng minh MATC giữ được điểm cũ khi **vẫn học được task mới** và báo nhiệm vụ nào chịu thiệt. Ba cặp số trên chỉ mô tả công bố gốc.

| Thành phần | Giao thức xác nhận |
|---|---|
| Dữ liệu | Giữ đúng bảy task và thứ tự §5.1. Lưu phiên bản, ID train/test, số cụm, nhãn, prompt, độ phân giải và bộ chấm từng task. [Script công bố](https://github.com/zhhvvv/rft_vs_sft/blob/c97d5639a931324e9e4ff8ec1e1c4fb3a46c83d4/EasyR1/examples/2_textvqa.sh) dẫn tới các tệp cục bộ của tác giả. Nếu phải dựng lại split hoặc dùng validation có nhãn làm test, ghi rõ sai khác và chạy lại toàn bộ đối chứng trên cùng split. |
| Mốc gốc ICML | Qwen2.5-VL-7B-Instruct, cập nhật toàn mô hình, EasyR1, rollout batch 512, $G=8$, nhiệt độ 1, learning rate $10^{-6}$, $\beta_{\rm KL}=0{,}01$. Đối chiếu dữ liệu, số epoch từng task, policy tham chiếu và decoding với [mã gốc](https://github.com/zhhvvv/rft_vs_sft/tree/c97d5639a931324e9e4ff8ec1e1c4fb3a46c83d4/EasyR1) trước khi gọi kết quả là tái lập. |
| Bảng so sánh V7 | Cùng 7B, cùng checkpoint ban đầu, cùng task và verifier. Áp dụng MATC từ task đầu, với lịch sử hành vi ban đầu bằng 0 và neo ảnh (11). Dùng GRPO (19), batch 16 prompt mỗi bước như pilot để tách rõ hiệu chuẩn và $H$ bước thử. Đánh giá mỗi prompt bằng một lần sinh, nhiệt độ 0,5, seed ghép cặp. Báo đúng đây là **giao thức kiểm soát của V7**. Chỉ so định lượng các dòng chạy lại trong cùng bảng. |
| Dữ liệu sử dụng | Trên mỗi task, giữ riêng 128 cụm cho mỗi pha hiệu chuẩn và tối đa 512 cụm cổng, bảo toàn tối thiểu 256 cụm học. Không cần thư viện E2 trong lượt chính. Nếu còn dưới 128 cụm cổng, giữ nhánh chỉ Text và ghi rõ lý do. Khi thiếu cả dữ liệu chọn Text, giữ checkpoint và báo thiếu tín hiệu theo Phụ lục D. |
| Lịch | Với $n_t$ prompt học còn lại sau khi dành riêng các cụm trên, chốt $N_t=\max(64,\lceil n_t/16\rceil)$, $T_0=\lceil0{,}15N_t\rceil$, $H=4$. Tính bước theo đường giữ lại. Ghi số lượt lặp nếu task nhỏ. Khởi tạo lại optimizer ở đầu mỗi task và sau $T_0$ cho các nhánh so lịch, giữ policy tham chiếu đầu task. |
| Công bằng | Cùng tập học và lịch cho đối chứng cơ chế. Cho baseline không cần cổng thêm một lượt được dùng cả phần dữ liệu dự trữ, ở cùng tổng ngân sách sinh và học. Báo riêng lượt gốc có lọc mẫu. Ghi số prompt, token sinh, tham số mở thực, chi phí lưu thống kê, bộ nhớ đỉnh và GPU-giờ kể cả nhánh bị loại. |
| Xác nhận | Tối thiểu năm seed ghép cặp sau pilot. Khóa lịch và trọng số chung trước khi xem test. Đánh giá checkpoint gốc và sau mỗi task trên cả bảy bộ test bằng quy trình tách khỏi trainer. Bộ chọn không đọc điểm test. Chạy lại P1 và P2 từ các tiền tố thật trên bản sao dành cho phân tích. |

<a id="baseline"></a>
### 6.2. Chọn baseline theo câu hỏi cần loại trừ

Chỉ tính phương pháp bên ngoài có bằng chứng được nhận tại hội nghị. Hai mức so sánh cần tách riêng là hiệu quả của **toàn hệ thống** và hiệu quả của **quyết định chọn ticket**. Không yêu cầu phương pháp cập nhật toàn mô hình phải có cùng số tham số mở với MATC.

| Vai trò trong bảng | Nguồn đã nhận | Cách chạy và câu hỏi |
|---|---|---|
| Mốc huấn luyện | [SFT và GRPO tuần tự trong ICML 2026](https://proceedings.mlr.press/v306/lai26h.html) | Chạy toàn mô hình như hai mốc. SFT có giám sát đáp án, báo riêng. GRPO là đối chứng RLVR chính cho câu hỏi liệu học on-policy đã đủ giữ kiến thức. |
| Lọc mẫu bằng rollout | [RIF-RFT, ICML 2026](https://proceedings.mlr.press/v306/lai26h.html) | Lọc trước khi học theo Algorithm 1, giữ prompt nếu reward trung bình trên các rollout lớn hơn 0. Ghi tỷ lệ giữ chỉ nhờ định dạng và chạy thêm biến thể lọc bằng $r_{\rm acc}$ để kiểm tra. Báo phí lọc, số bước thật và đối chứng lấy ngẫu nhiên cùng số mẫu. So chọn mẫu với chọn tham số. |
| Chống quên trong RLVR | [RaPO, NeurIPS 2026](https://neurips.cc/virtual/2026/poster/151854) | Chuyển từ học tăng dần theo lớp/miền sang bảy task. Giữ retention reward theo độ trôi so với policy trước và CTAN tích lũy thống kê qua task. Ghi rõ cách xử lý KL theo cấu hình RaPO, tránh phạt lặp. Chấm bằng verifier chung. |
| Bảo vệ tham số | [Model-Dowser, ICML 2026](https://proceedings.mlr.press/v306/hwang26g.html) | Bản chuyển sang GRPO. Đo importance trước khi thích nghi, gộp theo trung bình trong bó MLP, ưu tiên giữ cố định nhóm quan trọng. Ghép $K_V,K_L$ và tầng. Kiểm tra liệu bảo vệ theo importance đã đủ so với kết hợp lợi ích mới và lịch sử ảnh. |
| Chọn nhánh theo nhu cầu ảnh | [VNG-CT, NeurIPS 2026](https://neurips.cc/virtual/2026/poster/149631) | Đối chứng **phỏng theo VNG-CT**. Bản gốc dùng likelihood đáp án đích với ảnh thật/rỗng và có đường hiệu chuẩn riêng. Trong RLVR, đo chênh lệch log-likelihood trung bình mỗi token của cùng rollout trên hai đầu vào, lấy trung bình chênh lệch theo prompt rồi chặn trong $[0,1]$ để nhân vào gradient Vision. Text học mọi mẫu. Bỏ đường phụ, giữ cùng mask nền và ngân sách. Chỉ quy kết cho phép định tuyến này. |

Khi thực hiện RIF-RFT, dùng prompt không chứa đáp án, chỉ đưa nhãn vào verifier. [Script tạo lời giải có gợi ý đáp án trong kho tác giả](https://github.com/zhhvvv/rft_vs_sft/blob/c97d5639a931324e9e4ff8ec1e1c4fb3a46c83d4/rollout_filter.py#L71-L75) có mục đích khác với phép lọc rollout không gợi ý ở đây. Khóa cách diễn giải reward trước khi chạy.

Với ngân sách hạn chế, chạy GRPO, RIF-RFT và RaPO trước trên đủ chuỗi. Ưu tiên Model-Dowser ở E3 và VNG-CT ở E2, sau đó chạy đủ chuỗi cho cả hai bản chuyển. [VPPO, ICLR 2026](https://iclr.cc/virtual/2026/poster/10008609) là phép so phụ ở P1 nếu cần phân biệt đổi tín hiệu cập nhật token với đổi mask. Không gắn kết quả của một bản chuyển cho thuật toán gốc. Không đưa phương pháp chỉ có bản thảo vào bảng.

**Các đối chứng nội bộ bắt buộc** dùng cùng GRPO, thư viện tham số và quy tắc đánh giá. Với so sánh sau Text, giữ đúng $L$ và checkpoint $\theta_*$ trong từng lần rẽ nhánh.

| Đối chứng | Thành phần được cô lập |
|---|---|
| Khóa ViT, học Text với $K$ và với đúng $L$ | Phân bổ cùng tổng ngân sách và giá trị tăng thêm so với không mở ViT. |
| Mask ngẫu nhiên khớp tầng, chi phí và số lượt thử | Giá trị của chọn vùng thay vì chỉ cập nhật thưa. |
| Chấm ở đầu rồi mở trễ, chấm lại sau Text, chấm lại hai lần độc lập | Lịch mở, thay đổi bộ đọc, lợi ích của thêm một lần thử. Cả hai đề cử gốc dùng cùng cổng như MATC. |
| Gain + Cost, hai Gain độc lập + Cost, Gain + Vis không Cost, bỏ riêng $\Omega^Z$ hoặc $\Omega^\pi$ | Giá trị của token nhạy ảnh và thông tin lịch sử ở cùng số cơ hội. Khi đo riêng Cost của Vision thì giữ $L$ cố định. |
| MATC trước cổng và sau cổng | Phân biệt lỗi đề cử, lỗi quyết định mở và lợi ích xuất hiện muộn. Chỉ đường học được giữ mới tính vào bảng chính. |

**Phép so quyết định cho đóng góp của Vis** là MATC với hai đề cử Gain gốc độc lập sau Text, cùng Cost, cùng $H$, cùng cổng và ngân sách tính toán. Chia đều ngân sách hiệu chuẩn giữa các đề cử hoặc báo lượt khớp GPU-giờ. Gộp mask trùng và báo số ứng viên thực. Nếu đối chứng này ngang MATC, chưa thể quy lợi ích cho Vis.

<a id="metrics"></a>
### 6.3. Điểm số và quy tắc kết luận

Gọi $a_{ij}$ là điểm test trên task $j$ sau khi hoàn tất task $i$, $a_{0j}$ là điểm ban đầu, thang $[0,1]$. Báo cả ma trận và bốn số sau, nhân 100 khi trình bày.

$$
\begin{aligned}
\mathrm{AvgAcc}&=\tfrac1T\sum_{j=1}^T a_{Tj},&
\mathrm{FM}&=\tfrac1T\sum_{j=1}^T\left(a_{Tj}-\max_{j\le k\le T}a_{kj}\right),\\
\mathrm{Learn}&=\tfrac1T\sum_{j=1}^T(a_{jj}-a_{j-1,j}),&
\mathrm{Forget}&=\tfrac1{T-1}\sum_{j<T}(a_{jj}-a_{Tj}).
\end{aligned}
\tag{18}
$$

**Bảng chính theo ICML** dùng $T=7$. AvgAcc càng cao càng tốt. FM luôn không dương, gần 0 hơn là tốt hơn, chia cho 7 kể cả task cuối. Forget của V7 tính từ điểm ngay sau khi học, dương khi quên, chia cho 6. Hai đại lượng có thể khác nhau cả về mốc lẫn dấu.

| Dòng cần báo | Điểm cuối từng task | AvgAcc ↑ | FM ↑ | Learn ↑ | Forget ↓ | Lần mở ViT | GPU-giờ |
|---|---|---:|---:|---:|---:|---:|---:|
| Mỗi baseline và đối chứng, một dòng riêng | 7 cột theo §5.1 | — | — | — | — | — | — |
| MATC | 7 cột theo §5.1 | — | — | — | — | — | — |

Áp dụng §5.2 cho Learn và Forget toàn chuỗi. Kiểm tra thêm AvgAcc và FM so với cùng đối chứng, nêu rõ đánh đổi nếu một trong hai giảm quá 0,5 điểm phần trăm. Báo riêng so sánh với GRPO, chỉ Text, hiệu chuẩn lại và RaPO. Kết quả P1 tốt nhưng cả chuỗi không cải thiện chỉ hỗ trợ kết luận theo điều kiện của P1. Nếu cổng luôn đóng, kết quả bảng chính phản ánh nhánh Text. Không quy cho việc chọn được vùng Vision.

<a id="mrcl"></a>
### 6.4. MRCL là kiểm chứng bổ sung

Khởi động lại từ cùng mô hình nền 7B, không mang lịch sử từ chuỗi chính. Dùng [MRCL bản sửa dữ liệu 12/10/2026](https://huggingface.co/datasets/MaolinLuo/MRCL/tree/2ad8a8d75e53193bb4b3ea159344b3d2aadefcf4) như **bộ dữ liệu và giao thức đánh giá**. Giữ thứ tự **MedBookVQA → Navigation → We-Math2.0 → Puzzle → FinMME**. Chuyển nguyên lịch V7, $K$, cách chấm nhóm, Cost và ngưỡng cổng. Không chọn lại theo test MRCL. Chạy ít nhất GRPO, RIF-RFT, RaPO, chỉ Text, hai Gain sau Text và MATC.

- **Ưu tiên We-Math2.0 và FinMME.** Kiểm tra khả năng đọc hình học và chi tiết biểu đồ xen giữa nhiều bước suy luận. Phép thử chuyển miền có giá trị nhất là xem tín hiệu ở Geometry3K có lặp trên We-Math2.0 và mở rộng sang dữ liệu tài chính hay không.
- **Navigation và Puzzle kiểm tra giới hạn.** Navigation có thể cải thiện nhờ học quy luật chuỗi hành động. Báo riêng đường 2–10 và 11–15 bước, cùng chênh lệch ảnh đúng và ảnh tráo. Puzzle đổi từ Jigsaw Assembly sang VisPuzzle nên tách lỗi chuyển phân phối khỏi quên task cũ. Theo dõi MedBookVQA xuyên suốt.
- **Giữ [verifier của MRCL](https://huggingface.co/datasets/MaolinLuo/MRCL/blob/2ad8a8d75e53193bb4b3ea159344b3d2aadefcf4/README.md#evaluation).** MedBookVQA và Puzzle chấm đúng đáp án. Navigation có thể thưởng tiền tố khi học, cổng và test yêu cầu đúng toàn đường. We-Math2.0 chấm từng ô. FinMME dùng dung sai số và nửa điểm cho tập đáp án đúng nhưng thiếu, không có lựa chọn sai. Các quy tắc này chỉ thuộc verifier chung. MATC không cần nhãn vị trí, luật đọc hình hay cách chọn token theo task.

Báo riêng ma trận năm task, $\mathrm{MFT}=\tfrac15\sum_j a_{jj}$, $\mathrm{MFN}=\tfrac15\sum_j a_{5j}$, $\mathrm{MTA}=\tfrac15\sum_{j=1}^5\tfrac1{6-j}\sum_{i=j}^5 a_{ij}$ và Learn–Forget. Không trộn hai benchmark thành một điểm.

**Giới hạn cần giữ khi viết paper.** MATC chỉ xét các nhóm đã định trước. Attention hoặc projector có thể mới là nút thắt. Lịch Text-First có thể chọn nhầm nhóm Text và không bao giờ lộ hướng Vision cần thiết. Làm phẳng ảnh có thể tạo đầu vào bất thường. Lịch sử dạng đường chéo có thể bỏ sót tương tác giữa các nhóm. Giữ nguyên trọng số ngoài mask không bảo đảm giữ nguyên hành vi. Cuối cùng, một phép xác nhận ngắn có thể ưu tiên nhóm học nhanh hơn nhóm tốt về lâu dài.

---

## Phụ lục A. Hàm mất mát và cách tính tín hiệu ảnh

### A.1. Cùng một mục tiêu huấn luyện cho mọi ticket

Với mỗi prompt $x_m=(I_m,Q_m)$, sinh $G$ chuỗi từ policy đầu batch. Đặt $\widehat A_{ms}=(r^{\rm train}_{ms}-\bar r^{\rm train}_m)/(\operatorname{std}_s(r^{\rm train}_{ms})+\epsilon_{\rm adv})$, dùng độ lệch chuẩn mẫu và $\epsilon_{\rm adv}=10^{-6}$. Dừng gradient qua advantage, policy sinh, policy tham chiếu và trọng số ảnh. Trong GRPO của V7, $N_X=\sum_{m,s} T_{ms}$ đếm token trả lời hợp lệ của toàn batch, $b_{msu}=\ell_{msu}(\theta_{\rm ref})-\ell_{msu}(\theta)$, $\kappa_{msu}=\exp(b_{msu})-b_{msu}-1$. Giữ $\theta_{\rm ref}$ ở đầu task cho các nhánh dùng chung GRPO.

$$
\begin{aligned}
p_{msu}&=\min\left\{\tau_{msu}\widehat A_{ms},
\operatorname{clip}(\tau_{msu},1-\epsilon_-,1+\epsilon_+)\widehat A_{ms}\right\},\\
\mathcal L_X^q(\theta)&=\frac{1}{N_X}\sum_{m,s,u} w^q_{msu}
\left[-p_{msu}+\beta_{\rm KL}\kappa_{msu}\right].
\end{aligned}
\tag{19}
$$

Dùng (6), $\epsilon_-=0{,}2$, $\epsilon_+=0{,}3$ và $\beta_{\rm KL}=0{,}01$. Cấu hình kiểm soát không dùng dual clipping. Mỗi bước dùng một batch on-policy mới. Tại $\theta=\theta_{\rm old}$, $\tau=1$, clipping chưa tác động. Cả học thật lẫn xác nhận dùng $q=0$. Vis dùng $q=w$ khi chấm điểm, kể cả ở số hạng KL. Mẫu số vẫn là số token hợp lệ. Kiểm tra phụ khi chỉ tái trọng số phần advantage nếu KL chi phối tại $\theta_*$.

Đối chiếu [nhánh token trong mã MATC](MATC/src/matc_visual.py#L355) với `importance_sampling_level="token"`, `loss_type="bnpo"` và hệ số trên. Trước khi chạy, kiểm tra $w=1$ khôi phục cả loss lẫn gradient so với trainer độc lập khi có padding, EOS, độ dài khác nhau và KL. Gom tổng tử số và mẫu số trên các thiết bị trước khi chuẩn hóa.

### A.2. Trọng số ảnh và trường hợp thiếu tín hiệu

Đặt $a_{msu}=\min(\delta_{msu},\delta_{\max})$, $N_m=\sum_s T_{ms}$, $A_m=\sum_{s,u}a_{msu}$. Chỉ cộng token trả lời hợp lệ. Với $\epsilon_0>0$,

$$
w_{msu}=(1-\varepsilon_w)\frac{N_ma_{msu}}{A_m+\epsilon_0}+\varepsilon_w.
\tag{20}
$$

Đặt trọng số padding bằng 0. Khi $A_m>0$, trung bình trọng số là $(1-\varepsilon_w)A_m/(A_m+\epsilon_0)+\varepsilon_w$, gần 1 nếu $\epsilon_0$ đủ nhỏ. Khi $A_m=0$ và $\varepsilon_w=0$, chỉ tín hiệu Vis của prompt đó mất đi. Không loại prompt khỏi ước lượng Gain. Phải gom đủ các chuỗi của cùng prompt trước khi chuẩn hóa, kể cả khi phân tán qua nhiều thiết bị.

Khi mọi $r^{\rm train}$ của một prompt bằng nhau, advantage bằng 0 nhưng KL vẫn có thể gây cập nhật nếu policy đã rời mốc tham chiếu. Báo riêng tỷ lệ nhóm không có tương phản đáp án, nhóm chỉ khác định dạng và nhóm có $A_m=0$. Nếu cả pha không có tương phản đáp án, để danh sách đề cử của pha đó rỗng và ghi nguyên nhân. Với prompt không ảnh, đặt $\delta=0$, giữ Gain của Text. Không tự thêm ảnh, nhãn thị giác hoặc luật riêng theo task.

## Phụ lục B. Cơ sở của Gain và cổng xác nhận

### B.1. Vì sao dùng hai phần mẫu độc lập?

Xét phiên bản cũ của ước lượng bình phương trung bình. Lấy hai mẫu độc lập có xác suất bằng nhau nhận $+1$ và $-1$. Với phương sai mẫu hiệu chỉnh, $\hat\mu^2-\hat\sigma^2/2$ có các giá trị $(1,-1,-1,1)$ trên bốn kết quả đồng xác suất. Kỳ vọng bằng 0. Sau khi cắt mọi giá trị âm về 0, kỳ vọng bằng $1/2$. Nếu cộng trước khi cắt trên số tọa độ lẻ độc lập, cùng mẫu số dương, xác suất tổng dương vẫn bằng $1/2$. Do đó chỉ chuyển phép cắt ra ngoài tổng chưa đủ để nhận diện nhiễu.

Ở (8), $\bar u_A$ là hàm của các batch gốc trên $A$, còn $\bar g_B^q$ được tính trên $B$ độc lập. Lấy kỳ vọng theo $B$ trước rồi theo $A$ cho (9a). Đổi vai và lấy trung bình bảo toàn kỳ vọng. Nếu $u=-\eta P g^0$ với $P$ cố định, đối xứng xác định dương, ta được $\mathbb E[\mathrm{Gain}_g]=\eta\|\mathbb E g_g^0\|_P^2/c_g$ khi $P$ tách theo nhóm. Với Adam thật chỉ dùng (9a), không suy ra đẳng thức bình phương này. Không dùng hai nửa của cùng một nhóm câu trả lời như hai batch độc lập.

Gọi $f$ là loss surrogate gốc kỳ vọng với policy sinh và phân phối mẫu cố định ở điểm hiệu chuẩn. Nếu gradient $f$ có hằng số Lipschitz $L_f$ dọc bước thử của nhóm $g$ và đổi kỳ vọng với đạo hàm được, thì

$$
\left|\mathbb E[f(\theta)-f(\theta+u_g)]-c_g\mathbb E[\mathrm{Gain}_g]\right|
\le \tfrac12 L_f\,\mathbb E\|u_g\|^2 .
\tag{21}
$$

Đây là phần dư Taylor sau khi lấy kỳ vọng, với $u_g$ được nhúng vào không gian toàn mô hình và chỉ nhóm $g$ dịch chuyển. Nếu bước cắt qua điểm gãy của clipping và điều kiện trơn không còn đúng, không áp dụng (21). Cận này không chuyển sang reward sau nhiều bước hay nhóm đã được chọn cực đại. Đặc biệt, thay Gain bằng Vis sẽ đổi hàm mục tiêu trong cận.

### B.2. Cổng so với chỉ Text bảo đảm điều gì?

Dùng nguyên lý [kiểm định trung bình bị chặn bằng tích các hệ số không âm](https://doi.org/10.1093/jrsssb/qkad009). Điều kiện theo toàn bộ quá trình tạo danh sách và các checkpoint đã học thử. Giả sử các cụm xác nhận được lấy độc lập từ cùng phân phối mới, không ảnh hưởng đến huấn luyện, đề cử, số ứng viên hay siêu tham số. Với một ứng viên có $\mathbb E[d_{bm}]\le\delta_{\rm open}$, $x_{bm}\in[-1,1]$ và $\mathbb E[x_{bm}]\le0$.

Với mọi $\beta$ đã chốt trong (14), từng thừa số không âm. Tính độc lập giữa các cụm cho

$$
\mathbb E\!\left[\prod_{b=1}^n(1+\beta x_{bm})\right]
=\prod_{b=1}^n(1+\beta\mathbb E[x_{bm}])\le1.
\tag{22}
$$

Lấy trung bình trên $\mathcal B$ được $\mathbb E[E_m]\le1$. Bất đẳng thức Markov cho xác suất $E_m\ge M/\alpha$ tối đa $\alpha/M$. Cộng xác suất trên các ứng viên không vượt biên cho kết luận ở §4.5. Có thể dùng cùng nhánh chỉ Text và cùng cụm xác nhận cho tất cả ứng viên. Không cần độc lập giữa các ứng viên.

Tính tích trong miền log để tránh tràn số. Nếu một thừa số bằng 0, tích tương ứng bằng 0. Nếu mẫu không độc lập hoặc đã dùng cổng để chỉnh tiếp đề cử, không viện dẫn bảo đảm này. Muốn kiểm soát qua cả chuỗi thì phân bổ $\alpha_t$ trước với $\sum_t\alpha_t\le\alpha_{\rm chuỗi}$ và dùng dữ liệu xác nhận mới tại mỗi lần quyết định. Ngưỡng cho từng lần riêng không cho bảo đảm đồng thời trên mọi seed và mọi biến thể.

### B.3. Kiểm tra tối thiểu trước khi chạy VLM

| Trường hợp | Kết quả cần thấy |
|---|---|
| Hai gradient dấu ngẫu nhiên độc lập | Điểm có dấu ở (8) có kỳ vọng 0 với bước theo dấu và gradient gốc trung bình 0. Trước đây cắt ở cấp tọa độ tạo trung bình dương. |
| Gain của ba nhóm là $(a,2a,3a)$, chi phí cùng bằng 100 và $\lambda=1$ | (13) cho $(-0{,}5,0,0{,}5)$ với mọi $a>0$. Đổi $a$ không thể thay thế dữ liệu cho (14). |
| Mọi sai khác xác nhận bằng 0, $\delta_{\rm open}\ge0$ | $E_m\le1$, không mở Vision. |
| Một nửa sai khác bằng $+1$, một nửa bằng $-1$, biên 0 | Mỗi tích là $(1-\beta^2)^{n/2}\le1$, không mở Vision. |
| Hai token hợp lệ, $\tau=1$, $\widehat A=1$ cho phép thử đơn vị, $\beta_{\rm KL}=0$ | Gradient của (19) theo hai log-xác suất là $(-1,0)$ với $w=(2,0)$ và $(-1/2,-1/2)$ với $w=(1,1)$. |
| Điểm cuối ba task $(0{,}6,0{,}8,0{,}7)$, điểm đỉnh từ lúc học $(0{,}8,0{,}8,0{,}7)$, đường chéo $(0{,}7,0{,}75,0{,}7)$ | (18) cho AvgAcc 70%, FM $-6{,}67$ điểm phần trăm và Forget $+2{,}5$ điểm phần trăm. |
| Text chỉ học định dạng, $D_i^\top(e_{l_*}-e_{l_0})=0$ từng mẫu | (4a) không cho tín hiệu mới dù điểm Text tăng. |

### B.4. Kiểm tra độ nhạy của cổng bằng dữ liệu tổng hợp

Để minh họa giới hạn cỡ mẫu, cho $d$ lần lượt nhận $+0{,}25$, $-0{,}25$ và 0 với xác suất $0{,}08+2\mu$, $0{,}08-2\mu$ và $0{,}84$, nên $\mathbb E[d]=\mu$. Đặt $M=2$, ngưỡng $M/\alpha=40$ và dùng cấu hình §5.1. Bảng ghi tỷ lệ **một ứng viên cố định** qua cổng trong 50.000 lần mô phỏng mỗi ô. Đây là kiểm tra số học trên phân phối giả định, không phải kết quả VLM hay xác suất sai trên cả chuỗi.

| Số cụm | $\mu=0$ | $\mu=0{,}005$ | $\mu=0{,}01$ | $\mu=0{,}02$ |
|---:|---:|---:|---:|---:|
| 256 | 0,014% | 0,180% | 1,726% | 31,792% |
| 512 | 0,102% | 2,296% | 19,680% | 93,656% |

Với giả định này, ngay cả 512 cụm cũng thường bỏ sót mức tăng một điểm phần trăm. Vì vậy cần báo lợi ích trước cổng, tỷ lệ đóng nhầm và kết quả ở cuối nhiệm vụ. Nếu hiệu ứng nhỏ là trọng tâm, phải tăng số cụm độc lập hoặc ghi nhận rằng pilot chưa đủ sức phân biệt.

~~~python
import numpy as np

for n in (256, 512):
    for mu in (0, 0.005, 0.01, 0.02):
        rng = np.random.default_rng(20261230)
        p = [0.08 + 2*mu, 0.08 - 2*mu, 0.84]
        win, lose, _ = rng.multinomial(n, p, size=50000).T
        b = np.array([0.25, 0.5, 0.75, 1.0])[:, None]
        log_e = win*np.log1p(b/4) + lose*np.log1p(-b/4)
        passed = (np.exp(log_e).mean(axis=0) >= 40) & ((win-lose)/(4*n) > 0.005)
        print(n, mu, round(100 * passed.mean(), 3))
~~~

## Phụ lục C. Độ nhạy, bước dự kiến và chi phí lưu trữ

**Độ nhạy thị giác.** Với mỗi đường ảnh có $M_p$ token $z_r$ và tổng cộng $P$ đường, ghép các vector $\tilde z_r=z_r/(\sqrt{P M_p}\sqrt{\|z_r\|^2+\delta_Z^2})$, $\delta_Z>0$ cố định. Lấy $u$ có các phần tử Rademacher độc lập trên toàn vector đã ghép. Khi $\mathbb E[uu^\top]=\mathrm{Id}$,

$$
\mathbb E_u\|\nabla_{v_i}\langle u,\operatorname{vec}\widetilde Z\rangle\|^2
=\operatorname{tr}(\widetilde D_i^\top\widetilde D_i)
=\|\widetilde D_i\|_F^2 .
\tag{23}
$$

Lấy trung bình **bình phương gradient của từng ảnh, từng phép chiếu** rồi chia $c_i$. Nếu dùng phép chiếu độc lập cho từng ảnh trong một batch và lấy gradient của tổng, các hạng chéo triệt tiêu theo kỳ vọng. Khi đó chia cho số ảnh, không chia cho bình phương số ảnh. Dự kiến 256 ảnh và hai phép chiếu mỗi ảnh, đo độ lặp lại giữa các seed. Chỉ chạy qua ViT và các giao diện cố định cần để dựng $\widetilde Z$.

**Độ nhạy hành vi.** Dùng log xác suất của chuỗi lấy mẫu từ chính policy với quy tắc dừng và nhiệt độ đã định. Tích lũy trung bình bình phương gradient từng chuỗi như (10). Không thay bằng bình phương gradient trung bình của batch. Các tọa độ đang đóng vẫn cần được đo. Cả hai phép tính diễn ra khi còn quyền dùng dữ liệu của nhiệm vụ đó.

**Thang đo và bộ nhớ.** Trong pilot, trước khi cộng lịch sử, chia từng loại thống kê của mỗi nhiệm vụ cho trung bình trên các tọa độ đủ điều kiện cùng nhánh, dùng trung bình có trọng số $c_i$ cho loại theo nhóm. Nếu trung bình bằng 0, giữ cả phần đó bằng 0. (10)–(11) định nghĩa đại lượng thô, (12) dùng bản đã chuẩn hóa trong cấu hình này. Cố định quy tắc qua mọi đối chứng. $\Omega^Z$ tốn một số mỗi nhóm Vision, $\Omega^\pi$ tốn một số mỗi tọa độ được theo dõi. Lưu thêm mặt nạ đã dùng nếu chọn chế độ tách rời. Chi phí bộ nhớ không tăng theo số nhiệm vụ đối với kiến trúc cố định, nhưng Fisher theo tọa độ có thể lớn. Báo số byte thực cho từng loại.

**Một bước và nhiều bước.** Khi dự báo ảnh hưởng ngắn hạn dùng (9). Nếu muốn đối chiếu với mô hình có quán tính, chỉ trong chẩn đoán giữ mẫu số RMS $d$ cố định, reset moment đầu, giả sử các tín hiệu gốc độc lập có cùng $\mu,\sigma^2$. Với learning rate cố định, trọng số bước $h$ trong tổng cập nhật Adam hiệu chỉnh moment bậc nhất là $w_h=\sum_{n=h}^N (1-\beta_1)\beta_1^{n-h}/(1-\beta_1^n)$. Do $\sum_h w_h=N$,

$$
\mathbb E[\Delta^2]=\frac{\eta^2}{d^2}
\left(N^2\mu^2+\sigma^2\sum_{h=1}^N w_h^2\right).
\tag{24}
$$

Không cộng bất định ước lượng $\hat\mu$ như một nguồn dịch chuyển thật của optimizer. Khi moment, learning rate hoặc policy thay đổi, báo sai số so với quỹ đạo đo được. (24) không tham gia cổng.

## Phụ lục D. Thuật toán và ràng buộc triển khai

### D.1. Tập tham số được cập nhật

Một kênh MLP thường gồm hàng của phép chiếu vào, bias tương ứng nếu có và cột của phép chiếu ra. Với MLP có cổng, gom hàng gate, hàng up và cột down. Giữ attention, embedding, chuẩn hóa, projector và merger cố định trong cấu hình chính. Phép thử chỉ giao diện là đối chứng riêng. Nhóm theo chi phí thực tế, khóa quy tắc chia trước khi xem reward.

Trong cấu hình tách rời, loại nhóm từng mở trước đây khỏi tập tự do và chia dung lượng còn lại theo số nhiệm vụ còn lại đã biết. Trong cấu hình tái sử dụng, mọi nhóm đều khả dụng và lịch sử tác động qua Cost. So hai chế độ riêng. Với luồng tách rời, chỉ ghi các nhóm trên đường học giữ lại, gồm Text đã học ở chặng đầu. Không đánh dấu các thử nghiệm bị loại là dung lượng đã dùng.

Trên tọa độ bị khóa, triệt tiêu gradient, không áp dụng weight decay, xóa hoặc cô lập moment cũ và tránh thay đổi trọng số gốc do ép kiểu. Kiểm tra checkpoint trước và sau ở cùng kiểu dữ liệu, kể cả bản trọng số chính khi huấn luyện hỗn hợp chính xác. Tránh suy từ gradient bằng 0 sang đóng băng bitwise nếu chưa kiểm tra optimizer.

### D.2. Thuật toán cho một nhiệm vụ

~~~text
Đầu vào    Checkpoint đầu nhiệm vụ, thống kê lịch sử, tập tự do, dữ liệu mới
           và các ngân sách đã khóa.
1. Trên C_L, tính Gain và Cost cho Text bằng (7)–(12). Chọn L theo (13).
2. Học T_0 bước chỉ trên L bằng loss gốc. Giữ trạng thái trọng số θ_*.
3. Trên C_V, tách A và B. Tính các bước gốc, Gain, Vis và Cost tại θ_*.
4. Lập danh sách theo (13), bỏ mask Vision rỗng và trùng. Khóa ứng viên.
5. Từ θ_* với cùng khởi tạo optimizer, học H bước gốc cho L và từng L ∪ V_m.
6. Nếu có ứng viên, mở D_gate một lần, so từng phương án với L bằng (14).
   Giữ L nếu không có phương án đạt. Nếu có, giải hòa theo §4.5.
7. Học tiếp N_T − T_0 − H bước với checkpoint và optimizer thắng.
8. Cập nhật thống kê trên dữ liệu nhiệm vụ vừa học, giữ mask đã dùng nếu cần.
   Loại các bản sao, dữ liệu và rollout khỏi trạng thái được chuyển sang task sau.
Đầu ra     Một checkpoint, thống kê và thông tin dung lượng còn lại.
~~~

Nếu pha Text không có nhóm khả dụng, bỏ qua $T_0$ và trả số bước đó cho chặng còn lại. Nếu không có ứng viên Vision, bỏ phép so, học tiếp chỉ Text. Nếu cả hai rỗng thì giữ nguyên checkpoint và báo thiếu tín hiệu hoặc hết dung lượng. Khóa $H\le N_T-T_0$ theo lịch thực tế. Khi $L$ rỗng, đối chứng giữ nguyên mô hình trong cửa sổ xác nhận và không phát sinh bước cập nhật.

<a id="implementation"></a>
### D.3. Quan hệ với mã hiện có

[Runner V7](MATC/run.py) dùng [GRPO theo token](MATC/scripts/v7/policy.py), [Gain có dấu và cổng xác nhận](MATC/scripts/v7/tickets.py) và [lịch Text-First](MATC/scripts/v7/train.py). Xem [hướng dẫn chạy](README.md) và [các phép đo chẩn đoán](MATC/README.md#diagnostics). Cần đối chiếu thêm split và verifier trước khi so số với bài gốc.

**Gap 1.** Trên checkpoint đã giữ, đo độ trôi biểu diễn ảnh và thay đổi điểm theo từng task. Khi hiệu chuẩn, ghi riêng chi phí hành vi và biểu diễn, rồi đo mức thay đổi danh sách nếu chỉ dùng từng nguồn. Đây là cách xác định khi nào hai nguồn cung cấp thông tin khác nhau. E1 và E3 vẫn cần so mức quên ở cùng mức học mới.

**Gap 2.** Đo tương phản đáp án và chênh lệch điểm giữa ảnh thật và ảnh tráo trên cùng câu hỏi trước và sau Text-First. Với từng ticket thử, ghi tỷ lệ trọng số Vision thực sự đổi sau khi ép về BF16 và chênh lệch điểm so với chỉ Text tại bước H. Sau khi khóa quyết định, đánh giá thêm trên các cụm ảnh mới riêng để phát hiện ứng viên có mức tăng quan sát dương nhưng trượt cổng. Các phép đo này không tham gia chọn ticket và chưa thay thế thư viện E2–E3 hoặc kiểm tra lợi ích cuối nhiệm vụ.

Các script trong [pipeline cũ](MATC/scripts/MATC/run_matc.sh) và [kiểm tra số học cũ](check_proposal_v7.py) dùng phiên bản khác. Không dùng kết quả của chúng để xác nhận (8), (9) hay (14) ở bản này.

## Phụ lục E. Khi nào cần quay lại thăm dò hai chiều?

Nếu E2 cho thấy ticket Text đã chốt không làm xuất hiện tín hiệu, còn bảng E3 cho thấy cùng nhóm Vision học tốt khi ghép với một nhóm Text khác, kiểm tra [phép thăm dò đối tác của V6](luutru/proposal_v6.md#L264) như đối chứng bổ sung.

Giữ lõi chung, chọn hai bó biên gốc $v_0,l_0$ và các bó ngoài mask $v_i,l_j$ cùng chi phí. Dùng bản sao và tập mới riêng để thử Text trước rồi chấm mọi lựa chọn Vision, sau đó đảo chiều. Với $Q^V_{i\mid j}$ là điểm có dấu của Vision sau khi thử Text $j$, dùng

$$
R^{L\to V}_{ij}=(Q^V_{i\mid j}-Q^V_{0\mid j})-(Q^V_{i\mid0}-Q^V_{0\mid0}).
\tag{25}
$$

Đảo vai cho $R^{V\to L}$. Hiệu kép loại đóng góp cộng riêng trong bảng đo mở trễ. Không đồng nhất nó với lợi ích học chung ngay từ đầu. Đề cử trên dữ liệu thăm dò, khôi phục cùng checkpoint và kiểm tra bốn mask gốc, hai thay thế đơn và thay cả cặp bằng học chung. So với hiệu chuẩn lại và ghép ngẫu nhiên ở cùng GPU-giờ. Nếu đưa thêm ứng viên vào cổng thì khóa tất cả trước khi xem tập xác nhận và đếm đúng $M$. Trường hợp đổi cả ticket Text cần đối chứng chỉ Text tương ứng và phân bổ mức sai số cho toàn bộ các phép so.

Nếu không xuất hiện lợi ích phụ thuộc đúng đối tác và đúng ảnh, giữ phương pháp đơn giản hơn. Nếu cả hai nhánh đều đứng yên, việc thử thêm đối tác chưa chắc tạo ra tín hiệu. Không dùng mô-đun này để khẳng định đã xử lý mọi điểm mù.
