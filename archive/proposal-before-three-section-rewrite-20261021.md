# Proposal: Hình học bảo toàn theo task cho Continual VLM Reasoning

Oct 16, 2026 · @ikn  
Bản định hướng method paper — cập nhật 21/10/2026. Hiện thực hóa ứng viên: neo giao diện theo tín hiệu RL kết hợp bộ nhớ Fisher có tương quan. Chưa có kết quả huấn luyện xác nhận method trong repo.

## Tóm tắt

**Mục tiêu là một method đơn giản, có thể diễn giải và cải thiện retention–plasticity so với CPO trên MRCL.** Phân tích phục vụ thiết kế và kiểm chứng những lựa chọn chính; không xây một benchmark tổng hợp hoặc một chương trình nghiên cứu dài về hai tốc độ quên trước khi triển khai.

Điểm xuất phát là cho phép VLM thích nghi end-to-end: task mới có thể đòi hỏi thay đổi perception, alignment hoặc reasoning, nên không mặc định nơi cần học luôn là cùng một module. Điều này không có nghĩa mọi task đều bắt buộc full fine-tuning. Khi nhiều thành phần cùng được cập nhật, cơ chế học cần phản ánh sự khác nhau về thông tin, tín hiệu giám sát và độ nhạy với thay đổi của chúng.

Trong multimodal reasoning, ảnh chứa nhiều nội dung nhưng câu hỏi và reward chỉ ràng buộc một phần. Phần nội dung từng hữu ích nhưng hiện ít được giám sát có thể chịu drift gián tiếp; đồng thời, một task mới vẫn có thể cần perception mới. Đó là motivation cho một hình học bảo toàn có chọn lọc theo task, thay vì một mức neo giữ đồng đều.

**Ý tưởng method:** dùng tín hiệu RL tại giao diện chung và độ nhạy lịch sử để xây hình học bảo toàn theo task. Metric tại giao diện được kéo về không gian tham số, tạo chi phí khác nhau cho các hướng thay đổi ở ViT, projector và LLM, đồng thời giữ tương tác giữa chúng. Bản đầu hiện thực hóa hình học này bằng gated interface loss và một bộ nhớ score lịch sử nhỏ, tối ưu bằng AdamW.

Hai thành phần của bản ứng viên:

1. **Bộ nhớ độ nhạy lịch sử có tương quan**, giới hạn trong một tập tham số gần các giao diện và phối hợp với thống kê diagonal có sẵn.
2. **Neo giao diện chung với trọng số theo tín hiệu RL**, dùng teacher ở đầu task và chỉ dữ liệu task hiện tại.

Câu chuyện trung tâm là: **cho phép thích nghi toàn VLM → nhu cầu và rủi ro thay đổi không đồng đều theo task → đo tín hiệu tối ưu, độ nhạy và drift chức năng → xây metric theo hướng có coupling → điều khiển thích nghi bằng hình học đó.**

Bản ứng viên hiện thực hóa một phần của flow này: **task → gate tại giao diện → metric xuyên module → regularized optimization**. Nó chưa đo mật độ thông tin riêng từng module, chưa chọn ticket động và chưa có geometric optimizer hoặc Nested Learning riêng. Các phần thiếu không thể được thay bằng cách đổi tên regularizer.

Task-conditioned ticket đã thuộc hướng IAT của tác giả. Muon, Fisher sketch và feature distillation đều có prior; không nhận chúng riêng lẻ là novelty. Điểm cần chứng minh bằng thực nghiệm là quy tắc bảo toàn giao diện theo tín hiệu RL và lợi ích của coupling trong continual VLM reasoning.

## 1. Từ thích nghi toàn mạng đến hình học theo task

### 1.1 Cho phép toàn mạng thích nghi, nhưng không mặc định nhu cầu cập nhật đồng đều

Một task có thể cần model nhìn rõ hơn; task khác có thể dùng những đặc trưng đã có và chủ yếu cần thay đổi cách suy luận hoặc đọc chúng. Vì vậy, cho phép cập nhật ViT, projector và LLM là một thiết lập đủ linh hoạt để nghiên cứu. Không dùng mệnh đề “VLM reasoning luôn cần full fine-tuning” làm tiền đề bắt buộc.

Vấn đề nghiên cứu là tìm tín hiệu giúp quyết định thay đổi nào có ích và thay đổi nào nên bị hạn chế. Việc chọn nơi train theo task đã gần với IAT và các hướng selective adaptation; phần khác biệt cần tìm nằm ở đặc tính đa phương thức dẫn đến metric và quy tắc cập nhật.

### 1.2 Thông tin, giám sát và drift là ba mặt khác nhau

Với một chi tiết như số lượng, vị trí hoặc chữ trong ảnh, cần tách:

- Chi tiết có được biểu diễn không?
- Câu hỏi hiện tại có cần chi tiết đó không?
- Reward và rollout hiện tại có cung cấp tín hiệu để học/giữ nó không?

“Ảnh nhiều thông tin” không có nghĩa “gradient nhận thức mạnh”. Ngược lại, cùng một ảnh có thể chứa nhiều nội dung mà task hiện tại không ràng buộc. Tuy nhiên, **thiếu giám sát là giả thuyết về một cơ chế gây quên, chưa phải nguyên nhân gốc duy nhất đã được chứng minh**.

Trong GRPO/GSPO chuẩn, nếu cả nhóm rollout cùng reward thì advantage có thể bằng 0. Khi đó thành phần policy-gradient dựa trên advantage không cấp tín hiệu; KL/regularizer/weight decay vẫn có thể tác động. Đây không phải hiện tượng riêng của vision, và reward variance khác 0 cũng chưa chứng minh tín hiệu đến từ chi tiết thị giác đúng.

Điểm đa phương thức cần khai thác là **độ lệch giữa nội dung thị giác sẵn có và phần nội dung được đường ảnh–câu hỏi–đáp án sử dụng, giám sát**. Khi các thành phần cùng cập nhật, drift lớn ở ViT có thể được LLM bù lại; drift nhỏ ở từng module cũng chưa chắc giữ đúng quan hệ đọc thông tin giữa chúng. Vì vậy, đối tượng cần neo là chức năng tại giao diện chung, còn tín hiệu RL quyết định mức nới. Không gán trước quy tắc “vision luôn quên nhanh hơn text” hoặc một tốc độ cập nhật cố định cho mỗi modality.

### 1.3 Vùng động theo task: hướng thích nghi trước, lựa chọn module sau

“Vùng động” nên được hiểu là những hướng thay đổi có thể giúp task mới với chi phí bảo toàn chấp nhận được. Nó có thể đi qua nhiều module cùng lúc; không nhất thiết là một mask ViT hoặc LLM. Gradient mạnh không tự chứng minh cần thay đổi, và drift lớn không tự chứng minh đang hỏng.

Bản hiện tại điều chỉnh vùng này gián tiếp bằng lực neo theo hướng. Nó chưa có rule phân bổ learning rate/rank/budget riêng cho ViT, projector và LLM. Nếu paper muốn claim rõ “task này học ở ViT, task kia học ở LLM”, phải bổ sung cả thống kê theo module lẫn một quyết định cập nhật có thể kiểm tra; không suy ra claim ấy chỉ từ gate tại một giao diện.

Ticket là một cách có thể dùng metric để chọn support tham số về sau. Sự tồn tại của lottery tickets không tự chứng minh gradient hiện tại xác định được đúng support cho continual VLM reasoning; IAT đã là prior của tác giả cho hướng này.

### 1.4 Đặc tính theo task phải dẫn đến metric trước khi chọn cách tối ưu

Trong bản ứng viên, ba đại lượng có vai trò riêng: second moment của gradient RL biểu thị tín hiệu tối ưu hiện tại; score Fisher biểu thị độ nhạy lịch sử; độ lệch giao diện đo thay đổi chức năng trên những đầu vào đã chọn. Chúng là các proxy khác nhau, không phải ba tên gọi của “mật độ thông tin”. Chưa có estimator mật độ ngữ nghĩa hoặc tốc độ quên riêng từng module.

Kết hợp các đại lượng này tạo một hình học bảo toàn theo task. Mục 3.6 trình bày cầu nối từ metric ở giao diện tới metric trên tham số và các khối tương tác giữa module. AdamW trên objective có metric là hiện thực hóa đầu tiên; dùng metric làm preconditioner, trust region, ticket selector hoặc lịch cập nhật là những cơ chế khác cần thiết kế riêng.

Không dùng nhận định “Muon chỉ có thực nghiệm, thiếu motivation” làm khoảng trống nghiên cứu. Muon đã có diễn giải hình học qua spectral norm và phân tích trust-region. Khoảng trống đề xuất hẹp hơn: quy tắc hình học nền đó chưa tự mã hóa những hành vi cũ và những hướng thích nghi đặc thù của task đa phương thức hiện tại. [Muon gốc](https://kellerjordan.github.io/posts/muon/), [phân tích trust-region](https://arxiv.org/abs/2503.12645).

### 1.5 Căn cứ từ prior, không kéo dài thành một claim nhân quả mới

| Nguồn | Điều có thể kế thừa |
| --- | --- |
| [Two Effects, One Trigger](https://arxiv.org/abs/2404.07983) | Bất cân bằng giữa các yếu tố có trong ảnh và được caption đề cập là một vấn đề có bằng chứng trong contrastive VLM |
| [QDC](https://arxiv.org/abs/2506.00037) | Có unequal embedding drift và tương quan với độ dài trong text retrieval; không phải bằng chứng trực tiếp về vision–text forgetting |
| [MDGD](https://aclanthology.org/2025.findings-emnlp.123/) | Visual feature preservation và modality-gradient treatment đã có; effective rank tại image-token hidden states không tự định vị hỏng ở ViT |
| [Asymmetric Optimization](https://arxiv.org/abs/2605.29496) | Tín hiệu perception và reasoning có thể mất cân bằng trong post-training, gồm vấn đề reward coupling |
| [Hidden Forgetting](https://arxiv.org/abs/2607.02020) | Accuracy giữ chưa bảo đảm model giữ cách sử dụng bằng chứng |
| [CPO](https://arxiv.org/abs/2607.04364v3) | Benchmark và baseline chính cho continual RL; quan hệ behavioral KL–forgetting là nền đã có |

Không cần chứng minh một định luật “density → drift → forgetting” để dùng motivation này. Nhưng cũng không gọi hypothesis thành fact chỉ vì method có kết quả tốt. Phần thực nghiệm cần chứng minh những lựa chọn của method có ích và loại các giải thích đơn giản nhất.

## 2. Vì sao cần sửa cả metric lịch sử lẫn cách neo giao diện?

### 2.1 Fisher giữ độ nhạy, còn K-FAC dùng một xấp xỉ về tương quan

Với một lần dùng weight \(W\), score gradient có dạng \(ba^\top\). Fisher block tương ứng chứa

$$
F_W
=
\mathbb E[(aa^\top)\otimes(bb^\top)],
\qquad
F_W^{KFAC}
\approx
\mathbb E[aa^\top]\otimes\mathbb E[bb^\top].
$$

Phép tách moment có thể bỏ qua sự đồng xuất hiện giữa activation và output sensitivity. Độc lập là một điều kiện đủ cho phép tách, không phải mô tả đầy đủ mọi biến thể K-FAC. Với weight dùng qua nhiều token còn có các tích chéo theo token.

Vì vậy, một hướng activation có variance nhỏ nhưng rất nhạy trong một số trường hợp có thể bị metric xấp xỉ đánh giá sai. Sai số có thể theo cả hai chiều; không khẳng định mọi hướng variance nhỏ đều bị K-FAC bảo vệ thiếu.

**Fisher đầy đủ cũng không biết mọi thông tin ngữ nghĩa.** Nó chỉ phản ánh hành vi và phân phối calibration đã được quan sát. Low-rank truncation tiếp tục có thể bỏ mất hướng hiếm. Thiết kế dưới đây giảm một loại xấp xỉ, không xóa mọi sai số.

Phân biệt thuật ngữ:

- Gradient \(\nabla\log\pi_\theta(y|x)\), với \(y\) lấy mẫu từ đúng policy đó, cho Monte Carlo estimator của policy Fisher.
- Gradient loss GSPO đã có advantage/clipping cho một gradient second moment khác. Đại lượng này được dùng để điều khiển gate, không gọi là old-policy Fisher.

### 2.2 Giữ một đầu ra chung cho phép phối hợp giữa module

Nếu \(z\) là một biểu diễn sau khi ảnh và câu hỏi đã được kết hợp,

$$
\delta z
\approx J_Vu_V+J_Pu_P+J_Lu_L.
$$

Ràng buộc \(\|\delta z\|^2\) chứa các số hạng chéo: thay đổi của các module có thể bù nhau hoặc khuếch đại nhau. Ràng buộc riêng \(\|J_Vu_V\|^2+\|J_Pu_P\|^2+\|J_Lu_L\|^2\) mất phần này.

Do đó, chọn **một giao diện chung** để neo giữ có ý nghĩa hơn việc mặc định mọi module phải ít thay đổi độc lập. Đây là động cơ thiết kế, không phải định lý rằng block-diagonal luôn kém. Một ablation trực tiếp sẽ kiểm tra giá trị của coupling.

## 3. Method ứng viên

### 3.1 Thiết lập

Dùng GSPO/Qwen3-VL theo MRCL, một model cố định ở inference, không replay dữ liệu task cũ và không dùng task-id lúc suy luận. Cho phép cập nhật ViT, projector/mergers và LLM theo cùng eligibility với baseline đang so sánh.

Ở task \(i\), objective là

$$
\boxed{
\mathcal L_i(\theta)
=
\mathcal L_{\mathrm{GSPO}}(\theta)
+
\lambda_h\,\mathcal Q_{\mathrm{hist}}(\theta)
+
\lambda_z\,\mathcal R_{\mathrm{interface}}(\theta).
}
$$

Dùng AdamW cho bản đầu để cô lập method; Muon là đối chứng/biến thể về sau. Chưa thêm ticket mới, fast weights hoặc lịch Nested Learning. Hai hệ số \(\lambda_h,\lambda_z\) là trade-off thực, được tuning với ngân sách công bằng.

### 3.2 Thành phần lịch sử: sketch chung trên một tập tham số có ngân sách

Không lưu full low-rank Fisher cho toàn bộ model. Chọn trước tập \(\mathcal I\) gồm một số ma trận quanh ranh giới vision–merger–LLM, dựa trên kiến trúc và giới hạn byte; ghi rõ tên/shape trong manifest. Tập này **chỉ giới hạn metric có tương quan**, không giới hạn toàn bộ tham số được train.

Khi task \(k\) còn sẵn, lấy \(n\) rollout cuối task và score gradient

$$
s_a
=
\nabla_{\theta_{\mathcal I}}
\log\pi_{\theta_k}(y_a|x_a),
\qquad
\widehat F_{k,\mathcal I}
=
\frac1n\sum_{a=1}^n s_as_a^\top.
$$

Tính gradient cả chuỗi với cùng temperature/EOS policy dùng lấy mẫu. Nén bằng sketch tuyến tính

$$
B_k
=
\frac1{\sqrt n}\sum_{a=1}^n r_a s_a^\top,
\quad
r_a\in\mathbb R^{r_k},
\quad
\mathbb E[r_a]=0,\quad
\mathbb E[r_ar_a^\top]=I_{r_k}/r_k,
$$

với \(r_a\) độc lập giữa các sample. **Dùng cùng \(r_a\) cho mọi module trong một sample.** Khi chưa có các bước nén khác, \(\mathbb E_R[B_k^\top B_k]=\widehat F_{k,\mathcal I}\). Một sketch cụ thể vẫn có sai số; đây không phải bảo đảm giữ mọi hướng hiếm.

Đặt \(c_k=B_k\theta_{k,\mathcal I}\). Bộ nhớ lịch sử có thể dùng

$$
\mathcal Q_{\mathrm{hist}}(\theta)
=
\frac{\gamma}{2}\sum_{k<i} w_k
\left\|B_k\theta_{\mathcal I}-c_k\right\|_2^2
+
\frac12\sum_j
\rho_j\Omega_j(\theta_j-\bar\theta_j)^2,
\quad
\rho_j=
\begin{cases}
1-\gamma,&j\in\mathcal I,\\
1,&j\notin\mathcal I.
\end{cases}
$$

- Phần sketch giữ anchor riêng bằng \(c_k\), không cần giữ mọi checkpoint cũ.
- \(\Omega_j\) là diagonal score second moment tích lũy. Giữ diagonal cả trong \(\mathcal I\) để không bỏ toàn bộ phần ngoài span của sketch.
- Dùng một tỷ lệ shrinkage cố định, chẳng hạn \(\gamma=1/2\) cho v0; đây là tổ hợp PSD, không phải khôi phục Fisher chính xác hay phép trừ diagonal có thể làm metric bất định.
- Khóa cùng mixture cho v0: với \(m=i-1>0\), đặt \(w_k=1/m\) và \(\Omega_j=m^{-1}\sum_{k<i}\widehat F_{k,jj}\). Diagonal lấy từ cùng score samples với sketch, mở rộng gradient ra toàn bộ tập tham số được regularize; không normalize từng task riêng ở một nhánh. Có thể cập nhật \(\Omega\) bằng running average, không cần lưu mọi diagonal cũ. Task đầu đặt \(\mathcal Q_{\mathrm{hist}}=0\).
- Phần diagonal kế thừa anchor online \(\bar\theta\) của baseline; việc chuyển anchor vẫn là approximation. Dùng cùng mixture không biến nó thành exact multi-anchor Fisher. Baseline CPO giữ quy tắc gốc và được tuning riêng công bằng.
- Chia tổng ngân sách hàng \(R=\sum r_k\) giữa các task. Với MRCL hữu hạn năm task có thể chốt trước; nếu nén thêm thì phải báo sai số và chi phí. Không cộng riêng factor activation/gradient.
- Tính residual bằng FP32 hoặc cao hơn phù hợp; tránh trừ hai tích lớn ở BF16. Không chuẩn hóa riêng từng module vì sẽ đổi coupling.

Một hàng sketch có contribution \(b_V^\top d_V+b_P^\top d_P+b_L^\top d_L\); **cộng rồi mới bình phương** giữ tương tác. Đối chứng blockwise dùng cùng sketch nhưng bình phương từng contribution trước rồi cộng.

Bộ nhớ có chi phí \(O(R|\mathcal I|)\), không mặc nhiên rẻ. Ví dụ \(R=8,|\mathcal I|=10^7\), BF16 cần khoảng 160 MB cho \(B\), chưa gồm diagonal, buffers và teacher. Cùng rank trên 2B tham số cần 32 GB. Đây là ví dụ ngân sách, không phải số tham số merger đã đo của Qwen3-VL. Chọn \(\mathcal I\) theo tên/shape thực thay vì hứa full Fisher “gọn”.

### 3.3 Chọn giao diện và tạo teacher cache

Đầu task, dùng checkpoint \(\bar\theta=\theta_{i-1}\) chạy prompt-only trên một tập con được chốt trước của **current-task train inputs**, cache feature \(z_{\bar\theta}(x,q)\), rồi giải phóng teacher. Không cần giữ thêm teacher trong mọi bước RL.

Điểm đo đầu tiên:

> Hidden state ở token cuối prompt sau toàn bộ ảnh và câu hỏi, tại một decoder layer trung gian đã nhận các đường visual injection cần xét.

Với Qwen3-VL cần kiểm tra DeepStack/merger paths để chọn đúng vị trí. Visual-token states nằm trước câu hỏi trong causal decoder có thể không nhìn thấy câu hỏi; không gọi chúng là query-conditioned.

Cache theo cặp ảnh–câu hỏi, không chỉ theo ảnh. Hook gradient vào hidden-state tensor thực sự đi vào layer tiếp theo sau visual addition, rồi lấy vị trí cuối prompt; hook lên một slice chỉ tạo để logging có thể không nhận gradient RL. Teacher prompt-only và student phải khớp cả attention mask, position IDs và cấu hình dropout.

\(z\) là **giao diện đa phương thức chung**, chứa cả ảnh và text, không phải phép đo riêng lượng thông tin thị giác. Gradient của loss tại \(z\) truyền qua các module phía trước nó, cho phép chúng bù nhau. Nó không bảo vệ mọi thay đổi ở các layer sau điểm đo.

Dùng scale cố định từ teacher để chuẩn hóa feature; không để student tự thay scale nhằm giảm penalty. Giữ preprocessing, resize, prompt và vị trí token nhất quán với cache. Nếu augmentation thay đầu vào, cache phải khớp augmentation hoặc bỏ các sample đó khỏi regularizer.

Cache một token/layer có kích thước \(O(Nd)\). Với \(N=30{,}000,d=2048\), BF16 khoảng 123 MB. Chi phí forward teacher vẫn phải tính; có thể chỉ cache một subset nhỏ rồi tăng nếu cần.

### 3.4 Neo giữ có chọn lọc theo tín hiệu RL

Với interface gradient của **loss RL riêng**, đặt \(g=\partial\mathcal L_{\mathrm{GSPO}}/\partial z\). Thu thống kê theo prompt/group và cập nhật chậm một second-moment sketch

$$
C_t\approx\operatorname{EMA}\big[\mathbb E(gg^\top)\big]
\approx U_t\operatorname{diag}(\lambda_j)U_t^\top.
$$

Không lấy gradient đã cộng loss distillation để điều khiển chính gate đó. Đây là proxy về **mức hỗ trợ của tối ưu hiện tại**, không phải semantic coverage chính xác hay Fisher lịch sử.

Gate đo một đường đọc cục bộ: response còn có thể truy cập image tokens qua những đường khác. Gradient nhỏ tại anchor không chứng minh toàn bộ thông tin thị giác không được task sử dụng. Đây là lý do cần đối chứng uniform và một image-dependence diagnostic nhỏ, thay vì gọi anchor là phép đo đủ về mật độ thông tin.

Đặt

$$
c_j=\frac{\lambda_j}{\lambda_j+\tau},
\qquad
Q_t=I-\beta U_t\operatorname{diag}(c_j)U_t^\top,
\quad 0\le\beta<1,\quad \tau>0.
$$

Với \(U_t\) trực chuẩn, \(Q_t\succeq(1-\beta)I\). Loss là

$$
\mathcal R_{\mathrm{interface}}
=
\mathbb E_{(x,q)\sim D_i^{cache}}
\left[
\frac{1}{2d}
\Delta z^\top\operatorname{sg}(Q_t)\Delta z
\right],
\qquad
\Delta z=z_\theta(x,q)-z_{\bar\theta}(x,q).
$$

Diễn giải:

- Hướng có tín hiệu RL mạnh được giảm lực neo để model thích nghi.
- Hướng yếu/ngoài subspace được teacher neo mạnh hơn.
- Mức sàn \(1-\beta\) tránh giải phóng hoàn toàn các hướng lớn nhưng nhiễu.
- Khi tín hiệu bằng 0, \(Q_t=I\), trở về uniform interface distillation.

\(\tau\) dùng scale được hiệu chỉnh từ current-train calibration với floor cố định; không chuẩn hóa mọi \(C_t\) về cùng trace rồi vô tình biến tín hiệu rất yếu thành tín hiệu mạnh. Giữ gate cố định giữa các lần cập nhật, stop-gradient qua eigenspace; dùng rank nhỏ, EMA và gradient clipping cùng protocol.

Khi thu \(g\), loại hệ số AMP/loss scaling và cố định cách chuẩn hóa theo batch/group để gate không đổi chỉ vì cách chia microbatch. Đo chi phí lấy pure RL gradients theo chu kỳ trước khi quyết định interval; không mặc định việc hook gradient là miễn phí.

Cách triển khai v0: ở bước cập nhật gate, lấy VJP riêng của \(\mathcal L_{\mathrm{GSPO}}\) tới hidden-state tensor tại điểm đo, giữ graph cho backward tổng loss sau đó. Không cần đạo hàm bậc hai. Ở các bước còn lại dùng gate đã lưu. Hook từ backward tổng loss không tự là pure RL gradient; nếu lấy trực tiếp sẽ để distillation điều khiển chính gate của nó. Tính cả chi phí VJP định kỳ vào overhead.

Đây là lựa chọn thiết kế phải kiểm chứng: gradient lớn có thể là noise hoặc shortcut ngôn ngữ. Không tuyên bố gate đã nhận diện đúng mọi yếu tố “được giám sát”. So với uniform, random và reversed gate sẽ xác định quy tắc này có giá trị hay không.

Cũng không suy ra non-interference từ trực giao trong feature space: khi chuyển về parameter space còn có \(JJ^\top\). Không cần định lý như vậy để triển khai objective.


### 3.5 Tại sao đây vẫn là một method thống nhất?

Hai thành phần xử lý hai giới hạn của cùng vấn đề:

- Bộ nhớ lịch sử biết một phần độ nhạy của **hành vi cũ**, nhưng hữu hạn về mẫu, rank và thời điểm đo.
- Giao diện trên dữ liệu hiện tại cho một ràng buộc **chức năng đa phương thức đang hoạt động**, nhưng không bao phủ mọi task cũ.
- Gate tránh buộc toàn bộ giao diện phải đứng yên khi task mới cần thay đổi.

Không khẳng định hai thành phần bù kín mọi thiếu sót của nhau. Nếu bản kết hợp không tốt hơn từng phần dưới cùng chi phí, không giữ cả hai chỉ để làm method có vẻ đầy đủ.

Một sketch \(B^\top B\) chung không có cấu trúc Kronecker; không thể dùng nguyên công thức Fisher–polar dạng đóng rồi tuyên bố đó là update chính xác của objective này. Bản đầu tối ưu loss bằng optimizer chuẩn. Nếu muốn một trust-region solver riêng, đó là bước sau và phải kiểm tra **update thực tế**, không chỉ gradient trước Adam.

### 3.6 Cầu nối cốt lõi: từ tín hiệu theo task đến hình học xuyên module

Giữ gate cố định, xét quanh teacher anchor với \(u=\theta-\bar\theta\), \(J_z=[J_V\;J_P\;J_L]\). Tuyến tính hóa giao diện cho

$$
\mathcal R_{\mathrm{interface}}(\bar\theta+u)
\approx \frac12u^\top M_{\mathrm{if},t}u,
\qquad
M_{\mathrm{if},t}
=\frac1d\mathbb E_{D_i^{cache}}[J_z^\top Q_tJ_z].
$$

Đây là metric được kéo từ không gian giao diện về không gian tham số. Nó phụ thuộc task qua dữ liệu ảnh–câu hỏi và thống kê gradient tạo \(Q_t\); phụ thuộc module và hướng tham số qua Jacobian. Khối giữa hai module là

$$
[M_{\mathrm{if},t}]_{\ell r}
=\frac1d\mathbb E[J_\ell^\top Q_tJ_r].
$$

Khối chéo giữ việc hai module cùng thay đổi có thể bù hoặc khuếch đại drift. Đây là lý do dùng giao diện chung trong một method muốn điều khiển thích nghi trên toàn VLM. Trong triển khai không cần dựng hoặc lưu Jacobian/metric dày; gradient của interface loss thực hiện tác động tương ứng bằng autodiff.

Gọi \(H_{\mathrm{hist}}=\nabla^2\mathcal Q_{\mathrm{hist}}\) là curvature PSD của penalty lịch sử. Phần bậc hai trong surrogate bảo toàn có metric

$$
M_t=\lambda_h H_{\mathrm{hist}}+\lambda_z M_{\mathrm{if},t}.
$$

Hướng có chi phí theo \(M_t\) thấp có thể thuận lợi cho thích nghi nếu cũng giúp giảm loss task mới. Đây là điều khiển liên tục theo hướng, chưa phải một thuật toán tìm ticket. History có nhiều anchor nên còn lực tuyến tính khi khai triển; riêng \(M_t\) không mô tả toàn bộ objective. Ngoài lân cận anchor, dùng diễn giải local/Gauss–Newton, không gọi đây là Hessian chính xác của loss RL.

**Tạo hình học cho penalty không đồng nghĩa dùng nghịch đảo metric để định nghĩa bước cập nhật.** AdamW hiện tại chưa trở thành geometric optimizer mới. Đưa \(M_t\) vào preconditioner/trust region là một hướng hiện thực hóa khác, không phải công thức đã được proposal triển khai.

### 3.7 Bản hiện tại đi đến đâu trong flow ban đầu?

| Mắt xích | Trạng thái của bản ứng viên |
| --- | --- |
| Thích nghi trên toàn VLM | Cho phép theo eligibility đã chốt; chưa khẳng định luôn cần cập nhật mọi tham số |
| Khác biệt thông tin/drift theo module | Là motivation; hiện đo gradient tại một giao diện, độ lệch giao diện và score sensitivity, chưa đo density/rate riêng từng module |
| Vùng động theo task | Điều chỉnh gián tiếp bằng lực neo theo hướng; chưa phân bổ module/budget hay chọn hard ticket |
| Metric phụ thuộc task và tương tác module | Có trong local pullback metric và history sketch |
| Geometric optimizer dựa trên metric | Chưa; dùng AdamW trên objective regularized |
| Nested Learning | Chưa có mức tối ưu hoặc lịch cập nhật nhiều timescale |

Flow rộng của tác giả có thể dẫn tới nhiều cách hiện thực hóa: metric dùng cho optimizer; chi phí cập nhật dùng cho ticket; sự ổn định theo thời gian dùng cho cơ chế nhiều mức. Chúng là các nhánh sau cùng một phân tích, không phải ba contribution bắt buộc phải ghép vào bản đầu. [Nested Learning](https://arxiv.org/abs/2512.24695) đặt vấn đề nhiều mức tối ưu và context flow; riêng việc đặt learning rate khác nhau cho ViT/LLM chưa đủ để nhận đã áp dụng đầy đủ framework đó.

## 4. Phạm vi novelty cần bảo vệ

| Thành phần | Đã có / prior gần | Claim hợp lý của proposal |
| --- | --- | --- |
| Bảo vệ theo độ nhạy lịch sử | EWC, [NCL](https://arxiv.org/abs/2106.08085) | Building block, không nhận mới |
| Low-rank/sketched Fisher | [Sketched Structural Regularization](https://arxiv.org/abs/2104.08604) | Xấp xỉ thực dụng tại giao diện; phải kiểm tra giá trị coupling |
| Feature distillation theo modality | [MAFED](https://aclanthology.org/2024.alvr-1.6/), MDGD | Uniform/modality-weighted distillation là đối chứng bắt buộc |
| Tách task subspace/complement | [TASSO](https://arxiv.org/html/2608.21487v1) | Chỉ “giữ phần ngoài task” chưa mới; candidate dùng support từ tín hiệu RL tại giao diện chung |
| Bảo toàn modality contribution/interaction | [CMCDR](https://arxiv.org/abs/2607.27260v2) | Không nhận phát hiện đầu tiên về contribution drift hoặc interactions |
| Fisher kết hợp polar/Muon | [FISMO](https://arxiv.org/abs/2601.21750) | Không đề xuất lại công thức optimizer đã biết |
| Ticket theo task | IAT của tác giả | Nền có thể tái dùng, không phải lõi novelty lần này |

**Điểm phân biệt mục tiêu:** một quy tắc neo giao diện dựa trên **tín hiệu RL thực nhận**, kết hợp bảo toàn có tương quan để các module vẫn có thể cùng thích nghi. Không cần xây nhánh theo task, thêm reward nhận thức hoặc tạo dữ liệu phản thực trong training.

Đây là candidate có cơ sở, **chưa đủ để khẳng định novelty chỉ từ phép ghép hai loss**. Cần cho thấy gate tốt hơn uniform/random gate và phần coupling có ích ở cùng budget. Nếu chỉ hơn baseline khi thêm teacher/compute mà không hơn các đối chứng tương ứng, chưa có đóng góp đủ rõ.

Không nhận SOTA trước khi chạy đúng protocol và rà soát các đối thủ trực tiếp. CPO là mục tiêu thực nghiệm chính hiện tại; “vượt CPO” không tự động đồng nghĩa vượt mọi method đã công bố.

## 5. Thực nghiệm tối thiểu nhưng đủ thuyết phục

### 5.1 Pilot: một transition MRCL, một seed

Dùng checkpoint sau task đầu và một task tiếp theo theo protocol phát triển đã chốt. Không chọn transition sau khi thấy method thắng. Chạy lịch ngắn, cùng dữ liệu/rollout và eligibility:

1. CPO.
2. GSPO + bộ nhớ lịch sử.
3. GSPO + interface loss.
4. Bản kết hợp.

Mục tiêu: phát hiện lỗi triển khai, đo overhead và xem có tín hiệu cải thiện retention ở mức học task mới tương đương không. Không dùng một seed pilot làm bằng chứng paper.

Một đồ thị nhỏ từ checkpoint của các run này là đủ cho motivation: current-task reward, old-task accuracy, interface drift và tỷ lệ group reward phẳng. Nếu có phép image-shuffle/blank-image evaluation đáng tin, thêm trên một subset để kiểm tra method có giữ việc dùng ảnh hay chỉ giữ feature text. Ghi rõ đây là diagnostic, không tạo benchmark mới.

### 5.2 Kết quả chính: MRCL đầy đủ

Ưu tiên Qwen3-VL-2B, toàn bộ chuỗi năm task. Baseline chính gồm sequential GSPO, CPO và bản proposed. Thêm Muon hoặc IAT mở rộng eligibility nếu đó là đối chứng mạnh, nhưng không chạy mọi tổ hợp trên mọi model size.

- Chạy nhiều seed cho method và đối thủ mạnh nhất; mục tiêu ba seed.
- Báo cáo MFN/MFT/FGET theo phiên bản benchmark đã chốt, ma trận accuracy task-by-checkpoint và OOD retention.
- Giữ cùng reward, generation length, số rollout, image resolution, batch/steps và ngân sách tuning.
- Báo cáo GPU-hours, peak GPU/CPU memory, teacher-cache time, Fisher calibration và throughput.
- Nếu có điều kiện, xác nhận trên thêm một scale hoặc thứ tự task. Không bắt buộc vừa 2B/4B/8B, vừa CRG để có bản đầu.

Đánh giá trade-off retention–plasticity; giảm quên bằng cách gần như ngừng học task mới không phải thành công. Số từ paper chỉ là reference, không thay baseline chạy cùng protocol.

### 5.3 Ba ablation quyết định

| Câu hỏi | So sánh trực tiếp | Chi phí kiểm soát |
| --- | --- | --- |
| Gate RL có thật sự hữu ích? | Gate đề xuất vs \(Q=I\); thêm random hoặc reversed gate ở pilot | Cùng teacher cache, rank và mức penalty trung bình |
| Có cần coupling? | Cùng sketch: bình phương tổng contribution vs tổng bình phương theo module | Cùng samples, memory và calibration |
| Hai thành phần có bổ sung nhau? | Full vs bỏ history vs bỏ interface | Báo overhead của từng nhánh |

Gate làm giảm tổng lực regularization, nên đối chứng uniform phải có weight được tuning/match phù hợp; không chỉ dùng cùng \(\lambda_z\) rồi quy mọi cải thiện cho chọn đúng hướng. Reversed/random gate giữ spectrum tương đương giúp tách tác dụng định hướng khỏi việc đơn giản giảm lực neo.

Nếu interface tap là quyết định quan trọng, thêm một ablation vị trí: post-merger vs điểm sau fusion trong LLM. Không suy ra mọi chênh lệch là do coupling vì hai vị trí còn khác nội dung và cost.

### 5.4 Những gì không nằm trên đường bắt buộc

- Không dựng scene generator, cặp ảnh/text tương đương hay benchmark counterfactual mới.
- Không bắt buộc chứng minh “hai tốc độ quên” hoặc causal law về information density.
- Không chạy fresh/fixed probes trên mọi layer/task.
- Không phát triển fast weights, Nested Learning, ticket mới và optimizer mới cùng lúc.
- Không cần một chuỗi định lý về KL toàn cục từ metric xấp xỉ.

Probe hoặc readout rescue chỉ làm nếu checkpoint và nhãn đã sẵn, có thể hoàn thành rẻ và giúp giải thích một kết quả cụ thể. Nếu phải tạo annotation hoặc nhiều lượt fit chỉ để có thêm hình, bỏ khỏi scope bản đầu.

## 6. Triển khai trên repo

### 6.1 Tận dụng những gì có sẵn

| File | Thay đổi dự kiến |
| --- | --- |
| [train_grpo.py](CPO/src/train/train_grpo.py) | Giữ GSPO và eligibility benchmark; thêm cấu hình interface/history |
| [compute_fisher.py](CPO/src/compute_fisher.py) | Tái dùng loop score-gradient; thêm streaming joint sketch trên \(\mathcal I\) |
| [iat_utils.py](CPO/src/iat_utils.py) | Tách registry Fisher/interface khỏi ticket LLM-only; kiểm tra names/shapes |
| [calib_grpo_trainer.py](CPO/src/trainer/calib_grpo_trainer.py) | Tham khảo cách thu thống kê, nhưng gate cần gradient tại interface và chỉ từ RL loss |
| [grpo_trainer_cl.py](CPO/src/trainer/grpo_trainer_cl.py) | Mẫu tích hợp regularization; không trộn mask CPO vào proposed ngoài đối chứng đã khai báo |
| [format_diagnostics.py](CPO/src/format_diagnostics.py) | Tận dụng kiểm tra format, kết hợp accuracy và image-dependence diagnostic |

Không cần sửa selector IAT trong MVP. Nếu dùng ticket để giảm chi phí, áp cùng selector/budget cho các ablation nhằm tránh nhận nhầm lợi ích từ đổi tập tham số.

### 6.2 Thứ tự triển khai và điểm dừng

1. Reproduce CPO/GSPO trên pilot; tách output root để không nạp nhầm mask.
2. Thêm uniform interface cache/loss trước, kiểm tra đúng token/layer và đường gradient.
3. Thêm gate thấp hạng, thu pure RL gradients; đo throughput và so với uniform.
4. Thêm history sketch có byte budget và anchor; so joint/blockwise.
5. Chỉ chạy full MRCL sau khi pilot ổn định và overhead chấp nhận được.

Phân loại quyết định để tránh quá nhiều tuning:

- **Tuning chính:** \(\lambda_h,\lambda_z\).
- **Chốt bằng budget/pilot:** tập \(\mathcal I\), rank sketch, rank gate, cache fraction, interval cập nhật.
- **Giữ đơn giản ở v0:** gate mềm có mức sàn, tỷ lệ shrinkage cố định, một interface layer, một optimizer nền.
- Mọi biến đổi bổ sung phải giải quyết một failure mode đã thấy, không thêm vì có thể viết thêm contribution.

Không cam kết T4 hay phần trăm overhead trước khi đo. Teacher được dùng lúc tạo cache; score calibration và sketch arithmetic vẫn có chi phí. Sparse/low-rank về lưu trữ không tự có nghĩa tiết kiệm backward.

## 7. Giới hạn phải nói rõ trong paper

- Current-image anchoring chỉ bảo vệ trên support của dữ liệu hiện tại; không thay thế replay mọi domain cũ.
- Policy Fisher chỉ thấy hành vi được calibration bộc lộ; low-rank sketch vẫn có thể bỏ sót hướng.
- Neo giữ feature tại hệ tọa độ teacher có thể phạt cả biến đổi vô hại qua điểm đo.
- Gate second moment có thể bị noise hoặc language shortcut chi phối; nó đo support tối ưu, không đo chính xác ý nghĩa.
- Coupling chỉ được giữ trong tập tham số/tại giao diện đã chọn; không khẳng định full-model Fisher.
- Regularizer tính trên độ lệch khỏi anchor, không chỉ một bước; vẫn không cho bảo đảm không quên toàn chuỗi.
- “Thiếu bao phủ giám sát” là motivation có căn cứ, không phải causal result được chứng minh chỉ bằng bảng accuracy.

Những giới hạn này xác định phạm vi claim, không tạo nghĩa vụ phải làm một dự án thí nghiệm phụ cho mỗi điểm.

## 8. Tiêu chí thành công

Paper có cơ sở để tiếp tục khi:

1. Method cải thiện retention–plasticity so với CPO trong cùng protocol, với chi phí được báo rõ.
2. Gate hơn uniform/random ở mức regularization tương đương.
3. History sketch/coupling tạo giá trị đủ lớn so với diagonal hoặc blockwise; nếu không, bỏ thành phần đó và viết lại claim.
4. Câu chuyện cuối khớp với ablation thắng, không dựa vào một cơ chế chưa được kiểm chứng.

**Thông điệp dự kiến:** cho phép VLM thích nghi toàn mạng đòi hỏi một cơ chế phân biệt các hướng thay đổi theo task. Tín hiệu hiện tại, độ nhạy lịch sử và drift tại giao diện cung cấp cơ sở để xây hình học bảo toàn có tương tác giữa module. Gated interface regularization kết hợp bộ nhớ score là hiện thực hóa ứng viên của hình học đó.

Đây là hướng method-first để triển khai và kiểm chứng; mới hiện thực hóa nhánh regularization của flow ban đầu, chưa phải một optimizer/ticket/Nested Learning method hoàn chỉnh, kết quả SOTA hay cam kết novelty trước thực nghiệm.

## Phụ lục A. Bảng kết quả chính của ba benchmark

Chép theo đúng bảng so sánh method chính trong paper gốc của từng benchmark (giữ thứ tự dòng và cột như paper; cập nhật 20/10/2026).

### A.1 MRCL — CPO ([arXiv 2607.04364 v3](https://arxiv.org/html/2607.04364v3))

**Table 5. Qwen3-VL-2B**

| Method | MedBook | Navigation | We-Math2 | Puzzle | FinMME | MFT↑ | MFN↑ | MTA↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Zero-shot¹ | 52.63 | 0.00 | 17.23 | 35.75 | 32.75 | – | – | 27.67 |
| Full SFT | 44.65 | 0.55 | 33.41 | 83.25 | 33.60 | 66.32 | 39.09 | 52.02 |
| Zero-shot² | 47.20 | 1.65 | 40.40 | 22.00 | 31.45 | – | – | 28.54 |
| GRPO* | 76.23 | 17.10 | 51.24 | 61.50 | 42.15 | 53.72 | 49.64 | 51.59 |
| GRPO | 62.48 | 28.86 | 48.11 | 66.25 | 41.10 | 60.86 | 49.36 | 55.53 |
| GSPO | 69.27 | 11.95 | 45.20 | 75.75 | 41.05 | 68.23 | 48.64 | 57.96 |
| CPO | 76.06 | 43.38 | 49.03 | 78.00 | 42.65 | 68.28 | 57.82 | 62.28 |

**Table 2. Qwen3-VL-4B**

| Method | MedBook | Navigation | We-Math2 | Puzzle | FinMME | MFT↑ | MFN↑ | MTA↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Zero-shot¹ | 56.88 | 3.31 | 34.60 | 36.00 | 41.60 | – | – | 34.48 |
| Full SFT | 56.71 | 3.12 | 37.84 | 84.50 | 37.90 | 70.04 | 44.01 | 55.85 |
| Zero-shot² | 49.75 | 20.77 | 38.27 | 24.75 | 38.95 | – | – | 34.50 |
| GRPO* | 63.16 | 40.26 | 62.84 | 65.50 | 48.50 | 61.77 | 56.05 | 58.51 |
| GRPO | 70.63 | 39.34 | 58.18 | 68.25 | 47.75 | 67.29 | 56.83 | 60.04 |
| Dr.GRPO | 68.76 | 30.51 | 56.60 | 54.00 | 43.50 | 62.04 | 50.67 | 56.61 |
| SAPO | 78.27 | 0.00 | 28.37 | 34.00 | 29.00 | 57.62 | 33.93 | 44.53 |
| GSPO | 65.03 | 30.70 | 45.17 | 83.00 | 44.80 | 74.26 | 53.74 | 63.94 |
| CISPO | 57.39 | 0.18 | 23.37 | 48.50 | 27.55 | 49.97 | 31.40 | 38.77 |
| CPO | 90.83 | 76.84 | 63.64 | 77.50 | 49.00 | 73.24 | 71.56 | 72.81 |

**Table 6. Qwen3-VL-8B**

| Method | MedBook | Navigation | We-Math2 | Puzzle | FinMME | MFT↑ | MFN↑ | MTA↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Zero-shot¹ | 62.48 | 0.00 | 35.00 | 36.50 | 47.60 | – | – | 36.32 |
| Full SFT | 79.80 | 33.46 | 38.94 | 35.00 | 32.75 | 60.50 | 43.99 | 51.21 |
| Zero-shot² | 51.27 | 25.55 | 34.61 | 25.25 | 39.65 | – | – | 35.27 |
| GRPO | 73.51 | 6.62 | 55.43 | 72.25 | 45.80 | 64.99 | 50.72 | 57.06 |
| GSPO | 77.08 | 44.67 | 52.68 | 86.25 | 48.15 | 76.40 | 61.77 | 68.85 |
| CPO | 96.94 | 81.25 | 64.75 | 74.25 | 49.40 | 73.37 | 73.32 | 73.04 |

### A.2 CRG (chuỗi VLM) — CPR ([arXiv 2608.18574](https://arxiv.org/pdf/2608.18574), Appendix D.1)

Mọi dòng: Qwen2.5-VL-7B, 500 step. Final−Base, FWT, TLG, BWT tính bằng điểm phần trăm.

**Table 12. VLM quantitative reasoning**

| Role | Method | Base (%) | Final (%) | Final−Base | FWT | TLG | BWT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | Seq. RLVR | 24.8 | 25.5 | +0.7 | +1.4 | +5.1 | −7.2 |
| reference | MTRL | 24.8 | 30.9 | +6.1 | – | – | – |
| CL method | CPR | 24.8 | 37.2 | +12.5 | +13.2 | +16.0 | −18.0 |
| CL method | ReDo | 24.8 | 25.4 | +0.6 | −1.4 | −3.0 | +6.2 |
| CL method | FIRE | 24.8 | 0.4 | −24.4 | +0.1 | −3.2 | −28.3 |
| CL method | EWC | 24.8 | 24.0 | −0.8 | +2.9 | −10.7 | +10.3 |
| CL method | Muon | 24.8 | 42.7 | +17.9 | +13.9 | +6.3 | +1.6 |
| CL method | OSFT | 24.8 | 3.8 | −21.0 | −17.0 | −11.3 | +3.9 |
| CL method | KL-to-old-policy | 24.8 | 30.0 | +5.3 | +7.2 | −15.2 | +20.0 |

**Table 13. VLM spatial reasoning**

| Role | Method | Base (%) | Final (%) | Final−Base | FWT | TLG | BWT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | Seq. RLVR | 24.1 | 26.3 | +2.2 | +7.4 | −2.7 | −1.5 |
| reference | MTRL | 24.1 | 31.6 | +7.5 | – | – | – |
| CL method | CPR | 24.1 | 32.5 | +8.4 | +9.9 | +4.0 | −4.6 |
| CL method | ReDo | 24.1 | 28.7 | +4.7 | +1.9 | −3.7 | +8.1 |
| CL method | FIRE | 24.1 | 2.5 | −21.6 | −1.7 | −6.5 | −16.4 |
| CL method | EWC | 24.1 | 24.7 | +0.6 | −7.7 | +8.7 | −2.0 |
| CL method | Muon | 24.1 | 26.7 | +2.6 | −4.2 | +1.4 | +5.7 |
| CL method | OSFT | 24.1 | 30.0 | +5.9 | +1.2 | −1.4 | +7.6 |
| CL method | KL-to-old-policy | 24.1 | 42.4 | +18.4 | +7.7 | +14.5 | −3.1 |

**Table 14. VLM positional reasoning**

| Role | Method | Base (%) | Final (%) | Final−Base | FWT | TLG | BWT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | Seq. RLVR | 28.7 | 34.7 | +6.0 | −8.9 | +15.8 | −4.2 |
| reference | MTRL | 28.7 | 35.3 | +6.6 | – | – | – |
| CL method | CPR | 28.7 | 33.2 | +4.5 | −11.3 | +10.4 | +3.4 |
| CL method | ReDo | 28.7 | 30.5 | +1.7 | +0.7 | +2.3 | −1.6 |
| CL method | FIRE | 28.7 | 14.0 | −14.8 | −21.8 | +6.5 | −6.6 |
| CL method | Muon | 28.7 | 27.9 | −0.8 | −8.2 | +3.6 | +2.4 |
| CL method | EWC | 28.7 | 28.5 | −0.2 | −7.6 | +5.5 | +0.0 |
| CL method | OSFT | 28.7 | 22.5 | −6.2 | −4.0 | −5.2 | +2.6 |
| CL method | KL-to-old-policy | 28.7 | 26.5 | −2.2 | −9.6 | +10.8 | −7.8 |

### A.3 VizWiz–ImageNet–IconQA — RDB-CL ([arXiv 2605.18903](https://arxiv.org/html/2605.18903))

**Table 1. Qwen2.5-VL-7B-Instruct** (Order I: VizWiz → ImageNet → IconQA; Order II: VizWiz → IconQA → ImageNet; ΔΘ = dùng thêm tham số)

| Method | ΔΘ | Order I Avg. | Order I Last | Order I BwT | Order II Avg. | Order II Last | Order II BwT | Average Avg. | Average Last | Average BwT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Zero-shot | ✗ | 33.16 | 33.16 | – | 33.16 | 33.16 | – | 33.16 | 33.16 | – |
| SFT (Multi-task)* | ✗ | 54.95 | 54.95 | – | 54.95 | 54.95 | – | 54.95 | 54.95 | – |
| SFT (In order) | ✗ | 42.84 | 49.75 | −21.97 | 35.42 | 51.32 | −16.51 | 39.13 | 50.54 | −19.24 |
| MoELoRA | ✓ | 35.14 | 40.81 | −0.64 | 38.09 | 41.40 | −0.22 | 36.62 | 41.11 | −0.43 |
| HiDe-LLaVA | ✓ | 35.74 | 42.17 | 0.55 | 36.98 | 41.98 | 0.59 | 36.36 | 42.08 | 0.57 |
| GRPO | ✗ | 41.32 | 45.40 | −7.84 | 41.37 | 48.86 | −8.63 | 41.35 | 47.13 | −8.24 |
| GRPO+EWC | ✗ | 41.94 | 51.49 | −5.00 | 41.15 | 51.03 | −7.86 | 41.55 | 51.26 | −6.43 |
| GRPO+LwF | ✗ | 42.49 | 53.03 | −1.33 | 42.21 | 47.81 | −4.69 | 42.35 | 50.42 | −3.01 |
| RDB-CL | ✗ | 44.49 | 53.79 | −4.83 | 42.33 | 51.76 | −6.14 | 43.41 | 52.78 | −5.49 |

\* Cận trên.
