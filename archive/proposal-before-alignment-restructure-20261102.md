# Proposal: Thích nghi theo chênh lệch đóng góp và drift trong Continual VLM Reasoning

23/10/2026 · Đề xuất nghiên cứu

## 1. Introduction

**Continual VLM reasoning** là bài toán huấn luyện một vision–language model liên tiếp trên các nhiệm vụ suy luận từ ảnh và ngôn ngữ, đồng thời duy trì khả năng giải những nhiệm vụ đã học. Một nhiệm vụ mới có thể yêu cầu nhận ra chi tiết thị giác mới, kết hợp các bằng chứng đã có, hoặc thay đổi cách suy luận. Quá trình thích nghi vì vậy liên quan đến cả vision encoder và language decoder. Thách thức chính là **catastrophic forgetting**: những thay đổi giúp học nhiệm vụ hiện tại có thể làm suy giảm năng lực nhận thức và suy luận đã tích lũy. Trong thiết lập không replay, model phải giải quyết sự đánh đổi này khi chỉ truy cập dữ liệu task hiện tại.

Để hạn chế quên, các phương pháp regularization bảo vệ những hướng tham số quan trọng với lịch sử. Kirkpatrick và cộng sự sử dụng Fisher trong EWC; Luo và cộng sự xây dựng CPO cho continual reasoning dưới RL, dùng lịch sử dịch chuyển tham số để điều tiết cập nhật. Các phương pháp này cung cấp tín hiệu bảo toàn, nhưng còn để mở việc khai thác cấu trúc riêng của đường xử lý ảnh–ngôn ngữ khi quyết định cập nhật. [EWC](https://arxiv.org/abs/1612.00796), [CPO](https://arxiv.org/html/2607.04364v3)

Từ phía đa phương thức, Wu và cộng sự đề xuất MDGD để bảo toàn biểu diễn thị giác trong instruction tuning bằng feature alignment và điều chỉnh gradient. Zhang và cộng sự nghiên cứu sự thay đổi đóng góp của các modality, rồi đề xuất CMCDR để regularize các đóng góp đó qua task. Những hướng này cho thấy đối tượng cần giữ bao gồm cả biểu diễn lẫn cách các modality tham gia dự đoán. Câu hỏi tiếp theo là dùng những khác biệt ấy để **tổ chức chính không gian thích nghi**: thành phần nào cần thay đổi, và các thành phần nên phối hợp thay đổi theo hướng nào? [MDGD](https://aclanthology.org/2025.findings-emnlp.123/), [CMCDR](https://arxiv.org/html/2607.27260v2)

Lựa chọn mạng con cung cấp một cách giới hạn nơi được học. IAT, chẳng hạn, sử dụng calibration để phân bổ các rows của adapter theo tín hiệu task và chi phí lịch sử. Tuy nhiên, một quy tắc phân bổ theo task vẫn cần một cơ sở phù hợp với VLM: cùng một mức thay đổi tham số có thể tạo những ảnh hưởng khác nhau khi đặt ở phía trích xuất bằng chứng, phía sử dụng bằng chứng, hoặc ở những nhánh khác nhau bên trong mỗi phía. [IAT — bản thảo nội bộ](/Users/nnminh322/Desktop/personal/IAT_CRG/_ARR_Oct_2026__Continual_learning_for_LLM_reasoning/sections/method.tex)

**Điểm xuất phát của chúng tôi là sự không trùng khớp giữa nội dung được biểu diễn, nội dung task yêu cầu và phần nội dung thực sự được tín hiệu học hỗ trợ.** Một ảnh có thể chứa chữ, màu sắc, số lượng và quan hệ không gian, trong khi câu hỏi chỉ yêu cầu một phần. Khi chuyển từ đếm vật thể sang đọc biểu đồ, những phép biến đổi cần thích nghi cũng thay đổi. Nghiên cứu của Schrodi và cộng sự về ảnh–caption đã chỉ ra vai trò của information imbalance đối với cách contrastive VLM tổ chức biểu diễn. [Two Effects, One Trigger](https://arxiv.org/abs/2404.07983) Với continual reasoning, chúng tôi phát triển điểm xuất phát này thành một giả thuyết về **sự phân bố không đồng đều của lợi ích thích nghi và ảnh hưởng lên biểu diễn**, ở cả giữa các thành phần lẫn bên trong từng thành phần.

Giả thuyết có hai hệ quả gắn liền nhau. Thứ nhất, những vùng có đóng góp tương đương vào việc học task mới có thể gây mức xáo trộn rất khác nhau lên bằng chứng thị giác và quá trình sinh đáp án. Thứ hai, tác động của một vùng phụ thuộc vào những vùng cùng thay đổi: vision có thể điều chỉnh cách mã hóa một đặc trưng, còn LLM điều chỉnh cách đọc đặc trưng đó. Vì vậy, cần đánh giá **lợi ích và drift của một tổ hợp cập nhật**, thay vì suy nhu cầu học từ độ lớn gradient hoặc độ trôi riêng của từng module.

**Chúng tôi đề xuất xây không gian thích nghi từ cấu trúc chênh lệch này.** Phương pháp đặt tín hiệu cải thiện task cạnh độ nhạy của hai chức năng: cung cấp bằng chứng thị giác cho decoder và hình thành trạng thái sinh đáp án. Các phép đo được đưa về cùng không gian tham số, kết hợp với độ nhạy lịch sử để tạo một metric chức năng có tương tác giữa các thành phần. Metric này tham gia ngay vào việc chọn các nhánh MLP được phép học, tiếp tục định hình hướng cập nhật trong các nhánh ấy, và cung cấp đại lượng theo dõi drift tích lũy. Calibration là bước ước lượng; ticket và optimizer là hai cách sử dụng cùng một cấu trúc đo lường.

Ba đóng góp dự kiến, tương ứng với ba phần của Method, là:

1. **Mô hình hóa chênh lệch đóng góp–drift trong đường xử lý đa phương thức.** Kết hợp tín hiệu thích nghi với quan sát về bằng chứng thị giác, trạng thái sinh đáp án và độ nhạy lịch sử; từ đó xây hình học theo hướng, có tương tác giữa và trong các thành phần.
2. **Suy ra vùng thích nghi từ hình học chung.** Chọn các MLP channels hoàn chỉnh trong ViT và LLM bằng một bài toán cập nhật có cấu trúc, trong đó đóng góp của một channel được xét cùng ảnh hưởng của những channel khác.
3. **Tối ưu và kiểm soát cập nhật trong vùng đã chọn.** Dùng cùng metric để thay đổi hướng bước đi, rồi kiểm tra drift tích lũy so với checkpoint đầu task để điều tiết mức thích nghi thực tế.

## 2. Related & Prior Work

### 2.1. Chênh lệch thông tin, giám sát và đóng góp trong VLM

**Các thành phần của VLM không nhận cùng một dạng nội dung hay cùng một mức bao phủ giám sát.** Trong contrastive learning, Schrodi và cộng sự điều khiển lượng thông tin chung giữa ảnh và caption, qua đó xác định information imbalance là nguyên nhân của modality gap và object bias trong các thiết lập khảo sát. Kết quả này gợi ra một phân biệt quan trọng cho thích nghi: nội dung có trong biểu diễn và nội dung được mục tiêu huấn luyện ràng buộc là hai đối tượng khác nhau. [Two Effects, One Trigger](https://arxiv.org/abs/2404.07983)

Trong instruction tuning, MDGD phân tích sự suy giảm effective rank tại các vị trí image tokens ở hidden layer cuối decoder và đề xuất bảo toàn đặc trưng kết hợp điều chỉnh gradient; MDGD-GM bổ sung masking. Đây là bằng chứng trực tiếp cho việc quan sát biểu diễn thị giác trong đường xử lý của MLLM. CMCDR đi vào một khía cạnh khác: đo đóng góp modality bằng can thiệp tập con đầu vào và regularize sự thay đổi của các đóng góp đó, gồm cả biến thể không replay. [MDGD](https://aclanthology.org/2025.findings-emnlp.123/), [CMCDR](https://arxiv.org/html/2607.27260v2)

Các kết quả trên đặt ra hai yêu cầu cho thiết kế của chúng tôi. Một phép đo chỉ nhìn đáp án sẽ tập trung vào phần chức năng đang được task bộc lộ; cần thêm quan sát tại nơi bằng chứng thị giác được chuyển đến bộ đọc. Đồng thời, hai quan sát phải được liên hệ với **cùng một thay đổi tham số**, vì thay đổi biểu diễn và thay đổi cách sử dụng biểu diễn có thể cùng xuất hiện. Đóng góp được theo đuổi ở đây là biến quan hệ ấy thành cơ sở quyết định vùng và hướng thích nghi.

Trong proposal, trực giác về “mật độ thông tin” được vận hành ở mức **độ tập trung của tín hiệu học so với ảnh hưởng lên những chức năng được quan sát**. Gradient cung cấp vế thứ nhất; đáp ứng của biểu diễn đối với cập nhật cung cấp vế thứ hai. Cách đặt này tạo ra một phép đo phục vụ quyết định huấn luyện mà không cần gán một lượng tri thức ngữ nghĩa cho từng neuron.

### 2.2. Từ bất đối xứng giữa module đến lựa chọn bên trong module

**Thích nghi bất đối xứng đã có cơ sở trong continual VLM learning.** DMNSP của Kang và cộng sự sử dụng null-space projection ở nhiều lớp, với phân tích cho thấy visual adapter và language adapter có mức biến đổi tham số khác nhau trong CLIP. FPCD/FNP khai thác cập nhật visual FFN và hình học null space thích nghi theo lớp để ổn định quan hệ giữa các modality. Những hướng này cho thấy phân bổ đều hoặc bảo vệ giống nhau ở mọi thành phần không phải lựa chọn duy nhất. [DMNSP, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Kang_Dynamic_Multi-Layer_Null_Space_Projection_for_Vision-Language_Continual_Learning_ICCV_2025_paper.pdf), [FPCD/FNP](https://arxiv.org/html/2507.19839v2)

Ở cấp mạng con, Lottery Ticket Hypothesis nghiên cứu các subnetworks có thể huấn luyện hiệu quả từ initialization được xét. IAT phát triển lựa chọn theo task cho continual reasoning, với calibration và độ nhạy lịch sử làm cơ sở phân bổ các rows của LoRA. Các công trình này cung cấp prior về lựa chọn support; bài toán đang xét là lựa chọn nơi cập nhật **bên trong một VLM pretrained vẫn hoạt động đầy đủ trong forward**. [Frankle và Carbin, ICLR 2019](https://arxiv.org/abs/1803.03635), [Method của IAT](/Users/nnminh322/Desktop/personal/IAT_CRG/_ARR_Oct_2026__Continual_learning_for_LLM_reasoning/sections/method.tex)

Để đi từ mức module xuống bên trong module, chúng tôi chọn một đơn vị có nghĩa kiến trúc: **nhánh hidden channel hoàn chỉnh của MLP**. Nhánh này xác định điều kiện kích hoạt một phép biến đổi và cách ghi đóng góp của nó vào residual stream. Nghiên cứu neuron trong CLIP của Gandelsman và cộng sự cho thấy ảnh hưởng có tính chọn lọc theo ảnh, đa nghĩa và truyền qua các attention heads phía sau. Điều đó thúc đẩy việc đánh giá một channel trong đường tính toán đầy đủ, thay vì coi trọng số hoặc activation của nó là một kho tri thức độc lập. [Interpreting the Second-Order Effects of Neurons in CLIP](https://arxiv.org/abs/2406.04341)

Khoảng trống chúng tôi tập trung là **lựa chọn có tính đến tương tác chức năng**. Hai channel ở ViT và LLM có thể có ý nghĩa khác khi được cập nhật cùng nhau so với khi được chấm độc lập. Vì vậy, calibration được dùng để ước lượng một bài toán cập nhật chung; support được rút ra từ bài toán đó, thay vì bắt đầu bằng một thứ hạng độc lập rồi mới bổ sung kiểm soát đa phương thức.

### 2.3. Hình học bảo toàn và điều khiển quá trình thích nghi

**Hình học cần phản ánh ảnh hưởng của chuyển động lên chức năng cần giữ.** EWC dùng Fisher để bảo vệ tham số; NCL kết hợp thông tin lịch sử với việc định hướng tối ưu. Trong continual reasoning, CPO xuất phát từ bảo toàn hành vi trên task cũ và triển khai regularization dựa trên chuyển động tham số tích lũy. Các hướng này cung cấp cơ sở cho việc lưu độ nhạy lịch sử khi không replay. [EWC](https://arxiv.org/abs/1612.00796), [Natural Continual Learning](https://arxiv.org/abs/2106.08085), [CPO](https://arxiv.org/html/2607.04364v3)

Các geometric optimizers đã cung cấp những nguyên lý tạo bước có cấu trúc. Muon có diễn giải theo spectral-norm trust region; Liu và cộng sự liên hệ spectral norm của cập nhật với task interference. FISMO đưa Fisher có cấu trúc vào optimizer, còn Muon-OGD kết hợp hình học phổ với ràng buộc tránh nhiễu lịch sử. [Phân tích gradient orthogonalization](https://arxiv.org/abs/2503.12645), [When Muon Meets Task Interference](https://arxiv.org/abs/2608.27518), [FISMO](https://arxiv.org/abs/2601.21750), [Muon-OGD](https://arxiv.org/abs/2605.08949)

Proposal xây tiếp trên nguyên lý hình học đó bằng cách xác định **cái gì làm một hướng cập nhật trở nên đắt trong VLM hiện tại**: ảnh hưởng của nó lên bằng chứng thị giác, trạng thái sinh đáp án và các hành vi đã học. Jacobian đưa những quan sát này về không gian tham số, tạo pullback metric; trong metric đó, các khối chéo mô tả tương tác giữa những vùng cùng thích nghi. Quan hệ giữa Fisher, Gauss–Newton và curvature của khoảng cách chức năng cung cấp nền toán học cho bước này. [Martens, JMLR 2020](https://jmlr.org/papers/v21/17-678.html)

Một metric cục bộ còn cần được nối với quá trình học kéo dài. Nhiều bước có chi phí riêng nhỏ vẫn có thể tích lũy drift theo cùng một hướng. Do đó, phương pháp dùng hình học để sinh hướng, đồng thời đo thay đổi thực tế so với một reference cố định trong task. Hai quyết định phục vụ hai phạm vi: **hướng đi thuận lợi ở trạng thái hiện tại** và **mức thay đổi tích lũy được chấp nhận**.

## 3. Method

Phương pháp triển khai ba mắt xích: **đo chênh lệch đóng góp–drift → suy ra vùng thích nghi → cập nhật và kiểm soát bằng cùng hình học**. Xét chuỗi task \(\mathcal D_1,\ldots,\mathcal D_T\), ranh giới task đã biết, mỗi task chỉ truy cập dữ liệu hiện tại. Model gồm vision encoder \(\theta_V\), projector/mergers \(\theta_P\) và language decoder \(\theta_L\). Checkpoint đầu task là \(\bar\theta_t=\theta_{t-1}\). Mọi task sử dụng cùng một model khi inference.

Loss \(\mathcal L_t\) là objective RL của protocol continual reasoning được chọn, với GSPO, reward, rollout và loss reduction nhất quán giữa calibration và training. Các hệ số, ngân sách tham số \(K_t\), ngân sách drift \(\varepsilon_t>0\) và giới hạn tính toán của solver được chốt trên development protocol. Các ký hiệu \(V,L\) bên dưới chỉ **nhánh tham số**; decoder xử lý cả thông tin ảnh lẫn ngôn ngữ.

Gọi \(\mathcal I\) là pool tọa độ MLP được xác định theo các channel ở §3.2. Các gradient và vector cập nhật \(g,h,u,d\) thuộc \(\mathbb R^{|\mathcal I|}\). Trong biểu thức \(\theta+u\), \(u\) được nhúng vào model đầy đủ, còn tọa độ ngoài pool giữ nguyên.

### 3.1. Mô hình hóa chênh lệch đóng góp–drift

**Ta cần biết một thay đổi giúp task bao nhiêu và làm thay đổi những chức năng nào.** Hai câu hỏi này tách đóng góp thích nghi khỏi mức ảnh hưởng lên biểu diễn. Với gradient task \(g_t=\nabla_{\theta_{\mathcal I}}\mathcal L_t\) và một thay đổi nhỏ \(u\), lợi ích cục bộ được xấp xỉ bởi
\[
B_t(u)=-g_t^\top u.
\tag{1}
\]
Một \(B_t(u)\) lớn cho thấy hướng đó có triển vọng cải thiện objective hiện tại. Để quyết định có nên sử dụng hướng ấy, ta đặt lợi ích này cạnh tác động của nó lên đường xử lý đa phương thức.

**Quan sát bằng chứng thị giác và trạng thái sinh đáp án phục vụ hai mục đích khác nhau.** Bằng chứng mà decoder có thể đọc cần một điểm quan sát riêng với kết quả của quá trình đọc. Chúng tôi dùng hai tập trạng thái:

- \(z^{\mathrm{img}}\): hidden states tại các vị trí image tokens, **sau input normalization và ngay trước attention của block decoder cuối**. Chúng đi vào phép tạo keys/values mà các vị trí phía sau có thể truy cập.
- \(z^{\mathrm{ans}}\): hidden states sau final normalization, trước output head, tại các vị trí dự đoán response tokens. Chúng quan sát kết quả tổng hợp bằng chứng và suy luận, đồng thời bao phủ tác động của các lớp decoder cuối.

Hai tập này là những quan sát chức năng của VLM. Tập thứ nhất giữ một điểm nhìn vào bằng chứng thị giác khả dụng; tập thứ hai giữ một điểm nhìn vào việc sử dụng bằng chứng để sinh đáp án. Cả hai có thể chịu ảnh hưởng của tham số ViT và LLM. Vị trí đo thứ nhất được chọn trước attention cuối vì đó là nơi trạng thái ảnh còn trực tiếp đi vào phép đọc của decoder. [Kiến trúc Qwen3-VL trong Transformers](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py)

**Dùng cùng inputs và cùng thang đo để drift phản ánh sự thay đổi của model.** Đầu task, lấy tập probe nhỏ \(\mathcal P_t\) từ dữ liệu training hiện tại. Với mỗi prompt \(a=(x_a,q_a)\), model tham chiếu sinh một response cố định \(\bar y_a\). Teacher forcing trên cùng chuỗi \((x_a,q_a,\bar y_a)\) cho phép so sánh cùng các vị trí qua toàn task. Các vị trí đáp án là vị trí dự đoán từng token, bao gồm token đầu và EOS nếu có; sequence bị cắt theo một giới hạn cố định.

Với \(b\in\{\mathrm{img},\mathrm{ans}\}\), gọi \(N_{a,b}\) là số vị trí được quan sát, \(d_b\) là chiều trạng thái và \(z^b_{a,p}(\theta)\) là vector ở vị trí \(p\). Đặt thang đo từ reference:
\[
\sigma_{t,b}^2
=
\max\!\left\{
\delta_z,\,
\frac{1}{|\mathcal P_t|}
\sum_a\frac{1}{N_{a,b}d_b}
\sum_p\|z^b_{a,p}(\bar\theta_t)\|_2^2
\right\},
\qquad \delta_z>0.
\tag{2}
\]
Ghép các trạng thái đã chuẩn hóa thành
\[
\Phi_{t,b}(\theta)
=
\operatorname{concat}_{a,p}
\frac{z^b_{a,p}(\theta)}
{\sqrt{|\mathcal P_t|N_{a,b}d_b}\,\sigma_{t,b}},
\qquad
\Phi_t(\theta)=
\begin{bmatrix}
\Phi_{t,\mathrm{img}}(\theta)\\
\Phi_{t,\mathrm{ans}}(\theta)
\end{bmatrix}.
\tag{3}
\]
Chuẩn hóa theo prompt, token và chiều ngăn ảnh nhiều patch hoặc response dài tự động chiếm ưu thế. Hai family có cùng trọng số sau chuẩn hóa như một lựa chọn thiết kế; trọng số này không gán hai bên cùng lượng thông tin. Probe, teacher responses, preprocessing, masks và \(\sigma_{t,b}\) được giữ cố định; phép đo thực hiện trong chế độ deterministic.

**Độ nhạy lịch sử bổ sung những chức năng đã học mà probe hiện tại không bao phủ.** Sau task \(k\), trên dữ liệu hiện tại của chính task đó, thu score của policy đã học:
\[
s_{k,a}
=
\nabla_{\theta_{\mathcal I}}
\log\pi_{\theta_k}(y_a\mid x_a,q_a),
\qquad
y_a\sim\pi_{\theta_k}(\cdot\mid x_a,q_a),
\qquad
\widehat F_{k,ii}=\frac1{m_k}\sum_{a=1}^{m_k}s_{k,a,i}^2.
\tag{4}
\]
Ở đây \(\mathcal I\) là pool tham số MLP được định nghĩa ở §3.2. Score dùng log-probability của toàn response, không nhân advantage; sampling và scoring dùng cùng phân phối, temperature, token support và stopping rule. Thống kê được thu trên toàn pool, kể cả channel chưa được train ở task đó. Bộ nhớ trước task \(t\) là
\[
\Omega_{t,i}=
\begin{cases}
0,&t=1,\\[2pt]
\displaystyle\frac1{t-1}\sum_{k<t}\widehat F_{k,ii},&t>1.
\end{cases}
\tag{5}
\]
Chỉ giữ trung bình tích lũy này qua task; các mẫu và trajectories dùng để tính được giải phóng. Đây là ký ức độ nhạy theo tọa độ, được dùng như một xấp xỉ bảo toàn quanh checkpoint mới nhất.

**Một năng lượng chung liên kết lịch sử với hai quan sát đa phương thức.** Gọi \(d=\theta_{\mathcal I}-\bar\theta_{t,\mathcal I}\), \(D_{\Omega_t}=\operatorname{diag}(\Omega_t)\). Định nghĩa
\[
\boxed{
V_t(\theta)
=
\frac12d^\top D_{\Omega_t}d
+
\frac{\lambda_z}{2}
\|\Phi_t(\theta)-\Phi_t(\bar\theta_t)\|_2^2,
\qquad \lambda_z>0.
}
\tag{6}
\]
Số hạng đầu đặt chi phí lên chuyển động theo những tọa độ từng nhạy với hành vi đã học. Số hạng thứ hai quan sát model đang làm thay đổi bằng chứng và quá trình trả lời như thế nào trên inputs hiện tại. Chúng tạo **một đại lượng bảo toàn duy nhất**, dùng xuyên suốt selection và training.

**Hình học xuất hiện khi đưa thay đổi ở biểu diễn về những hướng cập nhật tham số.** Tại trạng thái \(\theta\), gọi
\[
J_t(\theta)=
\frac{\partial\Phi_t(\theta)}{\partial\theta_{\mathcal I}},
\qquad
M_t(\theta)
=
D_{\Omega_t}+\lambda_zJ_t(\theta)^\top J_t(\theta).
\tag{7}
\]
Quanh reference, residual trong (6) bằng không, nên
\[
V_t(\bar\theta_t+u)
=
\frac12u^\top M_t(\bar\theta_t)u
+o(\|u\|^2).
\tag{8}
\]
Như vậy, \(M_t(\bar\theta_t)\) là Hessian của năng lượng bảo toàn tại reference. Ở các trạng thái sau, (7) là xấp xỉ Gauss–Newton dương bán xác định của cùng năng lượng. Đối tượng hình học được đo là **thay đổi chức năng cần giữ**, còn \(g_t\) đo nhu cầu cải thiện task.

**Các khối chéo khiến chi phí một thành phần phụ thuộc vào những thành phần cùng thay đổi.** Viết \(J_t=[J_V\ J_L]\) trên hai pool ViT và LLM:
\[
\begin{aligned}
\|J_tu\|_2^2
={}&\|J_Vu_V\|_2^2+\|J_Lu_L\|_2^2\\
&+2\langle J_Vu_V,J_Lu_L\rangle.
\end{aligned}
\tag{9}
\]
Số hạng cuối ghi nhận sự bù trừ hoặc khuếch đại tại các chức năng được quan sát. Cùng phép phân rã áp dụng cho hai channel trong một module. Do đó, chênh lệch được xét ở cả cấp ViT–LLM lẫn nội bộ từng phía, với một cách định nghĩa thống nhất. Các khối tương tác này được ước lượng trên probe hiện tại; ký ức lịch sử trong (5) giữ xấp xỉ đường chéo.

Cặp \(\bigl(-g_t^\top u,\;u^\top M_tu\bigr)\) là cách vận hành giả thuyết trung tâm: **bao nhiêu tín hiệu cải thiện task được thu nhận bằng một mức xáo trộn chức năng**. Một hướng có gradient lớn nhưng làm thay đổi nhiều biểu diễn có thể kém thuận lợi hơn hướng khác có cùng lợi ích. Một channel có ít lợi ích trực tiếp vẫn có thể cần thiết để bù tác động của channel khác. Đây là thông tin sẽ quyết định vùng được học ở phần tiếp theo.

### 3.2. Suy ra vùng thích nghi từ hình học chung

**Vùng thích nghi cần có đơn vị đủ nhỏ để lựa chọn, đồng thời đủ hoàn chỉnh để thay đổi một phép biến đổi đặc trưng.** Chúng tôi dùng hidden channel của MLP ở cả ViT và LLM. Với ViT MLP, đóng góp của một channel có dạng
\[
f_j(h)=v_j\,\phi(a_j^\top h+\beta_j).
\tag{10}
\]
Nhóm tham số \(\mathcal G_j\) gồm input row \(a_j\), bias \(\beta_j\) và output column \(v_j\). Với gated MLP của LLM,
\[
f_j(h)=v_j\,\operatorname{SiLU}(a_j^\top h)\,(b_j^\top h),
\tag{11}
\]
nhóm tương ứng gồm gate row, up row và down column, cùng các bias theo channel nếu có. Bias đầu ra dùng chung nằm ngoài nhóm.

Cập nhật cả nhánh cho phép thay đổi **điều kiện tạo đặc trưng** và **cách đặc trưng đóng góp vào residual stream**. Đây là lý do dùng một channel hoàn chỉnh thay cho một row tùy ý. Pool gồm MLP blocks trong ViT và LLM; patch embedding, attention weights, projector/mergers, normalization, embeddings và output head giữ nguyên tham số. Toàn bộ các thành phần này vẫn tham gia forward, nên ảnh hưởng lan truyền và các đường DeepStack của Qwen3-VL vẫn được phép đo chức năng quan sát.

Gọi \(\mathcal G\) là tập chỉ số channel, \(\mathcal I=\bigcup_{j\in\mathcal G}\mathcal G_j\), \(c_j=|\mathcal G_j|\). Các nhóm tham số không giao nhau. Một ticket \(\mathcal S_t\) thỏa
\[
\sum_{j\in\mathcal S_t}c_j\le K_t.
\tag{12}
\]
Ngân sách đếm theo số tham số vì một channel ViT và một channel gated LLM có chi phí khác nhau. Nó được chia từ một pool chung, nên cả tỷ lệ ViT–LLM lẫn phân bố giữa các layer đều là kết quả lựa chọn.

**Chọn support và chọn một thay đổi có ích phải dựa trên cùng mục tiêu.** Tại đầu task, đặt \(M_{t,0}=M_t(\bar\theta_t)\). Dùng gradient calibration \(\hat g_t\) để xây bài toán cục bộ
\[
\begin{aligned}
\min_u\quad
Q_{t,0}(u)
&=
\hat g_t^\top u
+\frac{1}{2\eta_0}u^\top D_{t,0}u
+\frac{\lambda}{2}u^\top M_{t,0}u,\\
\text{s.t.}\quad
&\sum_{j:\,u_{\mathcal G_j}\ne0}c_j\le K_t.
\end{aligned}
\tag{13}
\]
Trong đó \(D_{t,0}\) là ma trận đường chéo dương dùng chuẩn hóa bước, \(\eta_0>0\) là quy mô bước tham chiếu và \(\lambda>0\) điều tiết chi phí chức năng. Ba số hạng lần lượt khuyến khích cải thiện task, giữ bước trong phạm vi cục bộ và tránh chuyển động đắt theo hình học đã đo.

Điểm quan trọng của (13) nằm ở số hạng **chung** \(u^\top M_{t,0}u\). Khi một channel được đưa vào, ảnh hưởng của nó được xét cùng các channel còn lại. Ví dụ, nếu một thay đổi ViT có ích nhưng làm lệch cách mã hóa, thay đổi phía LLM giúp bù độ lệch có thể được bài toán ưu tiên dù gradient riêng của nó nhỏ. Ticket vì thế được suy ra từ cấu trúc phối hợp thích nghi; không áp một quota cố định cho từng phía.

**Calibration chỉ ước lượng những đại lượng mà bài toán này cần.** Trên một tập prompt nhỏ của task hiện tại, giữ model ở \(\bar\theta_t\), sinh rollout và thu gradient theo prompt group \(g^{(a)}\). Đặt
\[
\hat g_t=\frac1m\sum_a g^{(a)},
\qquad
[D_{t,0}]_{ii}
=
\sqrt{\frac1m\sum_a(g_i^{(a)})^2}+\delta_D,
\qquad \delta_D>0.
\tag{14}
\]
Mỗi prompt group là một đơn vị thống kê; patch hoặc response token không được xem là những mẫu độc lập. \(D\) chuẩn hóa độ lớn tọa độ để bài toán số ổn định. Vai trò đo drift và tương tác thuộc về \(M\). Không cần dự báo quỹ đạo AdamW nhiều bước: calibration giải một bài toán cập nhật cục bộ theo chính metric sẽ dùng khi học.

**Giải gần đúng bằng một vòng lặp có cấu trúc, không cần lập ma trận Hessian.** Đặt
\[
A=D/\eta+\lambda M,
\qquad
Q(u)=g^\top u+\tfrac12u^\top Au.
\tag{15}
\]
Bắt đầu từ \(u^{(0)}=0\), lặp một số bước hữu hạn:
\[
w^{(k)}
=
u^{(k)}-\tau_kD^{-1}\bigl(g+Au^{(k)}\bigr),
\qquad
u^{(k+1)}=\mathcal H_K^D(w^{(k)}).
\tag{16}
\]
Phép \(\mathcal H_K^D\) giữ các nhóm có tổng chi phí không vượt \(K\), đặt nhóm còn lại bằng không. Để xấp xỉ phép chiếu trong chuẩn \(D\), xếp các nhóm theo
\[
e_j/c_j,
\qquad
e_j=w_{\mathcal G_j}^\top D_{\mathcal G_j}w_{\mathcal G_j},
\tag{17}
\]
rồi lần lượt giữ nhóm còn vừa ngân sách. Đây là bước làm thưa của solver; các \(w_{\mathcal G_j}\) đã được tính từ **gradient của mục tiêu chung có coupling**, nên (17) không phải điểm lợi ích–rủi ro độc lập ban đầu.

Mỗi vòng bắt đầu với \(\tau_k=\eta\), giảm một nửa nếu ứng viên không làm giảm \(Q\); khi hết số lần thử thì dừng và giữ nghiệm khả thi tốt nhất, với \(u=0\) luôn là một lựa chọn. Số vòng và số lần giảm bước được giới hạn trước. Lấy support của nghiệm làm \(\mathcal S_t\); bước calibration không được áp vào model. Đây là xấp xỉ hữu hạn cho bài toán chọn nhóm, không cần giả định tìm được nghiệm tổ hợp tối ưu.

Tích ma trận–vector được tính trực tiếp:
\[
Mv
=
D_{\Omega_t}v
+\lambda_zJ^\top(Jv).
\tag{18}
\]
Một JVP tính \(Jv\), rồi một VJP tính \(J^\top(Jv)\). Cách tính này giữ các khối tương tác trên tập probe mà không tách độc lập activation và gradient, cũng không cần chạy một phép thử riêng cho từng channel.

Ticket được giữ cố định trong task. Các task sau chọn lại trên cùng pool, nên một channel có thể được tái sử dụng nếu phù hợp với hình học khi đó. Nếu solver chỉ tìm được nghiệm rỗng, task không phát sinh cập nhật. Lựa chọn support giới hạn nơi trọng số thay đổi; phép đo ở §3.1 tiếp tục quan sát cả ảnh hưởng truyền qua những thành phần có trọng số cố định.

### 3.3. Tối ưu và kiểm soát cập nhật bằng cùng hình học

**Sau khi chọn vùng, vẫn cần chọn hướng đi trong vùng đó.** Hai cập nhật trên cùng ticket có thể mang lợi ích tương tự nhưng chi phí drift khác nhau. Tại bước \(n\), dùng gradient minibatch \(g_{t,n}=\nabla_{\theta_{\mathcal I}}\mathcal L_t\) và metric \(M_{t,n}=M_t(\theta_{t,n})\). Khởi tạo bộ tích lũy \(v_{t,0}=m^{-1}\sum_a(g^{(a)})^2\) từ calibration. Với mỗi minibatch, tính trạng thái ứng viên \(v^+=\beta v_{t,n}+(1-\beta)g_{t,n}^2\), \(0\le\beta<1\), rồi đặt \(D_{t,n}=\operatorname{diag}(\sqrt{v^+}+\delta_D)\); các phép bình phương và căn thực hiện theo tọa độ. Chỉ commit \(v^+\) khi cập nhật được chấp nhận.

Để hướng đi còn có khả năng sửa drift đã tích lũy, tính thêm gradient của chính năng lượng (6):
\[
h_{t,n}=\nabla_{\theta_{\mathcal I}}V_t(\theta_{t,n})
=D_{\Omega_t}d_{t,n}
+\lambda_zJ_{t,n}^\top
\bigl[\Phi_t(\theta_{t,n})-\Phi_t(\bar\theta_t)\bigr].
\]
Ở đầu task, \(h_{t,0}=0\), nên bài toán lựa chọn (13) là trường hợp khởi đầu của cùng quy tắc. Trong training, dùng \(g_{t,n}+\lambda h_{t,n}\) làm hệ số tuyến tính của (15). Điều này đưa phản hồi về drift đã có vào hướng đi, còn \(M_{t,n}\) định hình ảnh hưởng của bước mới. Mọi đại lượng được cố định trong một lần giải cục bộ.

Gọi \(P_{\mathcal S_t}\) là phép nhúng tọa độ ticket vào pool đầy đủ. Hình học trong ticket là
\[
M_{\mathcal S_t,n}
=
P_{\mathcal S_t}^\top M_{t,n}P_{\mathcal S_t}.
\tag{19}
\]
Đây là cùng metric của §3.1 bị giới hạn về support đã chọn. Nếu giải chính xác bài toán bậc hai trên support, bước có dạng
\[
\boxed{
u_{t,n}
=
-P_{\mathcal S_t}
\left(
D_{\mathcal S_t,n}/\eta_n
+\lambda M_{\mathcal S_t,n}
\right)^{-1}
P_{\mathcal S_t}^\top\bigl(g_{t,n}+\lambda h_{t,n}\bigr).
}
\tag{20}
\]
Trong triển khai, dùng lại vòng lặp (16) với hệ số tuyến tính \(g_{t,n}+\lambda h_{t,n}\), thay phép chọn nhóm bằng phép mask cố định \(\mathcal S_t\); không lập nghịch đảo. Giữ ứng viên có giá trị \(Q\) tốt nhất sau số vòng được cấp. Bước này là toàn bộ đề xuất tham số trước controller; tọa độ ngoài ticket luôn nhận bước bằng không. Với minibatch có learning rate bằng không, bỏ qua giải bài toán và chuyển tiếp lịch training để tránh phép chia cho \(\eta_n=0\).

Đây là bước Gauss–Newton có damping và chuẩn hóa đường chéo cho mục tiêu cục bộ \(\mathcal L_t+\lambda V_t\). \(\lambda\) cân ảnh hưởng bảo toàn trong hướng đi; \(\varepsilon_t\) ở dưới đặt trần drift tích lũy. Công thức (20) làm rõ vai trò của geometric optimization: metric **đổi hướng tương đối giữa các tọa độ**, ưu tiên những tổ hợp học được task với ít xáo trộn hơn. Nó không chỉ nhân toàn bộ bước AdamW với một hệ số. \(D\) cung cấp chuẩn hóa nền; \(M\) đưa đặc tính của đường xử lý đa phương thức và lịch sử vào hình dạng bước đi. Vì thế, chọn một optimizer theo tên như Muon không phải điều kiện của phương pháp; điều kiện là hướng cập nhật thực sự sử dụng hình học đã xây.

**Hình học cục bộ cần đi kèm phản hồi về drift đã tích lũy.** Metric được tuyến tính hóa lại tại trạng thái hiện tại để tạo hướng, nhưng reference và hàm \(V_t\) trong (6) giữ nguyên suốt task. Sau khi có \(u_{t,n}\), chọn bước lớn nhất trong một tập backtracking hữu hạn:
\[
\alpha_{t,n}
=
\max\left\{
\alpha\in\{1,\gamma,\ldots,\gamma^{L_{\mathrm{bt}}},0\}:
V_t(\theta_{t,n}+\alpha u_{t,n})\le\varepsilon_t
\right\},
\quad 0<\gamma<1.
\tag{21}
\]
Cập nhật được chấp nhận là
\[
\theta_{t,n+1}
=
\theta_{t,n}+\alpha_{t,n}u_{t,n}.
\tag{22}
\]
Từng ứng viên được đánh giá từ cùng checkpoint hiện tại, trên toàn tập probe cố định; không sinh lại response hoặc đổi thang chuẩn hóa giữa các lần thử. Kiểm tra số hạng lịch sử trước để loại sớm ứng viên đã vượt ngân sách. Chỉ commit tham số và trạng thái optimizer của bước được chấp nhận; \(\alpha=0\) giữ nguyên cả hai. Lịch minibatch và learning rate vẫn tiến theo số lần thử đã quy định trong protocol.

**Ngân sách kiểm soát tổng thay đổi so với đầu task.** Xấp xỉ Gauss–Newton tại trạng thái hiện tại cho thấy vai trò của drift đã có:
\[
V_t(\theta_{t,n}+\alpha u)
\approx
V_t(\theta_{t,n})
+\alpha h_{t,n}^\top u
+\tfrac{\alpha^2}{2}u^\top M_{t,n}u.
\tag{23}
\]
Số hạng \(h_{t,n}^\top u\) phân biệt bước đang tiếp tục tích lũy drift với bước đang bù drift đã có. Phép kiểm tra (21) dùng giá trị \(V_t\) thực tế, nên không bỏ qua ảnh hưởng tích lũy này. Vì \(V_t(\bar\theta_t)=0\), các checkpoint được chấp nhận nằm trong miền \(V_t\le\varepsilon_t\) của phép đo đã định nghĩa. Khi mọi bước dương được thử đều vượt miền này, controller bỏ qua cập nhật đó.

Đây là cách dùng tư tưởng kiểm soát trạng thái cho quá trình thích nghi: có một mức thay đổi được phép và phản hồi trên thay đổi thực tế. Phạm vi kiểm soát là năng lượng trên probe cùng ký ức độ nhạy; hiệu quả bảo toàn các task được đánh giá bằng kết quả continual learning.

**Toàn bộ quy trình sử dụng một đối tượng đo lường xuyên suốt.**

1. **Đầu task:** cố định reference, lập probes và cache hai family trạng thái; calibration thu gradient và chuẩn hóa tọa độ.
2. **Chọn vùng:** giải gần đúng (13) với cùng metric chức năng để lấy MLP-channel ticket.
3. **Trong task:** tạo hướng bằng (20), triển khai qua solver chung, rồi điều tiết bước bằng (21).
4. **Cuối task:** thu độ nhạy policy trên toàn pool và cập nhật \(\Omega\); giải phóng probes, trajectories và cache của task đã kết thúc.

Chi phí bổ sung chủ yếu đến từ các JVP/VJP trên tập probe và các forward kiểm tra bước. Tính gradient của mỗi vòng solver và đánh giá các ứng viên sau phép chọn nhóm có thể cần thêm các tích dạng (18); tổng chi phí phụ thuộc cả số vòng lẫn số ứng viên được kiểm tra. Calibration làm việc trên toàn pool, còn training làm việc trên ticket. Bộ nhớ gồm một vector độ nhạy lịch sử, các vector làm việc của solver và cache reference; không tăng theo số task. Ngân sách solver và kích thước probe cần được báo cáo cùng wall-clock và bộ nhớ thực tế, vì giữ coupling có chi phí cao hơn chấm điểm diagonal.

Đánh giá dự kiến dùng continual VLM reasoning theo protocol MRCL, với CPO là đối chứng chính. Ba đối chiếu trực tiếp với ba luận điểm là: bỏ quan sát bằng chứng ảnh; thay coupling ViT–LLM bằng metric chéo khối khi chọn và cập nhật; và giữ ticket nhưng thay hướng hình học bằng bước chuẩn hóa nền. So sánh có cùng ngân sách cập nhật và báo cáo cả học mới, quên, chi phí tính toán. Các log về phân bố ticket giữa ViT–LLM, giữa các layer, drift của hai family và tỷ lệ chấp nhận bước cung cấp diễn giải từ chính quá trình training. Những kiểm tra này tập trung đánh giá phương pháp và cơ chế đã đề xuất, không đòi hỏi một benchmark tổng hợp riêng về lượng thông tin.
