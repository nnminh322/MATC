# Proposal: Điều khiển drift của quan hệ ảnh–ngôn ngữ trong Continual VLM Reasoning

02/11/2026 · Đề xuất nghiên cứu

## 1. Introduction

**Continual VLM reasoning** là bài toán học liên tiếp các nhiệm vụ suy luận từ ảnh và ngôn ngữ, đồng thời giữ khả năng giải những nhiệm vụ đã học. Khi chuyển từ đếm vật thể sang đọc biểu đồ, chẳng hạn, model phải thích nghi với bằng chứng mới và cách suy luận mới. Những cập nhật này có thể làm suy giảm năng lực trên task trước, gây **catastrophic forgetting**. Trong thiết lập không replay, phương pháp chỉ truy cập dữ liệu task hiện tại nên cần xác định những thay đổi nào giúp học mới mà vẫn giữ được các quan hệ đã hữu ích cho suy luận.

Để giảm quên, các phương pháp như EWC bảo vệ những tham số nhạy với lịch sử. CPO mở rộng hướng bảo toàn sang continual reasoning dưới RL, sử dụng regularization trên chuyển động tham số tích lũy. Các phương pháp này cung cấp cơ sở giữ hành vi cũ, nhưng chưa lấy sự thay đổi quan hệ ảnh–ngôn ngữ làm căn cứ trực tiếp để lựa chọn vùng thích nghi. [EWC](https://arxiv.org/abs/1612.00796), [CPO](https://arxiv.org/html/2607.04364v3)

Một nhánh nghiên cứu gần hơn xem xét **modality gap**: cấu trúc khác biệt giữa biểu diễn ảnh và văn bản trong không gian chung. Huang và cộng sự đề xuất MG-CLIP, kết hợp bảo toàn và bù modality gap trong continual CLIP. Peng và cộng sự đề xuất FPCD, dùng null-space projection và contrastive distillation để hạn chế biến dạng quan hệ ảnh–text. Các nghiên cứu này đặt ra một hướng rõ ràng: sự thay đổi của quan hệ đa phương thức là một đối tượng cần quan sát khi chống quên. Với VLM sinh văn bản, câu hỏi tiếp theo là quan hệ đó được thể hiện như thế nào trong decoder, và ảnh hưởng đến quyết định cập nhật ở đâu, theo hướng nào. [MG-CLIP](https://arxiv.org/abs/2507.09118), [FPCD](https://arxiv.org/html/2507.19839v2)

**Điểm xuất phát của chúng tôi là chênh lệch giữa nội dung được biểu diễn và nội dung được task giám sát.** Một ảnh có thể chứa đồng thời chữ viết, màu sắc, số lượng và quan hệ không gian, trong khi câu hỏi chỉ yêu cầu một phần. Nghiên cứu *Two Effects* cho thấy information imbalance giữa ảnh và caption ảnh hưởng đến modality gap trong contrastive VLM. [Schrodi và cộng sự](https://arxiv.org/abs/2404.07983) Trong continual reasoning, phần nội dung được yêu cầu thay đổi theo task; tín hiệu RL tiếp tục phụ thuộc vào những khác biệt về reward mà các rollout bộc lộ. Vì vậy, các phép biến đổi biểu diễn ảnh và các phép biến đổi phục vụ suy luận có thể được thúc đẩy thích nghi theo những hướng khác nhau.

**Giả thuyết trung tâm là: sự thích nghi không đồng đều này có thể làm biến dạng những quan hệ ảnh–ngôn ngữ cần cho task cũ, qua đó gây quên.** Một đặc trưng thị giác có thể vẫn tồn tại, nhưng cách nó liên hệ với trạng thái suy luận đã thay đổi. Ngược lại, cả hai phía có thể cùng thay đổi mà vẫn giữ được một quan hệ hữu ích. Điều cần quan sát vì thế là **drift của quan hệ giữa hai phía**, xét trên cùng đầu vào và cùng ngữ cảnh.

Từ giả thuyết này, chúng tôi đề xuất dùng drift quan hệ làm cơ sở điều khiển thích nghi. Trước hết, phương pháp đo cấu trúc tương tự giữa các trạng thái tại vị trí ảnh và các trạng thái dùng để dự đoán đáp án trong cùng không gian decoder. Tiếp theo, nó ước lượng mỗi tổ hợp cập nhật sẽ làm cấu trúc ấy thay đổi bao nhiêu, rồi lựa chọn các nhánh MLP phù hợp với task. Cuối cùng, cùng phép đo đó định hình hướng cập nhật và theo dõi mức thay đổi tích lũy. **Calibration thu các ước lượng; ticket xác định vùng học; optimizer sử dụng hình học của quan hệ cần giữ.**

Mạch lập luận của đề xuất là:

> **Chênh lệch bao phủ thông tin và giám sát → giả thuyết về thích nghi không đồng đều → drift của quan hệ ảnh–ngôn ngữ → lựa chọn và định hướng cập nhật dựa trên tác động lên quan hệ đó.**

Ba đóng góp dự kiến, tương ứng với ba mục Method, gồm:

1. **Một cách đo drift quan hệ để vận hành giả thuyết mất tương thích.** Xây phép đo có điều kiện theo ảnh, câu hỏi và ngữ cảnh sinh đáp án; dùng nó để nghiên cứu mối liên hệ giữa biến dạng quan hệ và forgetting.
2. **Lựa chọn vùng thích nghi theo tác động lên quan hệ đa phương thức.** Chọn các MLP channels trong ViT và LLM dựa trên lợi ích task và ảnh hưởng phối hợp của chúng lên quan hệ cần giữ.
3. **Định hướng và kiểm soát cập nhật từ cùng phép đo.** Đưa drift quan hệ về hình học tham số để tạo hướng học, kết hợp phản hồi về drift tích lũy trong quá trình training.

## 2. Related & Prior Work

### 2.1. Từ chênh lệch thông tin đến giả thuyết mất tương thích

**Information imbalance cung cấp điểm xuất phát cho giả thuyết về động lực alignment.** Schrodi và cộng sự điều khiển mức thông tin chung giữa ảnh và caption, qua đó nghiên cứu sự hình thành modality gap và object bias. Kết quả cho thấy cần phân biệt nội dung có trong ảnh với nội dung được văn bản bao phủ. [Two Effects, One Trigger](https://arxiv.org/abs/2404.07983)

Trong instruction tuning, Wu và cộng sự quan sát sự suy giảm độ phong phú hình học của biểu diễn thị giác và đề xuất MDGD để điều chỉnh gradient, kết hợp bảo toàn đặc trưng. Điều này bổ sung motivation cho việc quan sát biểu diễn trong quá trình thích nghi MLLM. [MDGD](https://aclanthology.org/2025.findings-emnlp.123/)

Proposal phát triển từ các kết quả trên một giả thuyết cụ thể cho continual reasoning: **task mới thay đổi phần nội dung được giám sát; sự thích nghi có thể làm lệch các quan hệ giữa bằng chứng ảnh và trạng thái ngôn ngữ từng phục vụ task cũ**. “Chênh lệch thông tin” ở đây nói về bao phủ nội dung và giám sát. Đại lượng được đưa vào thuật toán là drift của quan hệ quan sát được; việc xác lập liên hệ của nó với forgetting là câu hỏi thực nghiệm trung tâm.

### 2.2. Modality gap và bảo toàn quan hệ: các prior gần nhất

**MG-CLIP và FPCD là hai prior trực tiếp cho câu chuyện của đề xuất.** MG-CLIP phân tích biến đổi modality gap trong continual CLIP, sử dụng chiến lược bảo toàn gap và bù gap để cân bằng giữ kiến thức với thích nghi. FPCD kết hợp gradient projection theo thống kê lịch sử với distillation các quan hệ tương tự ảnh–text. Phân tích của FPCD phân biệt thay đổi gap có ích trên task đang học với drift trên các task khác. [MG-CLIP](https://arxiv.org/abs/2507.09118), [FPCD](https://arxiv.org/html/2507.19839v2)

Trong generative VLM, một câu hỏi được xử lý cùng nhiều image tokens và một chuỗi response. Quan hệ ảnh–ngôn ngữ vì thế có thể thay đổi theo câu hỏi và theo ngữ cảnh sinh. Hướng chúng tôi khảo sát là đưa quan hệ bên trong decoder này vào quyết định **chọn vùng và hướng cập nhật**. Việc chuyển từ CLIP sang decoder đòi hỏi xác định một quan sát phù hợp với kiến trúc và kiểm tra giá trị của nó trong continual reasoning.

Bảo toàn quan hệ cũng có nền tảng trong relational knowledge distillation: Park và cộng sự chuyển tri thức thông qua cấu trúc quan hệ giữa các biểu diễn. Ở bối cảnh continual multimodal learning, CMCDR dùng can thiệp modality để đo và giữ cấu trúc đóng góp vào dự đoán. [Relational Knowledge Distillation](https://arxiv.org/abs/1904.05068), [CMCDR](https://arxiv.org/html/2607.27260v2)

Các prior này xác định rõ vị trí đóng góp đang theo đuổi: **khai thác độ nhạy của quan hệ ảnh–ngôn ngữ đối với cập nhật để tổ chức không gian thích nghi**. Ma trận tương tự là công cụ đo; giá trị của đề xuất nằm ở việc phép đo đó có giúp chọn và huấn luyện một vùng phù hợp hơn trong continual reasoning hay không.

### 2.3. Ticket và hình học tối ưu: công cụ triển khai từ giả thuyết

**Ticket giúp giới hạn nơi được học khi tác động của cập nhật khác nhau giữa các vùng.** IAT sử dụng calibration và độ nhạy lịch sử để phân bổ các rows của adapter. Lottery Ticket Hypothesis cung cấp prior rộng hơn về subnetworks có khả năng học hiệu quả. Proposal sử dụng ticket như tập tham số được phép cập nhật trong một VLM pretrained vẫn chạy đầy đủ ở forward. [IAT — bản thảo nội bộ](/Users/nnminh322/Desktop/personal/IAT_CRG/_ARR_Oct_2026__Continual_learning_for_LLM_reasoning/sections/method.tex), [Lottery Ticket Hypothesis](https://arxiv.org/abs/1803.03635)

**Hình học tối ưu giúp phân biệt những hướng có chi phí bảo toàn khác nhau.** EWC và NCL dùng độ nhạy lịch sử để bảo vệ hoặc định hướng chuyển động tham số. CPO cung cấp đối chứng trực tiếp cho continual reasoning dưới RL bằng cumulative movement regularization. [EWC](https://arxiv.org/abs/1612.00796), [NCL](https://arxiv.org/abs/2106.08085), [CPO](https://arxiv.org/html/2607.04364v3)

Trong đề xuất, hình học được xây sau khi xác định quan hệ cần giữ: một hướng cập nhật đắt khi làm quan hệ ấy biến dạng mạnh. Jacobian của quan hệ cung cấp cầu nối sang không gian tham số. Đây là ứng dụng của pullback metric và Gauss–Newton; nó tạo cơ sở để chọn hướng mà không cần mặc định một optimizer cụ thể. [Martens, JMLR 2020](https://jmlr.org/papers/v21/17-678.html)

Vai trò các đối chứng được xác định như sau:

| Đối chứng | Vai trò trong nghiên cứu |
|---|---|
| **MG-CLIP / FPCD** | Prior gần nhất về modality gap; dùng để xác định khoảng trống và thiết kế đối chứng bảo toàn quan hệ phù hợp với decoder |
| **CPO trên MRCL** | Đối chứng chính về hiệu quả continual VLM reasoning dưới RL |
| **IAT thích nghi cho cùng pool channel** | Kiểm tra giá trị bổ sung của thông tin về drift quan hệ đối với lựa chọn vùng học |
| **Chỉ regularize cùng phép đo quan hệ** | Kiểm tra lợi ích của việc dùng quan hệ để chọn support và định hình hướng cập nhật |

Các phương pháp CLIP cần được chuyển thể và ghi rõ thay đổi khi đánh giá trên decoder; kết quả MRCL phải sử dụng cùng model, dữ liệu, reward và ngân sách training.

## 3. Method

**Mục tiêu là cho phép học quan hệ mới trong khi hạn chế làm biến dạng những quan hệ đã hình thành.** Method có ba bước: xác định và đo quan hệ ảnh–ngôn ngữ; dùng tác động lên quan hệ để chọn vùng học; dùng cùng đại lượng để định hướng và kiểm soát cập nhật. Bộ nhớ độ nhạy lịch sử hỗ trợ bảo toàn hành vi cũ khi chỉ có dữ liệu hiện tại.

Xét chuỗi task \(\mathcal D_1,\ldots,\mathcal D_T\), ranh giới task đã biết và không replay dữ liệu cũ. Model gồm ViT, projector/mergers và LLM; checkpoint đầu task là \(\bar\theta_t=\theta_{t-1}\). Objective học mới \(\mathcal L_t\) dùng GSPO theo protocol MRCL, với reward, rollout và reduction nhất quán trong calibration và training. Inference sử dụng một model duy nhất. Các gradient và bước cập nhật \(g,h,u,d_t\) được viết trên pool tọa độ \(\mathcal I\) ở §3.2; trong biểu thức \(\theta+u\), bước được nhúng vào model đầy đủ với các tọa độ ngoài pool bằng không.

### 3.1. Đo drift của quan hệ ảnh–ngôn ngữ

**Một phép đo alignment phải thể hiện quan hệ giữa hai phía.** Độ dịch chuyển riêng của image embeddings và text embeddings không cho biết quan hệ nào còn giữ được. Bản đề xuất dùng **cấu trúc tương tự giữa các vị trí ảnh và các vị trí dự đoán đáp án trong cùng không gian decoder** làm quan sát ứng viên cho giả thuyết mất tương thích.

**Chọn một không gian chung để so sánh những trạng thái thực sự xuất hiện trong VLM reasoning.** Lấy hidden states sau final normalization của decoder, trước output head. Với mỗi mẫu \(a\):

- \(X_a(\theta)\) chứa các trạng thái tại vị trí image tokens.
- \(Y_a(\theta)\) chứa các trạng thái tại vị trí dự đoán response tokens.

Hai tập có cùng chiều \(d\) và cùng phép biến đổi cuối decoder. \(Y_a\) là trạng thái ngôn ngữ đã được điều kiện hóa bởi ảnh và prefix; các ký hiệu này phân chia **vị trí token**, còn ViT/LLM phân chia **nhánh tham số**. Điểm đo cuối decoder cho phép ảnh hưởng của các MLP được train đi vào phép đo. Các trạng thái ảnh cuối decoder là điểm quan sát hình học phụ trợ; phép đo không đồng nhất chúng với keys/values mà attention phía đáp án đã đọc.

**Giữ ngữ cảnh cố định để quan hệ thay đổi do tham số, thay vì do model sinh một chuỗi khác.** Đầu task, lấy tập probe nhỏ \(\mathcal P_t\) từ training data hiện tại. Model tham chiếu sinh một response \(\bar y_a\) cho mỗi \((x_a,q_a)\). Mọi lần đo dùng teacher forcing trên cùng chuỗi \((x_a,q_a,\bar y_a)\). Các vị trí trong \(Y_a\) là vị trí dự đoán từng token đáp án, bao gồm token đầu tại vị trí cuối prompt và EOS nếu xuất hiện.

Nếu cần giới hạn chi phí, lấy đều một số vị trí ảnh và response theo thứ tự token, với số lượng tối đa chốt trước; giữ nguyên các chỉ số đó trong task. Masks, image preprocessing và chế độ deterministic cũng giữ nguyên. Gọi \(n_a^I,n_a^A\) là số vị trí được quan sát ở hai phía.

**Giữ cấu trúc từng cặp để tránh việc một trung bình che mất các biến dạng khác nhau.** Chuẩn hóa từng trạng thái bằng
\[
\nu(z)=\frac{z}{\sqrt{\|z\|_2^2+\delta^2}},\qquad \delta>0,
\]
và ký hiệu \(\widehat X_a,\widehat Y_a\) là các ma trận sau chuẩn hóa. Định nghĩa
\[
\boxed{
R_a(\theta)=\widehat X_a(\theta)\widehat Y_a(\theta)^\top,
\qquad
R_a\in\mathbb R^{n_a^I\times n_a^A}.
}
\tag{1}
\]
Mỗi phần tử biểu thị độ tương tự chuẩn hóa giữa một vị trí ảnh và một trạng thái dự đoán đáp án trong ngữ cảnh đã cố định. Ma trận giữ cả những quan hệ mạnh lẫn yếu. Nó là một **proxy hình học có điều kiện cho alignment**, cần được đánh giá bằng khả năng giải thích và hạn chế forgetting.

**Gap được điều khiển là độ biến dạng so với quan hệ tham chiếu.** Ghép các ma trận thành
\[
r_t(\theta)
=
\operatorname{concat}_{a\in\mathcal P_t}
\frac{\operatorname{vec}R_a(\theta)}
{\sqrt{|\mathcal P_t|\,n_a^I n_a^A}},
\qquad
G_t(\theta)
=
\frac12\|r_t(\theta)-r_t(\bar\theta_t)\|_2^2.
\tag{2}
\]
Chuẩn hóa cho mỗi prompt trọng số như nhau, dù số image tokens hoặc độ dài response khác nhau. \(G_t=0\) nghĩa là các quan hệ quan sát được trùng reference. Mục tiêu là cho phép một mức biến đổi quan hệ để học mới; model không bị yêu cầu làm mọi image–text pair giống nhau.

**Phép đo này gắn trực tiếp với giả thuyết về thay đổi tương đối.** Đặt \(\Delta\widehat X=\widehat X-\widehat{\bar X}\), \(\Delta\widehat Y=\widehat Y-\widehat{\bar Y}\). Khi đó
\[
\Delta R
=
\Delta\widehat X\,\widehat{\bar Y}^{\top}
+
\widehat{\bar X}\,\Delta\widehat Y^{\top}
+
\Delta\widehat X\,\Delta\widehat Y^{\top}.
\tag{3}
\]
Hai phía có thể bù hoặc khuếch đại tác động của nhau lên \(R\). Chẳng hạn, áp cùng một phép quay trực giao lên cả hai tập vector giữ nguyên ma trận tương tự. Đây là thuộc tính của quan hệ được đo. Với output head cố định, phép quay đó vẫn có thể đổi logits; phép đo tương tự chuẩn hóa cũng không bảo toàn norm của trạng thái.

Trong nghiên cứu này, “drift bất đồng bộ” được vận hành bằng **sự thay đổi tương đối làm biến dạng \(R\)**. Mối liên hệ giữa biến dạng đó và mất khả năng reasoning là giả thuyết cần kiểm tra. Phép đo chưa tự xác định lượng thông tin ngữ nghĩa hoặc toàn bộ ảnh hưởng nhân quả của ảnh.

**Bộ nhớ lịch sử bổ sung phạm vi mà probe task hiện tại không quan sát được.** Giữ một vector độ nhạy policy \(\Omega_t\) theo tọa độ tham số. Sau task \(k\), thu các mẫu hiện tại và response on-policy để tính
\[
\widehat F_{k,ii}
=
\frac1{m_k}\sum_a
\left[
\frac{\partial}{\partial\theta_i}
\log\pi_{\theta_k}(y_a\mid x_a,q_a)
\right]^2,
\qquad
\Omega_{t,i}=\frac1{t-1}\sum_{k<t}\widehat F_{k,ii},
\tag{4}
\]
với \(\Omega_1=0\). Score dùng log-probability toàn response, không nhân advantage; sampling và scoring dùng cùng temperature, token support và stopping rule. Thu trên toàn pool MLP của §3.2, kể cả channel chưa được chọn ở task đó. Chỉ giữ trung bình tích lũy qua task, rồi giải phóng dữ liệu dùng để tính.

Gọi \(d_t=\theta_{\mathcal I}-\bar\theta_{t,\mathcal I}\), trong đó \(\mathcal I\) là pool tọa độ MLP. Năng lượng bảo toàn là
\[
V_t(\theta)
=
\underbrace{\frac12d_t^\top D_{\Omega_t}d_t}_{\text{độ nhạy hành vi lịch sử}}
+
\underbrace{\lambda_R G_t(\theta)}_{\text{drift quan hệ ảnh–ngôn ngữ}},
\qquad
D_{\Omega_t}=\operatorname{diag}(\Omega_t),\quad\lambda_R>0.
\tag{5}
\]
Hai thành phần có phạm vi rõ ràng: \(\Omega_t\) lưu độ nhạy của hành vi từng học; \(G_t\) quan sát quan hệ hiện tại so với checkpoint đầu task. Thống kê lịch sử được dùng như xấp xỉ cục bộ quanh checkpoint mới nhất. Reference, probes và định nghĩa \(V_t\) cố định trong task.

### 3.2. Chọn vùng cập nhật theo tác động lên quan hệ

**Một con số gap của toàn model chưa cho biết nên train ở đâu.** Để đưa phép đo vào lựa chọn, ta cần biết những hướng cập nhật nào cải thiện task và những hướng nào làm \(R\) biến dạng. Bước này chuyển từ quan sát alignment sang quyết định can thiệp vào mạng.

**MLP channel là đơn vị can thiệp có cả phần tạo đặc trưng và phần ghi đóng góp.** Trong ViT,
\[
f_j(h)=v_j\phi(a_j^\top h+b_j),
\]
nên một nhóm \(\mathcal G_j\) gồm input row \(a_j\), bias \(b_j\) và output column \(v_j\). Với gated MLP của LLM,
\[
f_j(h)=v_j\operatorname{SiLU}(a_j^\top h)(b_j^\top h),
\]
nhóm gồm gate row, up row và down column tương ứng, cùng bias theo channel nếu kiến trúc có. Chọn cả nhánh cho phép sửa điều kiện kích hoạt lẫn cách đặc trưng đóng góp vào residual stream.

Pool \(\mathcal I\) chứa các nhóm không giao nhau trong MLP blocks của ViT và LLM. Attention, patch embedding, projector/mergers, norms, embeddings và output head giữ nguyên trọng số; chúng tiếp tục tham gia forward, kể cả các đường DeepStack. Cập nhật MLP vẫn có thể làm đầu vào của các phần này thay đổi, nên tác động được đo trong model đầy đủ.

Đặt \(c_j=|\mathcal G_j|\). Ticket \(\mathcal S_t\) được chọn dưới ngân sách
\[
\sum_{j\in\mathcal S_t}c_j\le K_t.
\tag{6}
\]
Ngân sách tính theo số tham số và dùng chung cho cả hai phía. Việc phân bổ vào ViT, LLM và các layer bên trong là kết quả của lựa chọn.

**Hình học cần xuất phát từ chính quan hệ đã định nghĩa ở §3.1.** Gọi \(J_t(\theta)=\partial r_t(\theta)/\partial\theta_{\mathcal I}\). Một bước nhỏ \(u\) làm quan hệ thay đổi xấp xỉ \(J_tu\); vì thế
\[
\boxed{
M_t(\theta)=D_{\Omega_t}+\lambda_RJ_t(\theta)^\top J_t(\theta).
}
\tag{7}
\]
Tại reference, \(V_t(\bar\theta_t+u)=\tfrac12u^\top M_t(\bar\theta_t)u+o(\|u\|^2)\). Ở trạng thái khác, (7) là xấp xỉ Gauss–Newton của cùng năng lượng. Đây là hình học của **tác động lên quan hệ cùng độ nhạy lịch sử**, được suy ra sau khi chọn đối tượng bảo toàn.

**Quan hệ phải được đánh giá dưới tác động chung của các thành phần được cập nhật.** Với \(J_t=[J_V\ J_L]\),
\[
\|J_tu\|_2^2
=
\|J_Vu_V\|_2^2+\|J_Lu_L\|_2^2
+2\langle J_Vu_V,J_Lu_L\rangle.
\tag{8}
\]
Số hạng chéo cho phép xét việc cập nhật ở ViT và LLM phối hợp giữ \(R\), dù mỗi thay đổi riêng gây drift. Cùng lập luận áp dụng cho các channel bên trong một module. Tương tác này được ước lượng trên probes hiện tại; phần lịch sử giữ dạng đường chéo.

**Chọn ticket bằng lợi ích task và chi phí biến dạng quan hệ của cả nhóm.** Calibration giữ model tại \(\bar\theta_t\), thu gradient theo prompt group để ước lượng \(\hat g_t\). Đặt \(D_{t,0}\) là ma trận đường chéo dương với mỗi phần tử bằng căn second moment gradient cộng floor \(\delta_D>0\). \(D\) chuẩn hóa bước theo tọa độ; \(M\) đo chi phí bảo toàn.

Giải gần đúng bài toán
\[
\begin{aligned}
\min_u\quad Q_{t,0}(u)
&=
\hat g_t^\top u
+\frac1{2\eta_0}u^\top D_{t,0}u
+\frac\lambda2u^\top M_t(\bar\theta_t)u,\\
\text{s.t.}\quad
&\sum_{j:\,u_{\mathcal G_j}\ne0}c_j\le K_t,
\qquad \eta_0,\lambda>0.
\end{aligned}
\tag{9}
\]
Số hạng đầu ưu tiên cải thiện task; số hạng thứ hai giữ bước cục bộ; số hạng cuối đánh giá lịch sử và drift quan hệ. Một channel có thể đáng được chọn vì giúp giảm tác động của channel khác lên alignment. Việc xét này xuất phát từ mục tiêu chung, thay cho một thứ hạng độc lập chỉ theo gradient lớn.

**Calibration là cách thu ước lượng cho bài toán chọn vùng.** Từ các rollout của current task, thu \(\hat g_t=m^{-1}\sum_a g^{(a)}\) và \([D_{t,0}]_{ii}=\sqrt{m^{-1}\sum_a(g_i^{(a)})^2}+\delta_D\). Mỗi prompt group là một đơn vị thống kê. Jacobian được tính trên probes cố định; không cần dựng một bộ dữ liệu ngữ nghĩa hoặc đo lượng tri thức cho từng neuron.

**Một solver chung đủ triển khai lựa chọn và hướng cập nhật.** Viết \(A=D/\eta+\lambda M\), \(Q(u)=b^\top u+\tfrac12u^\top Au\). Bắt đầu \(u^{(0)}=0\) và lặp hữu hạn:
\[
w^{(k)}=u^{(k)}-\tau_kD^{-1}(b+Au^{(k)}),
\qquad
u^{(k+1)}=\Pi(w^{(k)}).
\tag{10}
\]
Khi chọn ticket, \(b=\hat g_t\), và \(\Pi\) giữ các nhóm theo tỷ lệ
\(w_{\mathcal G_j}^\top D_{\mathcal G_j}w_{\mathcal G_j}/c_j\), lần lượt lấy nhóm còn vừa ngân sách. Đây là phép chiếu nhóm xấp xỉ trong chuẩn \(D\). Các vòng sau đã nhận thông tin tương tác qua \(Mu^{(k)}\).

Mỗi vòng bắt đầu \(\tau_k=\eta\), giảm một nửa nếu ứng viên không giảm \(Q\), dừng khi hết số lần thử. Giữ nghiệm khả thi tốt nhất, kể cả \(u=0\). Ngân sách selection dành ít nhất hai vòng: từ \(u^{(0)}=0\), vòng đầu tạo support khởi đầu từ gradient chuẩn hóa, còn các vòng sau mới điều chỉnh support qua \(Mu^{(k)}\). Ghi nhận số vòng được chấp nhận thực tế; trường hợp dừng sau vòng đầu được báo cáo riêng như fallback chưa tinh chỉnh support theo quan hệ. Số vòng tối đa và số lần thử được giới hạn trước; bài toán tổ hợp được giải gần đúng. Ticket là support của nghiệm cuối, giữ cố định trong task; bước calibration không được áp vào model. Nếu ticket rỗng, model giữ checkpoint hiện tại. Task sau có thể chọn lại các channel đã dùng.

Phép nhân cần cho solver là
\[
Mv=D_{\Omega_t}v+\lambda_RJ_t^\top(J_tv).
\tag{11}
\]
JVP và VJP cho phép tính biểu thức này mà không lập Jacobian hay Hessian đầy đủ. Bởi vậy, giữ tương tác không đòi hỏi thử từng channel riêng rẽ, dù vẫn phát sinh chi phí tính đạo hàm trên probes.

### 3.3. Định hướng và kiểm soát cập nhật theo drift quan hệ

**Trong ticket đã chọn, các hướng vẫn khác nhau về tác động lên alignment.** Phương pháp tiếp tục dùng metric (7) để tìm hướng học. Đồng thời, drift đã tích lũy phải tác động trở lại hướng đi; nếu chỉ chấm độ nhạy của bước mới, optimizer có thể tiếp tục đẩy model ra xa quan hệ tham chiếu.

Tại bước \(n\), đặt
\[
h_{t,n}
=
\nabla_{\theta_{\mathcal I}}V_t(\theta_{t,n})
=
D_{\Omega_t}d_{t,n}
+\lambda_RJ_{t,n}^\top
\bigl[r_t(\theta_{t,n})-r_t(\bar\theta_t)\bigr].
\tag{12}
\]
Với \(g_{t,n}\) là gradient RL và \(P_{\mathcal S_t}\) nhúng tọa độ ticket vào pool, bước lý tưởng của bài toán cục bộ là
\[
u_{t,n}
=
-P_{\mathcal S_t}
\left(D_{\mathcal S_t,n}/\eta_n+\lambda M_{\mathcal S_t,n}\right)^{-1}
P_{\mathcal S_t}^\top(g_{t,n}+\lambda h_{t,n}),
\quad
M_{\mathcal S_t,n}=P_{\mathcal S_t}^\top M_{t,n}P_{\mathcal S_t}.
\tag{13}
\]
Metric điều chỉnh hướng tương đối giữa các tọa độ; \(h\) đưa phản hồi về drift đã có vào bước. Tại đầu task, \(h=0\), nên lựa chọn (9) và cập nhật (13) là hai trường hợp của cùng bài toán, khác nhau ở ràng buộc support.

Triển khai dùng lại solver (10) với \(b=g_{t,n}+\lambda h_{t,n}\), còn \(\Pi\) chỉ mask theo ticket cố định. Không lập nghịch đảo. \(D_{t,n}\) dùng RMS gradient: khởi tạo từ second moment calibration, tính trạng thái ứng viên \(v^+=\beta v+(1-\beta)g_{t,n}^2\), rồi \(D_{t,n}=\operatorname{diag}(\sqrt{v^+}+\delta_D)\), \(0\le\beta<1\). Mọi đại lượng cố định trong một lần giải; learning rate bằng không thì bỏ qua lần giải đó.

**Kiểm tra drift tích lũy để giới hạn thay đổi thực tế sau nhiều bước.** Metric được cập nhật theo trạng thái model; reference và hàm \(V_t\) vẫn cố định suốt task. Sau khi solver đề xuất \(u_{t,n}\), chọn
\[
\alpha_{t,n}
=
\max\left\{
\alpha\in\{1,\gamma,\ldots,\gamma^{L_{\mathrm{bt}}},0\}:
V_t(\theta_{t,n}+\alpha u_{t,n})\le\varepsilon_t
\right\},
\qquad
\theta_{t,n+1}=\theta_{t,n}+\alpha_{t,n}u_{t,n},
\tag{14}
\]
với \(0<\gamma<1\), \(\varepsilon_t>0\). Mỗi ứng viên xuất phát từ cùng trạng thái hiện tại và được đánh giá trên toàn tập probe cố định. Nếu số hạng lịch sử đã vượt ngân sách thì loại sớm trước khi chạy forward. Chỉ commit tham số và \(v^+\) khi một bước dương được nhận; \(\alpha=0\) giữ nguyên cả hai. Lịch minibatch và learning rate tiến theo số lần thử của protocol.

Cơ chế này điều tiết mức thay đổi alignment được chấp nhận khi model học task mới. \(\lambda_R\) cân quan hệ với ký ức lịch sử; \(\lambda\) cân bảo toàn với objective trong hướng đi; \(\varepsilon_t\) giới hạn năng lượng tích lũy. Các hệ số, ngân sách tham số và chi phí solver được chốt bằng development protocol, trước khi đánh giá test.

**Quy trình hoàn chỉnh giữ cùng một đối tượng trung tâm.** Đầu task, cache quan hệ tham chiếu \(R_a\), thu calibration và chọn ticket. Trong task, tạo hướng từ độ nhạy của quan hệ, rồi kiểm tra \(V_t\) trước khi nhận bước. Cuối task, cập nhật thống kê lịch sử và giải phóng probes cùng trajectories. Các tọa độ ngoài ticket giữ nguyên; mọi thay đổi tham số được đưa vào bước ứng viên trước khi kiểm tra ngân sách.

Chi phí bổ sung nằm ở các JVP/VJP và các forward kiểm tra ứng viên. Số vòng solver, số lần backtracking và kích thước probe cần được báo cáo cùng wall-clock. Bộ nhớ lịch sử là một vector theo pool; cache quan hệ có kích thước \(\sum_a n_a^I n_a^A\) và không tích lũy qua task. Việc train ít tham số không tự làm các lần tính đạo hàm qua toàn model trở nên rẻ.

**Đánh giá phải trả lời trực tiếp giả thuyết và giá trị của cơ chế.** Kế hoạch dùng MRCL với CPO làm đối chứng hiệu quả chính, cùng các đối chiếu tập trung:

- **Quan hệ có giá trị gì?** So bảo toàn \(R\) với bảo toàn riêng hai tập trạng thái, ở mức học task mới tương đương; đo forgetting và drift trên cùng checkpoint.
- **Quan hệ có giúp chọn vùng không?** Giữ cùng pool và ngân sách, so selector có \(J_R\) với selector chỉ dùng lợi ích task và độ nhạy lịch sử.
- **Hình học có giúp học không?** Giữ cùng ticket và mục tiêu bảo toàn, so bước hình học với optimizer chuẩn; báo cáo cả chất lượng lẫn chi phí tính toán.

Dùng một tập validation nhỏ của các task để phân tích checkpoint ngoài training; tập này không tham gia gradient, selection hay controller. Các log cần có gồm drift quan hệ, drift riêng từng phía, hiệu suất task, phân bố ticket và mức thu nhỏ bước. Đối chiếu bảo toàn quan hệ là một can thiệp vào cơ chế được giả thuyết; tương quan drift–accuracy riêng lẻ được dùng như chẩn đoán. Kết quả sẽ quyết định mức độ hỗ trợ cho câu chuyện về mất tương thích, còn các phép đo thông tin và nghiên cứu nhân quả rộng hơn nằm ngoài bản method đầu tiên.
