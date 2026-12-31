# Proposal: Chọn vùng thích nghi và kiểm soát drift chức năng cho Continual VLM Reasoning

21/10/2026 · Đề xuất nghiên cứu.

## 1. Introduction

**Continual VLM reasoning** là bài toán huấn luyện một vision–language model liên tiếp trên các nhiệm vụ suy luận dựa vào hình ảnh và ngôn ngữ, đồng thời duy trì khả năng giải những nhiệm vụ đã học. Trong thiết lập không replay, model chỉ được truy cập dữ liệu của task hiện tại, khiến việc bảo toàn kiến thức cũ trở nên khó khăn. Thách thức trung tâm là **catastrophic forgetting**: quá trình học task mới làm suy giảm hiệu suất trên các task trước. Phương pháp học vì thế phải cân bằng khả năng tiếp thu nhiệm vụ mới với việc giữ những năng lực nhận thức và suy luận đã tích lũy.

Để giảm quên, một hướng nghiên cứu hạn chế thay đổi các tham số quan trọng. Kirkpatrick và cộng sự đề xuất EWC, dùng độ nhạy Fisher để bảo vệ tham số. Trong continual reasoning dưới RL, Luo và cộng sự đề xuất CPO, dùng lịch sử dịch chuyển tham số để xác định vùng cần regularization. Tuy nhiên, các chi phí theo từng tham số này không trực tiếp đánh giá việc vision encoder và LLM cùng thay đổi, bù trừ hoặc khuếch đại ảnh hưởng tại đầu ra. [EWC](https://arxiv.org/abs/1612.00796), [CPO](https://arxiv.org/html/2607.04364v3)

Từ góc độ đa phương thức, Wu và cộng sự đề xuất MDGD để giảm visual forgetting trong instruction tuning bằng feature alignment và điều chỉnh gradient; MDGD-GM bổ sung gradient masking. Hướng này tập trung bảo toàn biểu diễn thị giác khi thích nghi. Với continual reasoning dưới RL, cần thêm cơ chế kiểm soát ảnh hưởng tích lũy của cập nhật trong từng task. [MDGD](https://aclanthology.org/2025.findings-emnlp.123/)

Một hướng khác lựa chọn tập con tham số để học task mới. IAT sử dụng calibration để đo tín hiệu thích nghi, kết hợp độ nhạy lịch sử để chọn các rows của LoRA. Cách tiếp cận này đưa ra quyết định cập nhật theo nhu cầu task. Tuy nhiên, khi chuyển sang thích nghi trực tiếp ViT và LLM, việc giữ nguyên những tham số ngoài ticket vẫn cho phép chức năng của chúng thay đổi do đầu vào từ các thành phần phía trước đã đổi. Vì vậy, cần kết hợp lựa chọn nơi học với đánh giá ảnh hưởng của cập nhật trong toàn đường xử lý đa phương thức. [IAT — bản thảo nội bộ](/Users/nnminh322/Desktop/personal/IAT_CRG/_ARR_Oct_2026__Continual_learning_for_LLM_reasoning/sections/method.tex)

Vấn đề này đặc biệt quan trọng khi **nội dung thị giác sẵn có rộng hơn phần được task hiện tại sử dụng và giám sát**. Chẳng hạn, một câu hỏi về số lượng chỉ khai thác một phần thông tin trong ảnh; task khác có thể yêu cầu đọc chữ hoặc hiểu quan hệ không gian. Nhu cầu học vì thế có thể nằm ở việc hình thành đặc trưng thị giác, hoặc ở cách LLM sử dụng những đặc trưng đã có. Một cơ chế thích nghi phù hợp cần lựa chọn được các phép biến đổi hữu ích cho task mới, đồng thời kiểm soát tác động của chúng lên chức năng cần giữ.

**Chúng tôi đề xuất lựa chọn MLP-channel tickets theo task kết hợp với kiểm soát drift chức năng.** Mỗi channel gồm phần tạo kích hoạt và phần ghi đóng góp ra residual stream, tạo một đơn vị lựa chọn chung cho ViT và LLM. Trước mỗi task, calibration đánh giá lợi ích cập nhật và chi phí lịch sử của các channel, rồi chọn ticket dưới một ngân sách tham số chung. Cách phân bổ này cho phép các task dành lượng cập nhật khác nhau cho vision và LLM.

Trong quá trình học, phương pháp đánh giá tác động chung của ticket bằng một thước đo kết hợp độ nhạy lịch sử và độ lệch tại đầu ra decoder. Thước đo này xác định hình học bảo toàn: những thay đổi gây ảnh hưởng chức năng lớn chịu chi phí cao hơn, còn các thay đổi phối hợp được đánh giá qua tác động tổng. Một controller dùng hình học đó để điều chỉnh độ dài bước optimizer, giữ drift tích lũy trong ngân sách cho phép. Nhờ vậy, quyết định nơi được học ở đầu task được nối với việc kiểm soát model thực sự thay đổi thế nào trong training.

Các đóng góp chính của đề xuất gồm:

1. **Lựa chọn channel theo nhu cầu task:** phân bổ cập nhật giữa ViT và LLM bằng calibration về lợi ích thích nghi và độ nhạy lịch sử.
2. **Đánh giá drift chức năng chung:** kết hợp ký ức về hành vi cũ với quan sát ở đầu ra decoder để xét ảnh hưởng phối hợp của các thành phần được cập nhật.
3. **Kiểm soát cập nhật tích lũy trên ticket:** điều chỉnh bước optimizer theo ngân sách bảo toàn, hướng tới cân bằng học mới–giữ cũ trong continual VLM reasoning.

## 2. Related & Prior Work

### 2.1. Thông tin và giám sát trong thích nghi đa phương thức

**Các nghiên cứu về bất đối xứng thông tin chỉ ra rằng phần nội dung được giám sát ảnh hưởng đến cách VLM tổ chức biểu diễn.** Schrodi và cộng sự nghiên cứu modality gap và object bias trong contrastive VLM. Bằng cách điều chỉnh thông tin được chia sẻ giữa ảnh và caption, họ xác định information imbalance là một nguyên nhân của hai hiện tượng này. Kết quả đặt ra nhu cầu phân biệt nội dung có trong ảnh với nội dung được văn bản giám sát. [Two Effects, One Trigger](https://arxiv.org/abs/2404.07983)

Trong multimodal instruction tuning, Wu và cộng sự phân tích sự suy giảm effective rank tại các vị trí image tokens ở hidden layer cuối của decoder. MDGD kết hợp feature alignment với điều chỉnh gradient để bảo toàn biểu diễn thị giác; MDGD-GM bổ sung gradient masking. Hướng này cung cấp cơ sở cho việc xét retention ngay trong quá trình thích nghi, đồng thời đặt trọng tâm vào chức năng thị giác đi qua decoder. [MDGD](https://aclanthology.org/2025.findings-emnlp.123/)

QDC nghiên cứu một khía cạnh bổ sung trong continual text retrieval: query và document embeddings drift không đều, làm giảm độ tương thích khi truy hồi. Phương pháp kết hợp distillation với ánh xạ query mới về không gian embedding cũ. Kết quả này cho thấy cần xét quan hệ giữa các biểu diễn cùng phục vụ một chức năng, thay vì chỉ đo từng biểu diễn riêng rẽ. [Query Drift Compensation](https://arxiv.org/abs/2506.00037)

Từ các hướng trên, chúng tôi tập trung vào hai quyết định trong continual VLM reasoning: **chọn những phép biến đổi cần thích nghi với task mới và kiểm soát tác động của chúng lên chức năng ảnh–ngôn ngữ chung**. Quyết định thứ nhất cần tín hiệu học theo task; quyết định thứ hai cần cả ký ức về hành vi cũ lẫn quan sát về model đang thay đổi.

### 2.2. Ticket selection và đơn vị thích nghi có cấu trúc

**Lựa chọn mạng con cho phép tập trung việc học vào một phần tham số.** Frankle và Carbin đưa ra Lottery Ticket Hypothesis từ kết quả về các subnetworks cùng initialization có thể được huấn luyện độc lập đạt hiệu quả tương đương mạng lớn trong các thiết lập được xét. Trong proposal này, ticket là tập nhóm tham số được phép cập nhật khi toàn bộ VLM pretrained vẫn tham gia forward. [Frankle và Carbin, ICLR 2019](https://arxiv.org/abs/1803.03635)

IAT là prior trực tiếp cho lựa chọn ticket theo task: calibration đo tín hiệu học hiện tại, còn độ nhạy lịch sử đánh giá chi phí của chuyển động dự kiến. Trong bản thảo IAT của tác giả, đơn vị cấp phát là row của nhân LoRA được train với projection cố định. Proposal kế thừa nguyên lý lợi ích–chi phí và chuyển sang **channel phi tuyến đã pretrained** trong ViT và LLM. Các channel được chọn lại ở mỗi task, cho phép tái sử dụng dưới một ngân sách bảo toàn chức năng. [Method của IAT — bản thảo nội bộ](/Users/nnminh322/Desktop/personal/IAT_CRG/_ARR_Oct_2026__Continual_learning_for_LLM_reasoning/sections/method.tex)

**Đơn vị lựa chọn quyết định khả năng can thiệp của ticket.** Một hidden channel của MLP bao gồm phần tạo kích hoạt và vector ghi đóng góp vào residual stream. Gandelsman và cộng sự cho thấy neuron trong CLIP có ảnh hưởng chọn lọc theo ngữ cảnh ảnh, có tính đa nghĩa và có thể tác động qua các attention heads phía sau. Quan sát này thúc đẩy việc xét đóng góp chức năng của cả nhánh tính toán khi chọn nơi cập nhật. [Interpreting the Second-Order Effects of Neurons in CLIP](https://arxiv.org/abs/2406.04341)

Với cùng loại đơn vị ở ViT và LLM, calibration có thể phân bổ ngân sách giữa các vị trí mà task cần thích nghi. Việc cập nhật cả phần tạo kích hoạt lẫn phần ghi đầu ra cho phép sửa đặc trưng và cách đặc trưng đóng góp. Bước tiếp theo là kiểm soát tác động của những thay đổi ấy trong model đầy đủ, nơi đầu vào của các phần bị khóa vẫn có thể thay đổi.

### 2.3. Từ độ nhạy lịch sử đến kiểm soát cập nhật theo hình học chức năng

**Bảo toàn theo độ nhạy lịch sử giúp phân biệt những chuyển động có chi phí khác nhau đối với kiến thức cũ.** Kirkpatrick và cộng sự sử dụng Fisher trong EWC để hạn chế thay đổi các tham số quan trọng. [EWC](https://arxiv.org/abs/1612.00796)

Trong continual reasoning dưới RL, Luo và cộng sự xây dựng CPO từ mục tiêu giữ hành vi trên phân phối task cũ. CPO dùng parameter movement làm proxy cho độ nhạy và áp dụng cumulative masked movement regularization. Cơ chế này cung cấp một phương án không replay để bảo vệ lịch sử; chi phí được áp trên chuyển động tham số, còn proposal xét thêm thay đổi chức năng chung khi quyết định chấp nhận bước. [CPO/MRCL](https://arxiv.org/html/2607.04364v3)

Fisher và Gauss–Newton cung cấp cầu nối từ thay đổi chức năng sang hình học tham số. Policy Fisher mô tả curvature cục bộ của KL tại điểm tham chiếu; pullback metric đưa một khoảng cách ở đầu ra về không gian tham số. NCL kết hợp regularization lịch sử với điều hướng tối ưu bằng độ nhạy đã lưu. Những kết quả này tạo nền tảng cho việc dùng chi phí chức năng để định hướng hoặc giới hạn cập nhật. [Martens, JMLR 2020](https://jmlr.org/papers/v21/17-678.html), [Natural Continual Learning](https://arxiv.org/abs/2106.08085)

Geometric optimizers cung cấp cách lựa chọn hình dạng bước đi. Muon có diễn giải thông qua trust region theo spectral norm, còn FISMO đưa Fisher có cấu trúc vào optimizer. Trong thiết kế đang xét, hình học bảo toàn xác định chi phí của thay đổi đối với chức năng cần giữ; optimizer sinh hướng để học task mới. Hai vai trò được nối bằng một phép kiểm tra cập nhật thực tế trên support đã chọn. [Phân tích hình học của gradient orthogonalization](https://arxiv.org/abs/2503.12645), [FISMO](https://arxiv.org/abs/2601.21750)

Phiên bản trong proposal dùng AdamW sinh hướng và dùng metric chức năng để điều chỉnh độ dài bước. Cấu trúc này cũng cho phép khảo sát optimizer sinh hướng khác, với calibration được tính theo đúng bước mà optimizer đó tạo ra.

### 2.4. Khoảng trống nghiên cứu: nối lựa chọn vùng thích nghi với kiểm soát drift chung

**Chọn nơi được học và giữ chức năng trong khi học là hai quyết định cần được phối hợp.** IAT cung cấp nguyên lý chọn support theo task; các hướng bảo toàn biểu diễn và độ nhạy lịch sử cung cấp cách đánh giá tác động của thay đổi. Khi áp dụng vào VLM, một cập nhật ở vision còn ảnh hưởng đến cách LLM nhận và sử dụng bằng chứng, còn cập nhật ở LLM có thể thay đổi cách đọc những đặc trưng thị giác đang có.

Do đó, bài toán chúng tôi đặt ra là lựa chọn các channel phù hợp với task, rồi kiểm soát **tác động chung của cập nhật trên những channel ấy trong suốt quá trình training**. Bộ nhớ lịch sử cung cấp thông tin về hành vi đã học; probes hiện tại quan sát đường xử lý đa phương thức đang thay đổi. Việc kết hợp hai nguồn này cho phép chuyển từ quyết định cấp quyền cập nhật ở đầu task sang kiểm soát drift tích lũy theo bước optimizer thực tế.

## 3. Method

### 3.1. Nguyên lý và thiết lập: chọn nơi thay đổi, rồi kiểm soát thay đổi thực tế

**Phương pháp tách một quyết định trước khi học khỏi một quyết định được kiểm tra suốt quá trình học.** Trước task, calibration chọn các channel có cơ hội cải thiện objective hiện tại với chi phí lịch sử chấp nhận được. Trong task, controller xét bước optimizer thực tế trên toàn ticket. Sự tách biệt này cho phép selector dùng proxy rẻ, trong khi cập nhật vẫn chịu một phép kiểm tra chức năng chung.

Xét chuỗi task \(\mathcal D_1,\ldots,\mathcal D_T\) với ranh giới đã biết. Ở task \(t\), model chỉ truy cập dữ liệu training hiện tại; dữ liệu và trajectories của task trước không được replay. Gọi
\[
\bar\theta_t=\theta_{t-1}
\]
là checkpoint đầu task, và \(\theta_{t,n}\) là tham số sau \(n\) lần xét cập nhật trong task. Model có vision encoder \(\theta_V\), projector/mergers \(\theta_P\) và LLM \(\theta_L\). Inference dùng một model duy nhất, không cần task identifier.

Loss học mới \(\mathcal L_{\mathrm{RL},t}\) dùng GSPO theo protocol được chọn, với cùng reward, cách tạo rollout và quy tắc reduction trong calibration lẫn training. Các thành phần KL/entropy nếu có được giữ nhất quán với protocol, không được ngầm tính thành bằng chứng về tín hiệu reward. Phương pháp không thêm retention loss vào objective này; retention đi vào lựa chọn ticket và điều kiện chấp nhận cập nhật.

Hai giới hạn phục vụ hai mục tiêu khác nhau:

- \(K_t\) giới hạn **số tham số được phép cập nhật** trong task.
- \(\varepsilon_t>0\) giới hạn **năng lượng drift chức năng tích lũy** so với đầu task.

Cả hai được chốt trước training bằng protocol phát triển, không tăng sau khi thấy kết quả test hoặc khi controller gặp một bước không khả thi. Ticket được chọn một lần mỗi task và có thể chồng lấp với ticket của các task trước.

### 3.2. Đơn vị cập nhật: một nhánh MLP hoàn chỉnh

**Đơn vị lựa chọn phải đủ nhỏ để phân bổ thích nghi, nhưng vẫn tương ứng một phép biến đổi có thể giải thích.** Một row riêng lẻ chỉ mô tả một phía của phép tính MLP. Ghép phần tạo kích hoạt với phần ghi đầu ra cho phép một channel thay đổi cả đặc trưng nó phản ứng với lẫn tác động của đặc trưng đó lên model.

Với ViT MLP thông thường, đóng góp của channel \(j\) tại một layer là
\[
f_j(h)=v_j\,\phi(a_j^\top h+\beta_j).
\]
Nhóm tham số \(\mathcal G_j\) gồm row \(j\) của ma trận input projection, bias tương ứng và column \(j\) của output projection. Với gated MLP trong LLM,
\[
f_j(h)
=v_j\,\operatorname{SiLU}(a_j^\top h)\,(u_j^\top h),
\]
nên \(\mathcal G_j\) gồm gate row, up row và down column tương ứng, cùng bias theo channel nếu kiến trúc có chúng. Bias đầu ra dùng chung không thuộc một channel riêng.

Gọi \(\mathcal G\) là tập chỉ số channel thuộc MLP blocks của ViT và LLM, \(\mathcal G_j\) là tập tọa độ tham số của channel \(j\), và \(\mathcal I=\bigcup_{j\in\mathcal G}\mathcal G_j\) là pool tọa độ được xét. Các nhóm này không giao nhau; \(c_j=|\mathcal G_j|\) là số tham số của channel. Ticket \(\mathcal S_t\subseteq\mathcal G\) phải thỏa
\[
\sum_{j\in\mathcal S_t}c_j\le K_t.
\tag{1}
\]
Đếm theo tham số tránh coi một channel ViT và một channel gated LLM có cùng chi phí. Không áp quota bằng nhau cho từng tensor hoặc modality; phần ngân sách thực sự đi vào đâu được quyết định bởi calibration.

Ở phiên bản này, patch embedding, attention weights, projector/mergers, normalization, token embeddings và output head được giữ cố định. Trong Qwen3-VL, MLP ở vision dùng hai linear projections, còn LLM dùng gated MLP; các merger và đường DeepStack vẫn tham gia forward để phép đo chức năng quan sát được ảnh hưởng truyền qua chúng. [Hiện thực Qwen3-VL trong Transformers](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py)

Restriction này giới hạn **tham số được sửa trực tiếp**, không giữ nguyên attention maps hoặc activations của các channel bị khóa. Nó cũng không bảo đảm MLP-only đủ cho mọi task; đó là phạm vi thích nghi mà proposal sẽ kiểm chứng.

### 3.3. Calibration: tìm hướng cập nhật có ích trước khi chọn ticket

**Một channel có gradient lớn chưa chắc tạo ra một cập nhật hữu ích hoặc ổn định.** Độ lớn bước còn phụ thuộc optimizer, và hướng đo trên một nhóm prompt có thể không được nhóm prompt khác hỗ trợ. Vì vậy, calibration đánh giá một bước cập nhật ảo bằng tín hiệu độc lập trong cùng task, thay vì xếp hạng raw gradient norm.

Tại \(\bar\theta_t\), lấy ngẫu nhiên các prompt training hiện tại, sinh \(G\) responses cho mỗi prompt và tính reward theo verifier. Mọi response cùng prompt được giữ trong cùng một group. Chia các prompt thành hai tập không giao nhau \(A\) và \(B\): \(A\) tạo hướng cập nhật ảo, còn \(B\) đánh giá lợi ích cục bộ của hướng đó. Calibration không thay đổi model và không sử dụng dữ liệu test hoặc task cũ.

Gọi \(\ell_t^{(m)}\) là loss RL của group \(m\), với trọng số group và reduction giống quy ước training. Hai gradient là
\[
\hat g_A
=\frac1{|A|}\sum_{m\in A}
\nabla_{\theta_{\mathcal I}}\ell_t^{(m)}(\bar\theta_t),
\qquad
\hat g_B
=\frac1{|B|}\sum_{m\in B}
\nabla_{\theta_{\mathcal I}}\ell_t^{(m)}(\bar\theta_t).
\tag{2}
\]
Chúng được thu trên toàn pool channel trước khi masking. Chia theo prompt tránh coi các responses tương quan trong cùng group là các mẫu độc lập.

Để xét cách gradient trở thành chuyển động, dùng một bước AdamW ảo với cùng quy tắc clipping và hyperparameters của optimizer. Learning rate tham chiếu \(\eta_{\mathrm{cal}}>0\) được đặt bằng peak learning rate đã cấu hình cho task, thay vì mức có thể bằng 0 ở đầu warmup:
\[
\hat u
=\mathcal O_{\mathrm{AdamW}}(\hat g_A;s_0,\eta_{\mathrm{cal}}).
\tag{3}
\]
Ở đây, \(\mathcal O\) trả về **độ thay đổi tham số**, đã gồm dấu âm và \(\eta_{\mathrm{cal}}\); \(s_0\) là optimizer state khởi tạo bằng không. Phiên bản này dùng weight decay bằng không và reset optimizer state ở đầu mỗi task. State của bước ảo được bỏ sau calibration; training vẫn dùng learning-rate schedule đã chốt. \(\eta_{\mathrm{cal}}\) được giữ cố định khi chấm toàn pool vì nó tác động tuyến tính lên lợi ích và bậc hai lên chi phí lịch sử.

Lợi ích của channel được chấm bằng mức giảm loss bậc nhất mà hướng của nó dự báo trên tập \(B\):
\[
b_j=-\hat g_{B,\mathcal G_j}^{\top}\hat u_{\mathcal G_j}.
\tag{4}
\]
Giá trị dương cho biết hướng do \(A\) gợi ý cũng đi theo chiều giảm objective trên \(B\); giá trị âm cho biết hai nhóm không hỗ trợ cùng chiều cập nhật ở channel đó. Tách hai nhóm giảm việc tự đánh giá một gradient bằng chính nó, nhưng không loại hết sai số chọn lựa trên calibration.

\(b_j\) là proxy **một bước tại đầu task**, không dự báo chính xác cả lịch training. Bước AdamW đầu tiên với state rỗng cũng chưa mô tả momentum hình thành về sau. Khi ticket đã được chọn, masking và global clipping có thể làm bước thực tế khác bước ảo; controller sẽ kiểm tra bước thực tế đó. Nếu đổi optimizer, phải tạo lại \(\hat u\) bằng optimizer tương ứng.

Với RL dùng advantage tương đối trong group, các responses cùng reward có thể không cung cấp gradient từ thành phần policy loss. Reward thấp vì thế không đồng nghĩa có tín hiệu thích nghi mạnh; KL/entropy nếu được bật vẫn có thể tạo gradient. Cách đọc calibration luôn gắn với objective thực sự đã dùng.

### 3.4. Độ nhạy lịch sử: ghi nhớ những hướng từng ảnh hưởng đến hành vi cũ

**Gradient task mới không cho biết một cập nhật sẽ ảnh hưởng thế nào đến các task không còn dữ liệu.** Để giữ thông tin này mà không replay, phương pháp thu score sensitivity khi mỗi task còn sẵn, rồi lưu thống kê qua các task.

Sau khi học task \(k\), lấy \(N_k\) cặp input–response với input từ training data của task đó và response lấy mẫu từ policy cuối task:
\[
y_a\sim\pi_{\theta_k}(\cdot\mid x_a,q_a),
\qquad
s_a=\nabla_{\theta_{\mathcal I}}
\log\pi_{\theta_k}(y_a\mid x_a,q_a).
\]
Policy được score phải khớp policy lấy mẫu, gồm temperature, hỗ trợ lấy mẫu và quy tắc kết thúc. Log-probability là của response sequence theo quy ước đó. Thống kê được tính cho **toàn pool channel**, kể cả channel không được train trong task \(k\), vì chúng vẫn có thể ảnh hưởng đến hành vi của task này khi được sử dụng về sau.

Lưu diagonal của score second moment:
\[
\widehat F_{k,ii}
=\frac1{N_k}\sum_{a=1}^{N_k}s_{a,i}^{\,2},
\qquad
\Omega_{t,i}
=\frac1{t-1}\sum_{k<t}\widehat F_{k,ii},
\tag{5}
\]
và đặt \(\Omega_{1,i}=0\). Chỉ cần giữ running average \(\Omega_t\), không giữ các responses hoặc mọi checkpoint. Cách lấy trung bình này cho các task trọng số bằng nhau; không chuẩn hóa riêng từng modality để làm mất chênh lệch độ nhạy quan sát được.

Chi phí lịch sử của bước calibration ở channel \(j\) là
\[
r_j
=\frac12\sum_{i\in\mathcal G_j}
\Omega_{t,i}\hat u_i^{\,2}.
\tag{6}
\]
Cùng độ lớn cập nhật, một hướng chạm vào tọa độ nhạy trong lịch sử chịu chi phí cao hơn. Đại lượng này không phải mức giảm accuracy dự báo; nó là một quadratic surrogate của ảnh hưởng lên hành vi.

Trong training, chi phí được tính trên **chuyển động đã tích lũy từ đầu task**:
\[
H_t(\theta)
=\frac12\sum_{i\in\mathcal I}
\Omega_{t,i}(\theta_i-\bar\theta_{t,i})^2.
\tag{7}
\]
Các tọa độ ngoài ticket không đổi nên không cần tính lại contribution của chúng. Việc dùng \(\bar\theta_t\) làm anchor chung là một xấp xỉ online: Fisher của task cũ được đo ở checkpoint cũ, còn chuyển động hiện tại được neo ở checkpoint gần nhất. \(H_t\) không bằng tổng KL chính xác tới mọi policy lịch sử và không giữ các tương tác ngoài đường chéo.

### 3.5. Chức năng đa phương thức chung: đo điều thay đổi sau khi các module đã phối hợp

**Bộ nhớ diagonal đủ rẻ để chấm nhiều channel, nhưng không thấy vision và LLM bù trừ hay khuếch đại nhau.** Do đó, khi đánh giá bước cập nhật tổng, phương pháp bổ sung một quan sát sau toàn bộ đường xử lý đa phương thức. Đặt quan sát ở đầu ra decoder còn tránh điểm mù của một interface trung gian đối với các LLM layers phía sau nó.

Trước training, chọn một tập nhỏ \(\mathcal P_t\) từ current-task training inputs bằng quy tắc ngẫu nhiên đã chốt. Với mỗi \((x_a,q_a)\), dùng \(\bar\theta_t\) sinh một response \(\bar y_a\) và giữ cố định trajectory này trong suốt task. Tập probes có thể được lấy từ các rollouts calibration; không lọc theo correctness để tránh chỉ quan sát phần policy đã giải được.

Với token đáp án thứ \(l\), ký hiệu
\[
h_{a,l}(\theta)
=h^{\mathrm{final}}_\theta
(x_a,q_a,\bar y_{a,<l})
\]
là hidden state **sau decoder layer cuối và final normalization, ngay trước output head**, tại vị trí dùng để dự đoán token đó. Với \(l=1\), đây là state ở token cuối prompt. Với các token sau, model chạy teacher forcing trên đúng prefix \(\bar y_{a,<l}\). Chúng tôi cache \(\bar h_{a,l}=h_{a,l}(\bar\theta_t)\) cho mọi vị trí dự đoán response được lưu, gồm EOS nếu có, tới cùng completion cap đã chốt trong protocol.

Lựa chọn này có hai mục đích. Thứ nhất, state được đo có thể nhận ảnh hưởng từ mọi MLP layer đang được train. Thứ hai, output head được giữ cố định nên thay đổi state này có quan hệ trực tiếp với thay đổi logits trên cùng prefix. Đây vẫn là feature distance tại các prefix được quan sát, không phải policy KL trên mọi response hoặc phép đo riêng tri thức thị giác.

Để độ lệch có cùng thang trong task mà student không thể tự nới chuẩn đo, đặt scale từ teacher:
\[
\sigma_t^2
=\max\left\{
\delta,\;
\frac1{|\mathcal P_t|}
\sum_a\frac1{L_a d_h}
\sum_{l=1}^{L_a}\|\bar h_{a,l}\|_2^2
\right\},
\]
trong đó \(L_a\) là số vị trí dự đoán được lưu, \(d_h\) là chiều hidden state và \(\delta>0\) là floor số học. Độ lệch chức năng hiện tại là
\[
Z_t(\theta)
=
\frac1{2|\mathcal P_t|}
\sum_a\frac1{L_a d_h\sigma_t^2}
\sum_{l=1}^{L_a}
\|h_{a,l}(\theta)-\bar h_{a,l}\|_2^2.
\tag{8}
\]
Lấy trung bình theo từng trajectory rồi theo prompt tránh để response dài tự chiếm trọng số lớn hơn. Preprocessing ảnh, tokenization, masks, position IDs và chế độ dropout được giữ giống nhau giữa cache và phép đo student; phép đo chạy xác định, không sinh response mới ở từng lần kiểm tra.

**Hai nguồn quan sát tạo thành một năng lượng bảo toàn duy nhất:**
\[
\boxed{
V_t(\theta)=H_t(\theta)+\lambda_z Z_t(\theta),
\qquad \lambda_z>0.
}
\tag{9}
\]
\(\lambda_z\) điều chỉnh tương quan giữa hai loại chi phí khác đơn vị và được cố định trong task. \(H_t\) mang độ nhạy lịch sử; \(Z_t\) quan sát tác động chung trên dữ liệu hiện tại. Current probes không khôi phục các tương tác lịch sử đã mất khi lấy diagonal, và cả hai nguồn đều không quan sát mọi nội dung pretrained.

**Hình học xuất hiện từ chức năng được bảo toàn.** Quanh \(\bar\theta_t\), đặt \(d=\theta_{\mathcal I}-\bar\theta_{t,\mathcal I}\), \(J_{a,l}=\partial h_{a,l}/\partial\theta_{\mathcal I}\) tại anchor và \(D_{\Omega_t}=\operatorname{diag}(\Omega_t)\). Các vector chuyển động trong (10)–(16) được biểu diễn trên pool \(\mathcal I\); khi đưa vào model, các tọa độ ngoài pool bằng không. Tuyến tính hóa cho
\[
V_t(\theta)
\approx \frac12 d^\top M_t d,
\]
\[
M_t
=D_{\Omega_t}
+\frac{\lambda_z}{|\mathcal P_t|}
\sum_a\frac1{L_a d_h\sigma_t^2}
\sum_l J_{a,l}^{\top}J_{a,l}.
\tag{10}
\]
Với scale và probes cố định, đây cũng là Hessian của năng lượng (9) tại anchor, nơi feature residual bằng không. Xa anchor, nó chỉ còn là xấp xỉ Gauss–Newton cục bộ; không phải Hessian của GSPO.

Viết \(J=[J_V\;J_L]\) trên pool trainable cho thấy metric có các khối \(J_V^\top J_L\). Bởi vậy, độ lệch của **bước chung** chứa tương tác:
\[
\|J_Vu_V+J_Lu_L\|_2^2
=\|J_Vu_V\|_2^2+\|J_Lu_L\|_2^2
+2\langle J_Vu_V,J_Lu_L\rangle.
\tag{11}
\]
Số hạng cuối có thể làm giảm hoặc tăng chi phí. Đây là lý do đánh giá chức năng sau phối hợp thay vì cộng raw drift riêng từng module. Controller tính trực tiếp (9) bằng forward trên probes, nên không cần tạo Jacobian, full Hessian hay nghịch đảo Fisher.

### 3.6. Chọn ticket: ưu tiên lợi ích trên cùng ngân sách tham số

**Một ticket tốt cần vừa có hướng học được hỗ trợ, vừa tránh dành ngân sách cho các thay đổi quá nhạy trong lịch sử.** Các điểm \(b_j\) và \(r_j\) đã được tính trên cùng bước calibration một bước, nên có thể dùng để tạo một utility:
\[
q_j=b_j-\lambda_s r_j,
\qquad
\lambda_s\ge 0.
\tag{12}
\]
\(\lambda_s\) biểu thị mức đánh đổi khi chọn support, còn \(\varepsilon_t\) kiểm soát drift thực tế sau đó; chúng phục vụ hai quyết định khác nhau. Dùng một hệ số chung cho toàn pool, không chuẩn hóa điểm riêng từng modality.

Mục tiêu lựa chọn là
\[
\max_{\mathcal S\subseteq\mathcal G}
\sum_{j\in\mathcal S}q_j
\quad
\text{với}\quad
\sum_{j\in\mathcal S}c_j\le K_t.
\tag{13}
\]
Phiên bản cụ thể dùng greedy: xét các channel có \(q_j>0\) theo thứ tự giảm dần của \(q_j/c_j\), thêm channel nếu còn đủ ngân sách, bỏ qua channel không vừa và tiếp tục. Tie được xử lý theo một thứ tự định danh cố định. Không ép dùng hết \(K_t\); nếu không có channel utility dương vừa ngân sách, ticket rỗng. Khi đó giữ \(\theta_t=\bar\theta_t\), bỏ qua training và chuyển thẳng sang thu độ nhạy cuối task; đây là trường hợp calibration chưa cung cấp cơ sở để cập nhật, không phải bằng chứng task đã được học.

Đây là heuristic cho một bài toán chọn nhóm có cost khác nhau, không phải nghiệm tối ưu tổng quát. Nó cho phép phân bổ khác nhau giữa ViT và LLM mà không định trước task nào phải học ở phía nào.

**Selector chỉ dùng phần lịch sử tách được theo channel; controller dùng năng lượng chung đầy đủ.** Sự khác biệt này giữ selection đủ rẻ: không cần forward/backward riêng cho từng channel để đo \(Z_t\). Đổi lại, selector có thể bỏ lỡ một cặp channel chỉ có lợi khi thay đổi phối hợp. Phép kiểm tra chung sau selection không tự khôi phục những channel đã bị loại; proposal không claim tìm được joint ticket tối ưu.

Nếu \(P_{\mathcal S_t}\) nhúng vector tham số của ticket vào pool đầy đủ, mọi cập nhật hợp lệ có dạng \(u=P_{\mathcal S_t}v\). Hình học trên support là
\[
M_{t,\mathcal S_t}
=P_{\mathcal S_t}^{\top}M_tP_{\mathcal S_t}.
\tag{14}
\]
Giới hạn support không xóa tương tác giữa những channel được chọn. Tương tác ấy tiếp tục đi vào phép đo chức năng trong training.

### 3.7. Kiểm soát cập nhật: giữ giới hạn cho toàn chuyển động đã tích lũy

**Support phù hợp ở đầu task không bảo đảm mọi bước sau đó vẫn phù hợp.** Gradient, momentum và biểu diễn đều thay đổi trong training. Vì vậy, controller kiểm tra cập nhật thực tế thay vì coi điểm calibration là cam kết về cả quỹ đạo.

Ở bước \(n\), tính gradient RL trên ticket, áp dụng clipping đã chốt, rồi để AdamW đề xuất bước \(u_n\) trên pool \(\mathcal I\) cùng optimizer state ứng viên. Đặt chính xác mọi tọa độ ngoài ticket bằng không. Mỗi model trial \(\theta^{\mathrm{trial}}_{t,n}(\alpha)\) được tạo từ cùng \(\theta_{t,n}\), giữ nguyên các tọa độ ngoài pool và thay phần trong pool bằng:
\[
\theta^{\mathrm{trial}}_{t,n,\mathcal I}(\alpha)
=\theta_{t,n,\mathcal I}+\alpha u_n.
\]
Controller chọn bước lớn nhất trên một lưới backtracking đã cố định mà vẫn thỏa ngân sách:
\[
\boxed{
\alpha_n=
\max\left\{
\alpha\in\{1,\gamma,\ldots,\gamma^{L_{\mathrm{bt}}},0\}:
V_t(\theta^{\mathrm{trial}}_{t,n}(\alpha))\le\varepsilon_t
\right\},
\quad 0<\gamma<1.
}
\tag{15}
\]
Trong thực thi, thử theo thứ tự giảm dần và dừng ở giá trị đầu tiên đạt điều kiện. Mỗi trial dùng toàn bộ tập probes cố định và không tính gradient. Nếu riêng \(H_t\) đã vượt ngân sách thì có thể loại trial mà không chạy forward, vì \(Z_t\ge0\).

Nếu không trial dương nào đạt, \(\alpha_n=0\); model và optimizer state được giữ nguyên. Nếu một trial được chấp nhận, commit tham số với bước đã scale và commit optimizer moments ứng viên đúng một lần; không chạy lại optimizer cho từng trial. Bộ đếm bias correction chỉ tăng khi commit. Learning-rate schedule đi theo số minibatch đã xét, để rejection không tự kéo dài ngân sách training.

Giới hạn phải áp dụng cho **chuyển động tích lũy**, bởi nhiều bước nhỏ cùng chiều vẫn có thể đưa model đi xa. Với quadratic approximation, \(d_n=\theta_{t,n,\mathcal I}-\bar\theta_{t,\mathcal I}\) cho
\[
V_t(\theta^{\mathrm{trial}}_{t,n}(\alpha))
\approx
\frac12d_n^\top M_t d_n
+\alpha d_n^\top M_tu_n
+\frac{\alpha^2}{2}u_n^\top M_tu_n.
\tag{16}
\]
Chỉ giới hạn \(u_n^\top M_tu_n\) sẽ bỏ qua quan hệ giữa bước mới và drift đã có. Phép đo trực tiếp (9) giữ quan hệ đó mà không cần dựa vào độ chính xác của tuyến tính hóa.

Do \(V_t(\bar\theta_t)=0\) và \(\varepsilon_t>0\), bước không thay đổi luôn khả thi khi trạng thái hiện tại còn trong ngân sách. Nếu phép kiểm tra được thực hiện đúng với cùng probes, anchor và scale, mọi checkpoint được chấp nhận trong task thỏa \(V_t(\theta_{t,n})\le\varepsilon_t\). Đây là tính bất biến của ngân sách đo được, lấy cảm hứng từ kiểm soát ổn định; không phải định lý không quên trên mọi task cũ. Ngân sách dương cho phép một mức thay đổi có kiểm soát; yêu cầu năng lượng không tăng ngay từ giá trị khởi đầu bằng 0 sẽ ngăn mọi thay đổi làm tăng năng lượng được đo.

Controller scalar chỉ đổi độ dài bước. Nếu hướng AdamW liên tục làm tăng năng lượng tại biên, nó có thể ngừng tiến dù một hướng khác trên ticket vẫn khả thi. Điều này giải thích vai trò tiềm năng của optimizer dùng trực tiếp metric để đổi hướng; đồng thời, nó giới hạn claim của phiên bản hiện tại. Muon có thể thay bộ sinh hướng, nhưng phải thay cả bước calibration tương ứng và xử lý cấu trúc channel trước khi orthogonalization; công thức (15) vẫn kiểm tra cập nhật cuối cùng.

### 3.8. Quy trình toàn task và phạm vi của phương pháp

**Các thành phần trên tạo thành một quy trình duy nhất, trong đó mọi tín hiệu đều có thời điểm thu và quyết định sử dụng rõ ràng.**

1. **Neo đầu task.** Nhận \(\bar\theta_t\) cùng bộ nhớ \(\Omega_t\); cố định pool channel, \(K_t\), \(\varepsilon_t\), các hệ số và quy ước optimizer.
2. **Quan sát trước cập nhật.** Thu calibration groups tại \(\bar\theta_t\), chia theo prompt thành \(A/B\), tạo bước ảo và điểm \(b_j,r_j\). Tạo tập probes và cache final decoder states trên các teacher trajectories cố định.
3. **Chọn nơi học.** Chạy greedy theo (12)–(13), giữ ticket cố định trong task. Lưu giá trị anchor của các tham số trong ticket; bỏ optimizer state ảo.
4. **Học dưới kiểm soát chức năng.** Với mỗi minibatch RL, sinh bước AdamW thật trên ticket, kiểm tra (15), rồi commit hoặc từ chối. Không reset anchor, đổi probes hoặc nới ngân sách giữa task.
5. **Ghi nhớ trước khi chuyển task.** Tại checkpoint cuối \(\theta_t\), thu score sensitivity trên toàn pool, cập nhật running average theo (5), rồi bỏ dữ liệu/trajectories/cache của task vừa kết thúc. Task sau chọn lại ticket từ toàn pool.

Phần lưu trữ lịch sử có kích thước tuyến tính theo số tham số trong pool, không tăng theo số task. Có thể giữ \(\Omega_t\) ở CPU và chỉ đưa phần của ticket vào phép tính training. Cache feature có kích thước \(O(d_h\sum_a L_a)\); sau khi tạo cache, không cần giữ thêm một teacher model thường trực. Anchor chỉ cần lưu các tọa độ thuộc ticket. Bộ nhớ optimizer phụ thuộc hiện thực: AdamW thông thường vẫn có thể cấp moments cho toàn tensor bị mask một phần; chỉ hiện thực cập nhật trực tiếp các nhóm được chọn mới thu hẹp được state theo ticket.

Đổi lại, calibration và bước thu Fisher cần gradient trên toàn pool; mỗi trial của controller cần một forward trên probes. Chọn ít tham số không tự giảm toàn bộ chi phí backward, và backtracking không miễn phí. Số probes và giới hạn trial phải được chốt theo ngân sách tính toán, đồng thời báo riêng chi phí calibration, thu sensitivity và kiểm tra drift.

Phạm vi bảo toàn được xác định bởi dữ liệu quan sát: thống kê lịch sử chỉ giữ độ nhạy của những hành vi từng xuất hiện, còn probes hiện tại chỉ kiểm tra những input và prefixes đã lưu. Đầu ra decoder bao phủ đường ảnh hưởng của mọi layer được train, nhưng không bảo đảm từng đặc trưng thị giác được sử dụng hoặc mọi dạng grounding được giữ. Anchor được chuyển ở đầu mỗi task, nên giới hạn trong task cũng không tự trở thành giới hạn drift toàn chuỗi.

Ba kiểm chứng gắn trực tiếp với thiết kế là: lựa chọn channel so với support ngẫu nhiên hoặc phân bổ cố định ở cùng ngân sách; đánh giá chức năng chung so với một đối chứng tách module phù hợp; và controller so với việc đơn giản giảm learning rate tại mức học mới tương đương. Chúng bổ sung cho kết quả continual reasoning trên MRCL, nhằm xác định lợi ích đến từ lựa chọn và kiểm soát có ý nghĩa, thay vì chỉ từ việc model cập nhật ít hơn.
