# MATC: Hiệu chuẩn Ticket Đa phương thức Bất đối xứng cho Học Suy luận VLM Liên tục

*Bản thảo Paper (Phần Lý thuyết & Phương pháp — Không bao gồm Thực nghiệm) · 30/12/2026*

---

## Tóm tắt (Abstract)

Học tăng cường liên tục với phần thưởng kiểm chứng được (Continual RLVR) đòi hỏi mô hình thị giác–ngôn ngữ (VLM) phải tiếp thu các kỹ năng suy luận mới mà không đánh mất những năng lực đã học. Trong thiết lập không lưu dữ liệu cũ (replay-free), một thực hành phổ biến là đóng băng hoàn toàn bộ mã hóa ảnh (ViT) vì việc cập nhật ViT ngây thơ thường gây suy giảm năng lực cũ nặng nề hơn cập nhật mô hình ngôn ngữ (LLM). Tuy nhiên, đóng băng ViT tạo ra một trần thích nghi cứng trên các tác vụ đòi hỏi phân biệt chi tiết thị giác mới.

Chúng tôi chỉ ra rằng hiện tượng trên bắt nguồn từ một nghịch lý cấu trúc của VLM dưới RLVR: **nhánh cần được lựa chọn tham số cẩn trọng nhất (Vision — do biểu diễn ảnh dày đặc và dùng chung cho mọi câu hỏi) lại chính là nhánh nhận tín hiệu chọn tham số kém tin cậy nhất (do chuỗi suy luận và phần thưởng đều nằm ở đầu Text).** Phân tích đạo hàm tại giao diện ảnh–ngôn ngữ cho thấy tín hiệu truyền ngược về ViT bị pha loãng bởi các token văn bản không phụ thuộc ảnh và bị lọc qua cách đọc hiện tại của LLM; dưới bộ tối ưu thích nghi dạng Adam, nhiễu có tỷ số tín hiệu thấp này vẫn bị chuẩn hóa thành các bước dịch chuyển đáng kể đổ vào không gian biểu diễn không được giám sát, gây quên mạnh mà học mới ít.

Từ chẩn đoán đó, chúng tôi giới thiệu **MATC (Modality-Aware Ticket Calibration)**, phương pháp phân bổ và huấn luyện các tập tham số thưa (*tickets*) bất đối xứng giữa Vision và Text mà không cần replay. MATC sử dụng ba cơ chế gắn trực tiếp với ba tầng suy biến của tín hiệu hiệu chuẩn: (1) tập trung gradient hiệu chuẩn của Vision vào các token thực sự phụ thuộc ảnh để khử nhiễu pha loãng; (2) kết hợp độ nhạy hành vi với năng lượng Jacobian của biểu diễn ảnh để ước lượng chi phí can nhiễu lên cả những đặc trưng thị giác không được task hiện tại truy vấn; và (3) cho ticket Text thích nghi trước một chặng ngắn để làm sắc nét bộ đọc ảnh trước khi chấm chọn và lọc an toàn ticket Vision. Khi suy luận, toàn bộ chuỗi nhiệm vụ dùng chung một mô hình duy nhất không cần mã định danh task.

---

## 1. Giới thiệu (Introduction)

Học tăng cường với phần thưởng kiểm chứng được (RLVR) giúp nâng cao năng lực suy luận thông qua các kết quả có thể chấm tự động (Shao et al., 2024). Trong bối cảnh học liên tục qua một chuỗi nhiệm vụ đa phương thức, VLM phải giải quyết bài toán kép: nếu mô hình hầu như không thay đổi thì ít quên nhưng không học được kỹ năng mới; ngược lại, cập nhật tự do dễ xóa nhòa các năng lực trước đó (Luo et al., 2026b). Chúng tôi nghiên cứu bài toán này trong điều kiện **không replay**, chỉ sử dụng dữ liệu của nhiệm vụ hiện tại cùng các thống kê lịch sử gọn nhẹ để huấn luyện một mô hình tích lũy duy nhất.

Các hướng tiếp cận hiện có trên mô hình ngôn ngữ thường dựa vào phát lại dữ liệu (Luo et al., 2026a), phạt dịch chuyển tham số theo độ nhạy lịch sử như EWC và CPO (Kirkpatrick et al., 2017; Luo et al., 2026b), hoặc cô lập tham số qua các mạng con thưa và adapter bậc thấp (Mallya and Lazebnik, 2018; Wang et al., 2023; Zhang et al., 2025). Khi chuyển sang VLM, nhiều hệ thống chọn giải pháp an toàn là đóng băng bộ mã hóa thị giác và chỉ cập nhật nhánh ngôn ngữ. Thực hành này thường giữ điểm tổng thể tốt hơn việc mở toàn bộ VLM, nhưng lại bỏ ngỏ câu hỏi cốt lõi: *vì sao mở Vision theo cách thông thường lại dễ làm hỏng mô hình, và làm thế nào để cập nhật có chọn lọc đúng những tham số thị giác cần thiết khi tác vụ mới vượt quá khả năng của biểu diễn ảnh gốc?*

Chúng tôi lập luận rằng câu trả lời nằm ở **hai sự bất đối xứng gắn kết chặt chẽ** giữa đầu Vision và đầu Text trong VLM sinh văn bản:

- **Thứ nhất, bất đối xứng về mật độ thông tin và phạm vi gây quên (*Modality Mismatch*).** Một bức ảnh chứa đồng thời chữ viết, hình học, màu sắc và bố cục không gian, trong khi câu hỏi hiện tại chỉ giám sát một lát cắt nhỏ. Vì ViT mã hóa ảnh độc lập với câu hỏi thành biểu diễn dùng chung, một cập nhật phục vụ nhiệm vụ mới dễ làm xê dịch các chiều biểu diễn không được hỏi tới và lan truyền sai lệch sang mọi nhiệm vụ thị giác cũ. Ngược lại, LLM sinh token có điều kiện theo ngữ cảnh nên dễ điều chỉnh mạch suy luận cục bộ hơn. Do đó, nhánh Vision đòi hỏi sự chọn lọc tham số nghiêm ngặt hơn nhánh Text.
- **Thứ hai, bất đối xứng về độ tin cậy của tín hiệu chọn tham số (*Calibration Blind Spot*).** Để chọn một tập tham số thưa (*ticket*) đáng cập nhật trước khi huấn luyện, cách tự nhiên là đo gradient từ các chuỗi trả lời mẫu (*rollout calibration*). Tuy nhiên, phần thưởng RLVR nằm ở đầu ra văn bản. Khi truyền ngược qua hàng chục tầng giải mã về ViT, tín hiệu vừa bị lệch thang và suy giảm tỷ số tín hiệu trên nhiễu, vừa bị pha loãng bởi hàng trăm token lập luận thuần văn bản không dựa vào ảnh. Sâu hơn, gradient chỉ phản ánh những gì LLM *hiện tại* đang đọc từ ảnh: các đặc trưng sống còn với nhiệm vụ cũ nhưng không được hỏi tới, cũng như các đặc trưng mới mà LLM chưa biết khai thác, đều không bộc lộ tín hiệu rõ ràng.

Ghép hai mắt xích trên dẫn tới nghịch lý trung tâm của bài báo:

> **Nhánh cần được lựa chọn tham số cẩn trọng nhất để tránh quên lan rộng (Vision) lại chính là nhánh nhận tín hiệu hiệu chuẩn kém tin cậy nhất từ quá trình sinh văn bản.**

Để hóa giải nghịch lý này, chúng tôi đề xuất **MATC (Modality-Aware Ticket Calibration)**, một phương pháp chọn và huấn luyện ticket bất đối xứng cho continual VLM reasoning không replay. Ở mỗi nhiệm vụ, MATC chỉ mở một tập nhỏ các nhóm tham số trong LLM và các nhóm kênh MLP trong ViT. Thay vì dùng chung một thước đo gradient thô cho toàn mô hình, MATC tách riêng quyết định phân bổ của hai nhánh theo đúng vai trò vật lý của chúng tại giao diện ảnh–ngôn ngữ. Trước hết, nhánh Text được hiệu chuẩn và huấn luyện trước trong một cửa sổ ngắn ở đầu nhiệm vụ để điều chỉnh cách đọc ảnh và định dạng suy luận. Tiếp theo, tại trạng thái đọc đã thích nghi đó, MATC hiệu chuẩn nhánh Vision bằng gradient được trọng số hóa theo mức độ phụ thuộc ảnh của từng token, kết hợp với dự báo dịch chuyển kiểu Adam (Kingma and Ba, 2015). Để bảo vệ những đặc trưng ảnh mà nhiệm vụ hiện tại không nhìn thấy, chi phí phân bổ của mỗi nhóm Vision kết hợp độ nhạy chính sách cũ với độ nhạy hình học của chính biểu diễn ảnh tích lũy qua các nhiệm vụ trước. Cuối cùng, một cổng chọn lọc an toàn chỉ mở các nhóm Vision có lợi ích ròng dương — tự động thu về chế độ đóng băng ViT trên những nhiệm vụ chỉ cần thích nghi ngôn ngữ.

Đóng góp chính của bài báo gồm ba phần:

- **Chẩn đoán cơ chế bất đối xứng trong VLM RLVR:** Phân rã tín hiệu học qua giao diện ảnh–ngôn ngữ để chỉ ra vì sao nhiễu từ các token văn bản dưới bộ tối ưu thích nghi biến gradient nhỏ ở ViT thành dịch chuyển biểu diễn không được giám sát, đồng thời làm rõ điểm mù bậc nhất đối với cả đặc trưng cần học lẫn đặc trưng cần giữ (Mục 3).
- **Tiêu chí hiệu chuẩn ticket có nhận thức phương thức:** Thiết kế phép đo lợi ích khử pha loãng ở cấp token cho Vision, kết hợp cùng chi phí can nhiễu kép (hành vi chính sách và hình học biểu diễn ảnh) không cần lưu dữ liệu cũ (Mục 4.1–4.3).
- **Quy trình phân bổ phân tầng kèm cổng an toàn:** Xây dựng lịch hiệu chuẩn `Text-First` nối tiếp và quy tắc cổng chọn lọc giúp mở đúng các kênh thị giác có lợi ích ròng dương mà không tốn bước huấn luyện thử phải hủy bỏ, đồng thời bảo toàn tính cô lập tham số tuyệt đối ngoài ticket (Mục 4.4).

---

## 2. Nghiên cứu liên quan (Related Work)

**Học tăng cường liên tục cho suy luận.** GRPO và biến thể cấp chuỗi GSPO tối ưu chính sách dựa trên phần thưởng tương đối giữa các câu trả lời cho cùng một câu hỏi (Shao et al., 2024). Trong học liên tục, CPR phát lại các câu hỏi lịch sử để duy trì hành vi cũ (Luo et al., 2026a), trong khi CPO hướng tới thiết lập không replay cho VLM bằng cách phạt dịch chuyển trên những tọa độ tham số từng thay đổi mạnh ở các nhiệm vụ trước (Luo et al., 2026b). Dù chứng minh được rằng RL cũng gây quên đáng kể trên chuỗi tác vụ suy luận đa phương thức, CPO xử lý mọi tham số của ViT và LLM bằng cùng một quy tắc dịch chuyển sau huấn luyện. MATC giải quyết bài toán ở giai đoạn *trước và trong khi phân bổ*: xác định vùng tham số nào được phép cập nhật dựa trên sự khác biệt cấu trúc giữa tín hiệu thị giác và tín hiệu ngôn ngữ.

**Bất đối xứng phương thức trong học liên tục VLM.** Trong học giám sát và đối chiếu, Schrodi et al. (2024) chỉ ra sự chênh lệch mật độ thông tin giữa ảnh và chú thích văn bản, còn Huang et al. (2022) phân tích hiện tượng cạnh tranh phương thức khiến một nhánh chậm nhận tín hiệu học hơn nhánh kia. Trên VLM học liên tục, MG-CLIP và FPCD bảo toàn cấu trúc tương tự ảnh–văn bản cho mô hình hai tháp (Huang et al., 2025; Peng et al., 2025), trong khi AIM nhấn mạnh sự khác biệt quy mô tham số giữa bộ chiếu thị giác nhỏ và bộ giải mã ngôn ngữ lớn (AIM, 2026). Khác với bất đối xứng về *kích thước* trong học có nhãn chuẩn, bất đối xứng mà MATC giải quyết là bất đối xứng về *khả năng quan sát qua tín hiệu phần thưởng* khi mọi giám sát RLVR đều đi qua chuỗi token sinh tự do ở đầu Text.

**Thích nghi thưa và Lottery Tickets.** Tư duy chọn mạng con thưa sau hiệu chuẩn xuất phát từ giả thuyết Lottery Ticket (Frankle and Carbin, 2019) và được mở rộng sang tinh chỉnh LLM qua LoTA, LoTTO (Panda et al., 2024), GPS (Zhang et al., 2024) và LoRI (Zhang et al., 2025). Các nghiên cứu gần đây trên LLM thuần văn bản ghi nhận nhiều mặt nạ thưa ngẫu nhiên vẫn có thể học tốt dưới RLVR (Damirchi et al., 2025). Tuy nhiên, việc đạt mức học mới tương đương không có nghĩa là các mặt nạ đó gây ra mức độ can nhiễu như nhau lên các nhiệm vụ cũ — đặc biệt ở bộ mã hóa ảnh dùng chung. Ở đây, chúng tôi dùng khái niệm *ticket* như một mặt nạ phân bổ quyền cập nhật trong mô hình tiền huấn luyện cố định cấu trúc, không tuyên bố tương đương với huấn luyện lại từ đầu.

**Độ nhạy lịch sử và mức phụ thuộc ảnh theo token.** EWC, K-FAC và các phương pháp adapter có kiểm soát chi phí sử dụng thông tin Fisher để ước lượng mức độ một bước cập nhật làm xê dịch phân phối đầu ra cũ (Kirkpatrick et al., 2017; Martens and Grosse, 2015; Das Biswas et al., 2026). Song song đó, trong huấn luyện RL đa phương thức đơn nhiệm vụ, VEPO và VDA khai thác việc chỉ một số token trong chuỗi suy luận thực sự nhạy với đầu vào thị giác (VEPO, 2026; VDA, 2026). MATC kết nối hai dòng ý tưởng này vào bài toán chọn tham số liên tục: dùng độ nhạy thị giác cấp token để làm sạch ước lượng lợi ích học của ViT, và bổ sung năng lượng Jacobian của biểu diễn ảnh vào chi phí lịch sử để bảo vệ những hướng thị giác mà thông tin Fisher của nhiệm vụ mới không quan sát được.

---

## 3. Thiết lập và Chẩn đoán Cơ chế Bất đối xứng

Mục này đặt nền tảng ký hiệu và tách nhỏ từng mắt xích toán học để trả lời câu hỏi: *chuyện gì thực sự xảy ra với tín hiệu chọn tham số khi đi từ phần thưởng văn bản ngược về bộ mã hóa ảnh?* Các chứng minh đầy đủ được trình bày tại Phụ lục B.

### 3.1. Mô hình, Đơn vị Phân bổ và Hiệu chuẩn

**Chuỗi nhiệm vụ không replay.** Mô hình học lần lượt $T$ nhiệm vụ $\mathcal{D}_1, \dots, \mathcal{D}_T$ với ranh giới nhiệm vụ đã biết. Ở nhiệm vụ $t$, thuật toán chỉ truy cập tập huấn luyện hiện tại $\mathcal{D}_t$, hàm chấm thưởng tự động (verifier), trọng số đầu nhiệm vụ $\theta_{t-1}$ và các thống kê độ nhạy dạng vô hướng đã lưu từ các nhiệm vụ $k < t$. Không có ảnh, câu hỏi hay câu trả lời cũ nào được lưu lại. Khi suy luận, một mô hình duy nhất phục vụ mọi nhiệm vụ mà không cần mã nhận diện task.

**Đơn vị phân bổ ở hai nhánh.** Một VLM tiêu chuẩn gồm bộ mã hóa thị giác (ViT), khối chiếu giao diện (merger / projector) và bộ giải mã ngôn ngữ (LLM). Chúng tôi giữ cố định khối chiếu, các lớp chuẩn hóa và lớp nhúng từ vựng để neo hệ quy chiếu giao tiếp giữa hai nhánh, rồi chia tham số có thể cấp phát thành các *đơn vị phân bổ* rời nhau:

- Ở **nhánh Vision**, mỗi đơn vị $i \in \mathcal{P}_V$ là một kênh (hoặc bó kênh) MLP trong ViT, gom chung hàng chiếu vào, hệ số chệch và cột chiếu ra tương ứng, gom thành vector $\mathbf{v}_i \in \mathbb{R}^{c_i}$. Gom trọn kênh giúp kiểm soát đồng thời điều kiện kích hoạt đặc trưng lẫn cách đặc trưng đó ghi vào dòng dư (chi tiết hình học tại Phụ lục A.2).
- Ở **nhánh Text**, mỗi đơn vị $j \in \mathcal{P}_L$ là một nhóm tọa độ tuyến tính $\mathbf{l}_j \in \mathbb{R}^{c_j}$ trong các tầng giải mã LLM (chẳng hạn theo hàng chiếu hoặc kênh MLP).

Một **ticket** ở nhiệm vụ $t$ là cặp tập con $(\mathcal{S}_t^V, \mathcal{S}_t^L) \subseteq \mathcal{P}_V \times \mathcal{P}_L$. Trong suốt nhiệm vụ $t$, chỉ các tham số thuộc ticket được cập nhật; mọi tham số ngoài ticket bị khóa tuyệt đối (kể cả trước quán tính bộ tối ưu và weight decay).

**Pha hiệu chuẩn trước cập nhật.** Để chấm điểm các đơn vị trước khi mở khóa, pha *hiệu chuẩn* (*calibration*) lấy mẫu $n_{\mathrm{cal}}$ câu hỏi từ $\mathcal{D}_t$, sinh $G$ câu trả lời cho mỗi câu hỏi từ chính sách hiện tại và chấm thưởng nhị phân $R \in \{0, 1\}$, rồi tính đạo hàm của hàm mục tiêu RLVR (tổ hợp surrogate GSPO/GRPO đã cắt tỉa, định nghĩa đầy đủ tại Phụ lục A.1, Eqs. (15)–(17)) **mà không thay đổi trọng số mô hình**. Vì đạo hàm được đo trước khi áp mặt nạ, mọi đơn vị đang đóng đều được đánh giá.

### 3.2. Phân rã Tín hiệu tại Giao diện Ảnh–Ngôn ngữ

Để thấy sự khác biệt bản chất giữa việc chấm điểm $\mathbf{v}_i$ và $\mathbf{l}_j$, ta theo dõi đường đi của thông tin qua giao diện thị giác.

**Tách khả năng biến đổi ảnh khỏi cách ngôn ngữ đọc ảnh.** Với ảnh đầu vào $I$, bộ mã hóa thị giác tạo ra biểu diễn ảnh $Z_v(I) \in \mathbb{R}^{M \times d_Z}$ (gồm toàn bộ các token thị giác đi vào bộ giải mã) hoàn toàn **không phụ thuộc vào câu hỏi $Q$**. Với mục tiêu phần thưởng kỳ vọng $J(v, l) = \mathbb{E}_{(I,Q)\sim\mathcal{D}_t}\mathbb{E}_{Y\sim\pi_l(\cdot \mid Z_v(I), Q)}[r(I, Q, Y)]$, quy tắc dây chuyền tách gradient kỳ vọng của đơn vị Vision $i$ thành tích của hai thành phần độc lập về vai trò:

$$
\bar{\mathbf{g}}_i
= \nabla_{\mathbf{v}_i} J(v, l)
= \mathbb{E}_{(I, Q) \sim \mathcal{D}_t}
\Big[
\underbrace{D_i(I)^\top}_{\substack{\text{Khả năng biến đổi ảnh} \\ \text{(độc lập câu hỏi)}}}
\underbrace{\mathbf{e}_l(I, Q)}_{\substack{\text{Bộ lọc đọc ảnh của LLM} \\ \text{(phụ thuộc câu hỏi \& chính sách)}}}
\Big].
\tag{1}
$$

Trong công thức này, $D_i(I) = \partial \operatorname{vec}(Z_v(I)) / \partial \mathbf{v}_i$ là ma trận Jacobian cho biết việc sửa đơn vị $\mathbf{v}_i$ làm xê dịch các token ảnh theo những hướng nào, còn $\mathbf{e}_l(I, Q) = \nabla_{\operatorname{vec}(Z)} \mathbb{E}_{Y \mid Z, Q}[r]$ cho biết phần thưởng hiện tại nhạy với hướng biểu diễn ảnh nào dưới cách đọc của LLM.

**Tách biến đổi có ích cho hiện tại khỏi biến đổi trôi ngầm gây quên.** Giả sử đơn vị Vision $i$ dịch chuyển một bước nhỏ $\Delta \mathbf{v}_i$, làm biểu diễn ảnh thay đổi xấp xỉ $D_i(I)\Delta \mathbf{v}_i$. Tại mỗi mẫu $(I, Q)$ có $\mathbf{e}_l(I, Q) \neq \mathbf{0}$, gọi $\Pi_\parallel$ là phép chiếu trực giao lên hướng đọc $\mathbf{e}_l(I, Q)$ và $\Pi_\perp = I - \Pi_\parallel$ là phép chiếu lên không gian trực giao còn lại. Định lý Pythagoras tách tổng năng lượng dịch chuyển biểu diễn ảnh thành hai phần rõ rệt:

$$
\| D_i(I) \Delta \mathbf{v}_i \|_2^2
=
\underbrace{\| \Pi_\parallel D_i(I) \Delta \mathbf{v}_i \|_2^2}_{\text{Phần được đọc (đóng góp học task mới)}}
+
\underbrace{\| \Pi_\perp D_i(I) \Delta \mathbf{v}_i \|_2^2}_{\text{Phần không được đọc (trôi ngầm, gây quên task cũ)}}.
\tag{2}
$$

Công thức (2) tóm gọn nguồn gốc của **Gap 1**: tín hiệu từ nhiệm vụ hiện tại chỉ kiểm soát số hạng thứ nhất. Số hạng thứ hai hoàn toàn vô hình với phần thưởng mới, nhưng vì $Z_v(I)$ là biểu diễn dùng chung, mọi năng lượng đổ vào $\Pi_\perp$ đều làm biến dạng đầu vào của những câu hỏi cũ từng đọc các hướng đó.

### 3.3. Vì sao Hiệu chuẩn Rollout Truyền thống Thất bại ở Nhánh Vision?

Từ (1) và (2), ta giải thích được ba hiện tượng làm hỏng phép chọn ticket Vision truyền thống — đồng thời lý giải vì sao đóng băng ViT thường thắng cập nhật ngây thơ.

**1. Nghịch lý "gradient nhỏ nhưng drift mạnh" dưới bộ tối ưu thích nghi.** Ở mỗi bước huấn luyện, gradient thực tế trên minibatch của một tọa độ tham số $k$ dao động quanh kỳ vọng $\mu_k$ với phương sai bước $\sigma_k^2$. Đặt tỷ số tín hiệu trên tổng momen bậc hai (step-level SNR) là:

$$
\rho_k = \frac{\mu_k^2}{\mu_k^2 + \sigma_k^2} \in [0, 1).
\tag{3}
$$

Bộ tối ưu kiểu Adam chia gradient cho căn bậc hai của momen bậc hai $s_k = \sqrt{\mu_k^2 + \sigma_k^2}$ (Kingma and Ba, 2015). Trong mô hình momen dừng qua $N$ bước cập nhật với tốc độ học $\eta$ (chứng minh tại Phụ lục B.1, Eqs. (18)–(23)), mức cải thiện mục tiêu bậc nhất và bình phương độ dịch chuyển tham số kỳ vọng lần lượt là:

$$
\underbrace{\mathbb{E}[\mu_k \Delta v_k^{(N)}] = \eta N |\mu_k| \sqrt{\rho_k}}_{\text{Lợi ích học mới (triệt tiêu khi }\rho_k \to 0\text{)}},
\qquad
\underbrace{\mathbb{E}\big[(\Delta v_k^{(N)})^2\big] = \eta^2 \big( N^2 \rho_k + N(1 - \rho_k) \big)}_{\text{Độ dịch chuyển bình phương (neo ở sàn nhiễu }\eta^2 N\text{ khi }\rho_k \to 0\text{)}}.
\tag{4}
$$

Sự đối lập giữa hai vế của (4) là mấu chốt cơ học của bài báo. Khi tín hiệu truyền ngược về ViT yếu và lẫn nhiều nhiễu ($\rho_k \to 0$), vế trái tiến về $0$ (mô hình hầu như không học thêm được gì cho task mới), nhưng vế phải **không tiến về $0$** mà giữ nguyên ở sàn bước ngẫu nhiên $\eta^2 N > 0$. Dịch chuyển nhiễu này nhân với $D_i(I)$ bơm thẳng biến dạng vào số hạng trôi ngầm ở (2). Mở một nhóm Vision có $\rho_k$ thấp vì thế mang lại lợi ích gần không nhưng trả giá quên dương — tệ hơn hẳn việc đóng băng nhóm đó ($\Delta v_k = 0$).

**2. Pha loãng tín hiệu bởi các token suy luận thuần văn bản.** Vì sao $\sigma_k^2$ ở nhánh Vision lại bị thổi phồng? Trong một chuỗi suy luận dài $|y|$ token, phần lớn bước sinh là lập luận ngôn ngữ hoặc biến đổi ký hiệu trung gian ít phụ thuộc vào chi tiết ảnh. Khi lấy tổng đạo hàm trên toàn chuỗi, các token không nhạy ảnh đóng góp xấp xỉ $0$ vào kỳ vọng $\mu_k$ của ViT nhưng vẫn cộng thêm phương sai mẫu $\sigma_{k,\mathrm{txt}}^2$ vào $\sigma_k^2 = \sigma_{k,\mathrm{vis}}^2 + \sigma_{k,\mathrm{txt}}^2$. Hệ quả trực tiếp là $\rho_k$ ở (3) bị kéo tụt xuống và hướng gradient mẫu bị lệch khỏi hướng đọc ảnh thật.

**3. Điểm mù bậc nhất đối với cả đặc trưng cần giữ lẫn đặc trưng cần học.** Ngay cả khi không có nhiễu ($\sigma_k^2 = 0$), tích $D_i(I)^\top \mathbf{e}_{l_0}(I, Q)$ tại đầu nhiệm vụ vẫn bằng $\mathbf{0}$ ở ba loại đơn vị Vision hoàn toàn khác nhau: (i) kênh dư thừa không làm đổi biểu diễn ($D_i = 0$); (ii) kênh mã hóa đặc trưng quan trọng của task cũ nhưng câu hỏi mới không hỏi tới ($D_i \neq 0$, trực giao với $\mathbf{e}_{l_0}$); và (iii) kênh có thể cung cấp chi tiết mới hữu ích nhưng LLM ở trạng thái đầu $l_0$ chưa biết chú ý tới ($D_i^\top \mathbf{e}_{l_0} = 0$, nhưng $D_i^\top \mathbf{e}_{l'} \neq 0$ sau khi LLM điều chỉnh cách đọc sang $l'$). Mọi phép chấm điểm chỉ nhìn gradient tại $(v_0, l_0)$ đều xếp ba loại đơn vị này ngang nhau (Mệnh đề 2, Phụ lục B.3), dẫn tới nguy cơ mở nhầm kênh của task cũ hoặc khóa vĩnh viễn kênh cần cho task mới.

---

## 4. Phương pháp: Modality-Aware Ticket Calibration (MATC)

Thiết kế của MATC bám sát chẩn đoán ở Mục 3: mỗi bước trong thuật toán được đặt ra để xử lý đúng một mắt xích suy biến đã chỉ ra, không đưa thêm mô-đun ngoại lai. Hình 1 tóm tắt quy trình bốn bước cho mỗi nhiệm vụ $t$:

```text
  Đầu task t (θ_{t-1})
         │
         ├──► [Bước 1: Nhánh Text]   Hiệu chuẩn toàn chuỗi ──► Chọn ticket Text S_t^L
         │                           Huấn luyện ngắn T_0 bước trên S_t^L để cập nhật bộ đọc ảnh e_l
         ▼
  Trạng thái đọc mới (v^{(0)}, l^{(T_0)})
         │
         ├──► [Bước 2: Làm sạch]     Đo độ nhạy ảnh từng token δ_u ──► Gradient Vision khử pha loãng g^{vis}
         │
         ├──► [Bước 3: Chấm điểm V]  Lợi ích dự báo Gain_i  ──┐
         │                           Chi phí kép Cost_i     ──┼──► Cổng chọn lọc an toàn ──► Ticket S_t^V
         │                           (Fisher π + Jacobian Z)──┘    (tự co về ∅ nếu không có lợi ích ròng)
         ▼
  Huấn luyện chung (N_T - T_0 bước còn lại)
         │
         └──► Chỉ cập nhật S_t^V ∪ S_t^L (khóa tuyệt đối phần còn lại) ──► Lưu thống kê (Ω^π, Ω^Z), xóa dữ liệu
```
*Hình 1: Tổng quan quy trình MATC trên một nhiệm vụ $t$. Toàn bộ các bước huấn luyện $T_0$ ở đầu nhiệm vụ nằm trực tiếp trên quỹ đạo học thật (không tốn bước thử phải hủy bỏ). Suy luận cuối chuỗi dùng chung một mô hình duy nhất.*

Dưới đây chúng tôi trình bày bốn thành phần cốt lõi theo thứ tự: làm sạch tín hiệu đọc ảnh (Mục 4.1), ước lượng lợi ích học (Mục 4.2), ước lượng chi phí can nhiễu không replay (Mục 4.3), và quy trình phân bổ phân tầng kèm cổng an toàn (Mục 4.4).

### 4.1. Khử Pha loãng Tín hiệu Thị giác ở Cấp Token

Thành phần này giải quyết sự pha loãng phương sai ở Mục 3.3 bằng cách tách riêng những vị trí token thực sự sử dụng thông tin từ ảnh khi hiệu chuẩn nhánh Vision.

**Đo mức phụ thuộc ảnh của từng token trả lời.** Trên một chuỗi trả lời mẫu $y_{ms}$ đã sinh cho câu hỏi $m$ (gồm ảnh $I_m$ và truy vấn $Q_m$), một token $y_{msu}$ thực sự dựa vào chi tiết không gian trong ảnh nếu xác suất sinh của nó thay đổi rõ khi ta xóa cấu trúc chi tiết của biểu diễn ảnh. Gọi $\bar{Z}_v(I_m)$ là biểu diễn ảnh đã làm phẳng không gian (thay mỗi token ảnh bằng vector trung bình của các token ảnh trong cùng mẫu đó để giữ nguyên độ dài chuỗi, vị trí và thang biên độ). Độ nhạy thị giác của token $u$ được đo bằng một lượt lan truyền xuôi không cần đạo hàm:

$$
\delta_{msu}
=
\Big|
\log \pi_\theta\big(y_{msu} \mid Z_v(I_m), Q_m, y_{ms,<u}\big)
-
\log \pi_\theta\big(y_{msu} \mid \bar{Z}_v(I_m), Q_m, y_{ms,<u}\big)
\Big|.
\tag{5}
$$

Giá trị $\delta_{msu}$ gần $0$ cho biết bước sinh đó chỉ dựa vào ngữ cảnh văn bản phía trước; giá trị lớn chỉ ra thời điểm bộ giải mã thực sự truy xuất bằng chứng từ ảnh.

**Tập trung gradient hiệu chuẩn Vision vào các bước đọc ảnh.** Từ $\delta_{msu}$, ta gán trọng số chuẩn hóa $w_{msu}^{\mathrm{vis}} \ge 0$ (sao cho trung bình các trọng số hợp lệ trong câu hỏi $m$ bằng $1$; công thức làm trơn và cắt ngưỡng cụ thể nêu tại Phụ lục C.1, Eq. (25)). Khi đo tín hiệu hiệu chuẩn cho đơn vị Vision $i$ trên câu hỏi $m$, ta thay tổng loss đồng đều bằng tổng có trọng số thị giác:

$$
\mathbf{g}_{mi}^{\mathrm{vis}}
=
\nabla_{\mathbf{v}_i}
\left(
\frac{1}{Z_m}
\sum_{s=1}^G \sum_{u=1}^{|y_{ms}|}
w_{msu}^{\mathrm{vis}} \, \ell_{msu}(\theta)
\right),
\tag{6}
$$

trong đó $\ell_{msu}$ là loss RLVR tại token $u$ và $Z_m = \sum_s |y_{ms}|$ là tổng số token trả lời hợp lệ. Với nhánh Text, ta giữ nguyên gradient chuẩn không trọng số ($w \equiv 1$, ký hiệu $\mathbf{g}_{mj}^{\mathrm{txt}}$) vì LLM chịu trách nhiệm học cả lập luận ngôn ngữ lẫn quy ước định dạng đáp án.

### 4.2. Định lượng Lợi ích Thích nghi từ Động lực Bộ tối ưu

Một đơn vị tham số có đạo hàm lớn so với thang bước đi của bộ tối ưu hứa hẹn giảm loss nhiệm vụ hiện tại nhiều hơn. Thay vì xếp hạng bằng chuẩn gradient thô, chúng tôi đưa cả độ biến thiên giữa các câu hỏi và phép chuẩn hóa tọa độ của Adam vào điểm lợi ích (tương tự khung dự báo cục bộ của IAT+, mở rộng với hiệu chỉnh độ chệch cho chế độ SNR thấp của Vision).

**Ước lượng momen gradient của minibatch huấn luyện.** Xét một đơn vị ứng viên bất kỳ $g$ (thuộc Vision với gradient $\mathbf{g}_{mg}^{\mathrm{vis}}$ hoặc thuộc Text với $\mathbf{g}_{mg}^{\mathrm{txt}}$) có $c_g$ tọa độ. Từ $n_{\mathrm{cal}}$ câu hỏi hiệu chuẩn, trung bình mẫu $\hat{\mu}_{gk}$ và phương sai mẫu $\hat{\sigma}_{gk}^2$ theo từng tọa độ $k \in \{1, \dots, c_g\}$ cho biết tín hiệu điển hình và mức dao động giữa các câu hỏi (công thức mẫu tại Phụ lục C.1, Eq. (26)). Vì mỗi bước huấn luyện thực tế lấy trung bình trên $n_{\mathrm{batch}}$ câu hỏi, bình phương gradient kỳ vọng của một minibatch huấn luyện và hệ số chia bước đi kiểu Adam của tọa độ $k$ được ước lượng bởi:

$$
\hat{v}_{gk} = \hat{\mu}_{gk}^2 + \frac{\hat{\sigma}_{gk}^2}{n_{\mathrm{batch}}},
\qquad
d_{gk} = \sqrt{\hat{v}_{gk}} + \epsilon_A,
\tag{7}
$$

với hằng số ổn định số $\epsilon_A > 0$.

**Khử độ chệch dương để không chấm điểm nhầm cho nhiễu thuần túy.** Khi tín hiệu thật $\mu_{gk} = 0$, bình phương trung bình mẫu $\hat{\mu}_{gk}^2$ vẫn dương trung bình một lượng $\sigma_{gk}^2 / n_{\mathrm{cal}}$. Ở nhánh Vision nơi nhiều kênh có tín hiệu thật gần $0$, sai số dương này dễ đánh lừa bộ chọn mở nhầm kênh nhiễu. Do đó, ở tử số đo phần lợi ích có hướng thật sự theo vế trái của (4), chúng tôi dùng ước lượng bình phương kỳ vọng đã khử chệch:

$$
\hat{\mu}_{gk, +}^2 = \max\!\left\{ 0,\; \hat{\mu}_{gk}^2 - \frac{\hat{\sigma}_{gk}^2}{n_{\mathrm{cal}}} \right\}.
\tag{8}
$$

**Điểm lợi ích thích nghi trên chân trời $N$ bước.** Nhân mức giảm mục tiêu kỳ vọng một bước với số bước cập nhật dự kiến $N$ dành cho đơn vị đó và tính trung bình trên mỗi tham số trong đơn vị $g$ (để so sánh công bằng các đơn vị có kích thước $c_g$ khác nhau), ta thu được điểm lợi ích:

$$
\mathrm{Gain}_g(N)
=
\frac{\eta N}{c_g}
\sum_{k=1}^{c_g}
\frac{\hat{\mu}_{gk, +}^2}{d_{gk}}.
\tag{9}
$$

Nếu một đơn vị chỉ chứa nhiễu dao động quanh $0$, $\hat{\mu}_{gk, +}^2 = 0$ kéo $\mathrm{Gain}_g(N) = 0$ ngay lập tức, ngăn không cho nhiễu đi vào danh sách ứng viên có ích. Cơ sở giảm hàm mục tiêu cục bộ dưới điều kiện trơn được nêu tại Phụ lục B.2.

### 4.3. Chi phí Rủi ro Đa phương thức không cần Replay

Điểm $\mathrm{Gain}_g$ chỉ cho biết đơn vị $g$ giúp ích bao nhiêu cho nhiệm vụ hiện tại, hoàn toàn chưa cho biết cập nhật nó sẽ phá hỏng các nhiệm vụ cũ đến mức nào. Để ước lượng rủi ro quên mà không cần lưu dữ liệu cũ, ta kết hợp độ nhạy tích lũy từ quá khứ với độ dịch chuyển tham số dự kiến.

**Độ nhạy hành vi chính sách (cho cả Vision và Text).** Khi kết thúc mỗi nhiệm vụ $s$ ở trọng số $\theta_s$, ta lấy mẫu các câu trả lời từ chính sách $\pi_{\theta_s}$ trên dữ liệu $\mathcal{D}_s$ và đo độ nhạy đường chéo Fisher của log-xác suất chuỗi đối với từng tọa độ tham số $\theta_\alpha$. Tổng tích lũy qua các nhiệm vụ đã học trước nhiệm vụ $t$ là:

$$
\Omega_{t, \alpha}^\pi
=
\sum_{s < t}
\mathbb{E}_{(I, Q) \sim \mathcal{D}_s,\, Y \sim \pi_{\theta_s}}
\left[
\left( \frac{\partial}{\partial \theta_\alpha} \log \pi_{\theta_s}(Y \mid I, Q) \right)^2
\right].
\tag{10}
$$

Đại lượng $\Omega_{t, \alpha}^\pi$ phạt nặng những tọa độ mà chỉ một dịch chuyển nhỏ cũng làm đổi mạnh phân phối câu trả lời của các nhiệm vụ đã hoàn thành, tương tự nguyên lý Fisher trong EWC (Kirkpatrick et al., 2017).

**Độ nhạy hình học của biểu diễn ảnh (riêng cho Vision để xóa điểm mù đọc ảnh).** Như đã phân tích ở Mục 3.3, $\Omega_{t, \alpha}^\pi$ chỉ thấy những đặc trưng ảnh mà các câu hỏi cũ *đã trực tiếp khai thác qua chuỗi trả lời*; hơn nữa ở ngay nhiệm vụ đầu tiên ($t = 1$), $\Omega_{1}^\pi = 0$ nên mô hình chưa có rào chắn nào ngăn việc phá vỡ các đặc trưng thị giác tiền huấn luyện chưa dùng tới. Để đo trực tiếp mức độ một đơn vị Vision $i$ làm xê dịch không gian biểu diễn ảnh chuẩn hóa $\widetilde{Z}_v(I)$ trên mọi hướng (kể cả hướng không được LLM đọc), ta tích lũy năng lượng chuẩn Frobenius trung bình trên mỗi tham số của Jacobian biểu diễn:

$$
\Omega_{t, i}^Z
=
\gamma_0 F_{0, i}^Z + \sum_{s < t} F_{s, i}^Z,
\qquad
F_{s, i}^Z
=
\frac{1}{c_i}
\mathbb{E}_{I \sim \mathcal{D}_s}
\big\| \widetilde{D}_i(I) \big\|_F^2.
\tag{11}
$$

Ở đây $F_{0, i}^Z$ (với trọng số neo tiền huấn luyện $\gamma_0 \ge 0$) đo độ nhạy của bộ mã hóa gốc trước khi học, và $F_{s, i}^Z$ đo tại cuối mỗi nhiệm vụ $s$. Điểm then chốt về triển khai là **ta không bao giờ phải lập ma trận Jacobian $\widetilde{D}_i(I)$ kích thước lớn hay chạy lan truyền qua LLM**: nhờ đồng nhất thức vết Hutchinson với vector chiếu ngẫu nhiên Rademacher $\mathbf{u} \in \{\pm 1\}^{M d_Z}$, $F_{s, i}^Z$ được ước lượng không chệch chỉ bằng các lượt lan truyền gọn nhẹ bên trong riêng ViT (chi tiết thuật toán và dung lượng lưu trữ chỉ một số thực mỗi kênh tại Phụ lục C.2, Eqs. (27)–(29)).

**Ghép độ nhạy với dự báo dịch chuyển thành chi phí can nhiễu.** Trước khi huấn luyện, độ dịch chuyển thực tế $\Delta_{gk}(N)$ sau $N$ bước chưa xảy ra, nhưng vế phải của (4) cho phép dự báo bình phương dịch chuyển kỳ vọng $\widehat{\Delta^2}_{gk}(N)$ từ thống kê hiệu chuẩn (bản mở rộng có tính tới quán tính Adam và sai số ước lượng trung bình được suy dẫn tại Phụ lục C.3, Eq. (30)). Chi phí rủi ro trung bình trên một tham số của đơn vị Text $j \in \mathcal{P}_L$ và đơn vị Vision $i \in \mathcal{P}_V$ lần lượt là:

$$
\mathrm{Cost}_j^L(N)
=
\frac{1}{2 c_j} \sum_{k=1}^{c_j} \Omega_{t, jk}^\pi \, \widehat{\Delta^2}_{jk}(N),
\qquad
\mathrm{Cost}_i^V(N)
=
\frac{1}{2 c_i} \sum_{k=1}^{c_i} \big( \Omega_{t, ik}^\pi + \gamma_Z \Omega_{t, i}^Z \big) \, \widehat{\Delta^2}_{ik}(N),
\tag{12}
$$

với hệ số cân bằng biểu diễn $\gamma_Z > 0$. Ở đơn vị Vision có SNR thấp, dù $\mathrm{Gain}_i(N) \approx 0$, sàn dịch chuyển nhiễu $\widehat{\Delta^2}_{ik}(N) \ge \eta^2 N$ kết hợp với $\Omega_{t, i}^Z$ vẫn tạo ra $\mathrm{Cost}_i^V(N)$ dương rõ rệt — chặn đứng các kênh gây trôi biểu diễn vô ích.

### 4.4. Lịch Phân bổ Phân tầng và Cổng Chọn lọc An toàn

Thành phần cuối cùng giải quyết sự lệch thang giữa hai nhánh và điểm mù khi LLM đầu nhiệm vụ chưa kịp điều chỉnh cách đọc ảnh, đồng thời đảm bảo mô hình tự động đóng băng ViT khi việc mở ViT không mang lại lợi ích ròng.

**Bước 1 — Mở nhánh Text trước một chặng ngắn ($T_0$ bước) để làm sắc bộ đọc ảnh.** Tại đầu nhiệm vụ $t$ với tổng ngân sách $N_T$ bước cập nhật, ta giữ ViT đóng băng, hiệu chuẩn nhánh Text tại $\theta_{t-1}$ và chọn ticket ngôn ngữ $\mathcal{S}_t^L$ dưới giới hạn dung lượng $K_{t, L}$ bằng cách cân bằng $\mathrm{Gain}_j^L(N_T)$ với $\mathrm{Cost}_j^L(N_T)$. Sau đó, mô hình **huấn luyện thật** trên $\mathcal{S}_t^L$ trong $T_0$ bước đầu tiên ($0 < T_0 \ll N_T$). Quãng ngắn này nằm ngay trên quỹ đạo huấn luyện chính thức — không có bước cập nhật nào bị vứt bỏ — giúp LLM làm quen với định dạng nhiệm vụ mới và dịch chuyển bộ lọc đọc ảnh từ $\mathbf{e}_{l^{(0)}}$ sang $\mathbf{e}_{l^{(T_0)}}$, đánh thức tín hiệu gradient cho những kênh thị giác tiềm ẩn $\mathcal{G}_{\mathrm{latent}}$ từng bị khuất ở đầu nhiệm vụ.

**Bước 2 — Chấm điểm chuẩn hóa nội bộ nhánh Vision và lọc qua Cổng an toàn.** Tại trạng thái $(v^{(0)}, l^{(T_0)})$ với $N_V = N_T - T_0$ bước còn lại, ta chạy hiệu chuẩn khử pha loãng theo Mục 4.1 để tính $\mathrm{Gain}_i^V(N_V)$ và $\mathrm{Cost}_i^V(N_V)$ cho các kênh Vision tự do. Để loại bỏ hoàn toàn sự chênh lệch biên độ tuyệt đối giữa đạo hàm của ViT và đạo hàm của LLM, điểm lợi ích và chi phí được chuẩn hóa bằng trung vị dương *ngay trong nội bộ nhánh Vision* ($\widetilde{\mathrm{Gain}}_i^V = \mathrm{Gain}_i^V / \operatorname{med}_+(\mathrm{Gain}^V)$, $\widetilde{\mathrm{Cost}}_i^V = \mathrm{Cost}_i^V / \operatorname{med}_+(\mathrm{Cost}^V)$), tạo thành điểm hiệu quả ròng:

$$
\mathrm{Score}_i^V
=
\widetilde{\mathrm{Gain}}_i^V - \lambda_V \widetilde{\mathrm{Cost}}_i^V,
\tag{13}
$$

với hệ số phạt rủi ro $\lambda_V > 0$. Thay vì ép buộc phải lấp đầy hạn ngạch tham số Vision ở mọi nhiệm vụ, MATC đưa từng kênh qua **Cổng chọn lọc an toàn (*Safe Selective Gate*)**:

$$
\mathcal{E}_t^V
=
\Big\{
i \in \mathcal{F}_t^V \;:\;
\mathrm{Gain}_i^V(N_V) > 0
\;\text{ và }\;
\mathrm{Score}_i^V > \tau_{\mathrm{gate}}
\Big\},
\tag{14}
$$

trong đó $\mathcal{F}_t^V$ là tập các đơn vị Vision còn được phép phân bổ và $\tau_{\mathrm{gate}} \ge 0$ là ngưỡng an toàn. Ticket thị giác $\mathcal{S}_t^V$ chỉ lấy các đơn vị có $\mathrm{Score}_i^V$ cao nhất bên trong tập đạt chuẩn $\mathcal{E}_t^V$ cho tới khi chạm trần dung lượng $K_{t, V}$ (chi tiết bộ giải quy hoạch và hạn ngạch theo từng tầng tại Phụ lục D.1).

*Tính chất tự co về `Frozen-ViT`:* Trên những nhiệm vụ thuần suy luận ký hiệu hoặc khi biểu diễn ViT gốc đã hoàn toàn đủ dùng, lợi ích khử chệch của các kênh Vision không vượt qua được chi phí trôi biểu diễn ($\mathcal{E}_t^V = \emptyset$), kéo theo $\mathcal{S}_t^V = \emptyset$. Nhờ vậy, đóng băng ViT trở thành một nghiệm biên tự nhiên của MATC thay vì một quy tắc áp đặt cứng cho mọi nhiệm vụ. (Trường hợp ngoại lệ khi cả hai nhánh khóa lẫn nhau ngay từ bước đầu được giải quyết bằng phép thăm dò đối tác tuyến tính tại Phụ lục E).

**Bước 3 — Huấn luyện thưa đồng thời và lưu thống kê cuối nhiệm vụ.** Trong $N_V$ bước còn lại, mô hình tối ưu mục tiêu RLVR trên hợp ticket $\mathcal{S}_t^V \cup \mathcal{S}_t^L$. Mọi tọa độ ngoài ticket hiện hành bị triệt tiêu gradient và không chịu tác động của weight decay hay cập nhật momen bộ tối ưu, giữ nguyên giá trị bit so với thời điểm bị khóa (Phụ lục A.2). Kết thúc nhiệm vụ $t$, mô hình cập nhật $\Omega_{t+1}^\pi$ và $\Omega_{t+1}^Z$ trên dữ liệu $\mathcal{D}_t$ rồi giải phóng toàn bộ dữ liệu nhiệm vụ hiện tại.

---

## 5. Thảo luận và Giới hạn (Discussion & Limitations)

**Sự thống nhất giữa chẩn đoán và thiết kế.** MATC không ghép nối các thủ thuật rời rạc: cả bốn quyết định của phương pháp đều xuất phát từ phân rã giao diện $\nabla_{\mathbf{v}_i} J = \mathbb{E}[D_i^\top \mathbf{e}_l]$ dưới động lực cập nhật chuẩn hóa phương sai. Trọng số token $\delta_{msu}$ làm sạch ước lượng của $\mathbf{e}_l$; điểm $\mathrm{Gain}$ khử chệch ngăn bộ tối ưu biến nhiễu thành bước đi vô ích; năng lượng $\Omega^Z$ kiểm soát phần không gian của $D_i$ nằm trực giao với $\mathbf{e}_l$; và chặng khởi động `Text-First` cho phép $\mathbf{e}_l$ dịch chuyển tới vùng có ý nghĩa trước khi chốt quyền cập nhật trên $D_i$.

**Các giới hạn và điều kiện biên.** Phương pháp của chúng tôi vận hành dưới bốn giả định và giới hạn rõ ràng:

1. *Ranh giới nhiệm vụ xác định:* MATC giả định biết thời điểm chuyển nhiệm vụ để thực hiện hiệu chuẩn, chốt mặt nạ ticket và thu thập thống kê độ nhạy $(\Omega^\pi, \Omega^Z)$ trước khi rời nhiệm vụ; thiết lập dòng dữ liệu trôi liên tục không ranh giới nằm ngoài phạm vi hiện tại.
2. *Chi phí hiệu chuẩn bổ sung:* Việc sinh câu trả lời cho pha hiệu chuẩn, tính lượt lan truyền xuôi làm phẳng ảnh cho $\delta_{msu}$ và chạy ước lượng Rademacher cuối nhiệm vụ làm phát sinh thêm chi phí tính toán so với huấn luyện tuần tự không bảo vệ (phân tích độ phức tạp chi tiết tại Phụ lục C.2 và D.2).
3. *Sự tương tác chức năng dù đã khóa tham số:* Ngay cả khi các kênh thuộc ticket cũ được khóa cứng hoàn toàn về mặt trọng số, việc cập nhật các kênh mới trong $\mathcal{S}_t^V \cup \mathcal{S}_t^L$ vẫn thay đổi tổng biểu diễn đi qua các tầng sau trên đầu vào của nhiệm vụ cũ. Các đại lượng $\mathrm{Cost}^L$ và $\mathrm{Cost}^V$ là ước lượng rủi ro phân bổ bậc hai cục bộ, không phải cận trên tuyệt đối cho mức giảm độ chính xác khi dịch chuyển tham số lớn.
4. *Điểm dừng phẳng hoàn toàn:* Nếu trên một nhiệm vụ quá khó, mọi câu trả lời mẫu của chính sách khởi đầu đều nhận cùng mức thưởng $0$ (không có độ tương phản phần thưởng), nhánh Text ở Bước 1 không thể di chuyển để mở khóa bộ đọc ảnh; khi đó cần cơ chế lấy mẫu lại hoặc khởi động có hướng dẫn (Phụ lục D.1).

---

## Tài liệu tham khảo chọn lọc (References)

- **AIM (2026).** Asymmetric Importance Masking for Continual Multimodal Learning. *arXiv:2604.14779*.
- **Hamed Damirchi et al. (2025).** The quest for winning tickets in low-rank adapters / Multiple Ticket Hypothesis in RLVR. *arXiv:2512.22495 / arXiv:2602.01599*.
- **Shristi Das Biswas et al. (2026).** ELLA: Efficient lifelong learning for adapters in large language models. *EACL 2026*.
- **Jonathan Frankle and Michael Carbin (2019).** The lottery ticket hypothesis: Finding sparse, trainable neural networks. *ICLR 2019*.
- **Yu Huang et al. (2022).** Modality competition: What makes joint training of multi-modal network fail in deep learning? *ICML 2022*.
- **Huang et al. (2025).** MG-CLIP: Modality gap preservation and compensation in continual CLIP. *arXiv:2507.09118*.
- **Diederik P. Kingma and Jimmy Ba (2015).** Adam: A method for stochastic optimization. *ICLR 2015*.
- **James Kirkpatrick et al. (2017).** Overcoming catastrophic forgetting in neural networks (EWC). *PNAS*, 114(13):3521–3526.
- **Lirui Luo et al. (2026a).** Beyond forgetting: Diagnosing and harnessing shared reasoning in continual RLVR (CRG & CPR). *arXiv:2608.18574*.
- **Mao-Lin Luo et al. (2026b).** RL Forgets! Towards continual policy optimization (CPO & MRCL). *arXiv:2607.04364*.
- **Arun Mallya and Svetlana Lazebnik (2018).** PackNet: Adding multiple tasks to a single network by iterative pruning. *CVPR 2018*.
- **James Martens and Roger Grosse (2015).** Optimizing neural networks with Kronecker-factored approximate curvature. *ICML 2015*.
- **Ashwinee Panda et al. (2024).** Lottery ticket adaptation: Mitigating destructive interference in LLMs. *arXiv:2406.16797*.
- **Peng et al. (2025).** FPCD: Feature projection and contrastive distillation for continual multimodal learning. *arXiv:2507.19839*.
- **Simon Schrodi et al. (2024).** Two effects, one trigger: On the modality gap, object bias, and information imbalance in contrastive vision-language models. *ICLR / arXiv:2404.07983*.
- **Zhihong Shao et al. (2024).** DeepSeekMath: Pushing the limits of mathematical reasoning in open language models (GRPO). *arXiv:2402.03300*.
- **VDA / VEPO (2026).** Visual Dependency-Aware & Visual-Entropy Policy Optimization for Multimodal Reasoning. *arXiv:2608.26095 / arXiv:2606.03937*.
- **Xiao Wang et al. (2023).** Orthogonal subspace learning for language model continual learning (O-LoRA). *Findings of EMNLP 2023*.
- **Juzheng Zhang et al. (2025).** LoRI: Reducing cross-task interference in multi-task low-rank adaptation. *COLM 2025*.
- **Zhang et al. (2024).** Gradient-based parameter selection for efficient fine-tuning. *CVPR 2024*.

---
---

# Chương Phụ lục (Appendix): Chi tiết Toán học, Bộ ước lượng và Mở rộng

Chương phụ lục này cung cấp bảng ký hiệu chuẩn, biểu thức đầy đủ của hàm mục tiêu RLVR, chứng minh chặt chẽ cho các mệnh đề chẩn đoán ở Mục 3, công thức chi tiết của các bộ ước lượng thống kê và bộ giải chọn ticket ở Mục 4, cùng phương án mở rộng cho trường hợp hai nhánh khóa lẫn nhau.

### Bảng 1: Tổng hợp các ký hiệu chính trong bài báo

| Ký hiệu | Ý nghĩa |
|---|---|
| $t, s, T$ | Chỉ số nhiệm vụ hiện tại, nhiệm vụ đã học trong quá khứ ($s < t$) và tổng số nhiệm vụ |
| $I_m, Q_m, y_{ms}, y_{msu}$ | Ảnh, câu hỏi của mẫu $m$; câu trả lời thứ $s \in \{1,\dots,G\}$; token thứ $u$ trong câu trả lời đó |
| $\mathcal{P}_V, \mathcal{P}_L$; $i, j$; $c_i, c_j$ | Tập đơn vị ứng viên của Vision và Text; chỉ số đơn vị Vision $i$, Text $j$; số tham số của đơn vị |
| $\mathcal{F}_t^V, \mathcal{F}_t^L$; $\mathcal{S}_t^V, \mathcal{S}_t^L$ | Tập đơn vị còn tự do đầu task $t$ và ticket được chọn cho Vision, Text tại task $t$ |
| $Z_v(I), \bar{Z}_v(I), \widetilde{Z}_v(I)$ | Biểu diễn token ảnh gốc, biểu diễn ảnh đã làm phẳng không gian và biểu diễn ảnh đã chuẩn hóa đơn vị |
| $D_i(I), \mathbf{e}_l(I, Q)$ | Jacobian biểu diễn $\partial \operatorname{vec}(Z_v(I))/\partial \mathbf{v}_i$ và vector độ nhạy đọc ảnh của chính sách ngôn ngữ |
| $\Pi_\parallel, \Pi_\perp$ | Phép chiếu trực giao lên hướng đọc $\mathbf{e}_l(I, Q)$ và lên phần bù trực giao không được đọc |
| $\delta_{msu}, w_{msu}^{\mathrm{vis}}$ | Độ nhạy thị giác của token $y_{msu}$ và trọng số tập trung thị giác đã chuẩn hóa |
| $n_{\mathrm{cal}}, n_{\mathrm{batch}}, G$ | Số câu hỏi hiệu chuẩn, số câu hỏi trong một bước huấn luyện và số rollout sinh cho mỗi câu hỏi |
| $\hat{\mu}_{gk}, \hat{\sigma}_{gk}^2, \hat{\mu}_{gk,+}^2$ | Trung bình gradient mẫu, phương sai gradient giữa các câu hỏi và bình phương kỳ vọng khử chệch |
| $\hat{v}_{gk}, d_{gk}, \rho_k$ | Momen bậc hai dự kiến của minibatch, hệ số chia bước kiểu Adam và tỷ số tín hiệu trên nhiễu (SNR) |
| $\eta, N_T, T_0, N_V$ | Tốc độ học, tổng số bước của task, số bước khởi động `Text-First` và số bước học chung còn lại ($N_T - T_0$) |
| $\Omega_{t,\alpha}^\pi, \Omega_{t,i}^Z$ | Độ nhạy Fisher hành vi tích lũy (mọi tham số) và năng lượng Jacobian biểu diễn ảnh tích lũy (đơn vị Vision) |
| $\mathrm{Gain}_g(N), \mathrm{Cost}_g(N)$ | Điểm lợi ích thích nghi dự kiến và chi phí rủi ro can nhiễu lịch sử trên chân trời $N$ bước |
| $\lambda_L, \lambda_V, \gamma_Z, \tau_{\mathrm{gate}}$ | Hệ số phạt rủi ro của Text, của Vision, trọng số rủi ro biểu diễn ảnh và ngưỡng cổng chọn lọc an toàn |

---

## Phụ lục A. Hàm Mục tiêu Huấn luyện và Không gian Tham số

### A.1. Hàm Mục tiêu RLVR Cắt tỉa (GRPO / GSPO Surrogate)

MATC không thay đổi công thức hàm mất mát huấn luyện mà chỉ quyết định tập tham số nào được cập nhật. Với câu hỏi $m$ có ngữ cảnh đầu vào $x_m = (I_m, Q_m)$, lấy mẫu $G$ chuỗi trả lời $\{y_{ms}\}_{s=1}^G$ từ chính sách sinh $\pi_{\mathrm{old}}$ ở nhiệt độ $\tau_{\mathrm{temp}}$. Bộ chấm tự động trả về phần thưởng $R_{ms} \in \{0, 1\}$ (hoặc thang $[0, 1]$ có kiểm chứng). Lợi thế chuẩn hóa trong nội bộ nhóm câu trả lời của cùng câu hỏi $m$ là:

$$
\bar{R}_m = \frac{1}{G} \sum_{s=1}^G R_{ms},
\qquad
\widehat{A}_{ms} = \frac{R_{ms} - \bar{R}_m}{\operatorname{std}_s(R_{ms}) + \epsilon_{\mathrm{adv}}},
\tag{15}
$$

với $\epsilon_{\mathrm{adv}} > 0$ giúp ổn định chia và $\widehat{A}_{ms}$ được giữ cố định khi lấy đạo hàm. Đặt tỷ số hợp lý $\tau_{msu}(\theta)$ (ở mức token cho GRPO hoặc trung bình hình học cấp chuỗi $\big(\prod_{u'=1}^{|y_{ms}|} \frac{\pi_\theta(y_{msu'} \mid x_m, y_{ms,<u'})}{\pi_{\mathrm{old}}(y_{msu'} \mid x_m, y_{ms,<u'})}\big)^{1/|y_{ms}|}$ cho GSPO như cấu hình chuẩn trên VLM) và lượng phạt phân kỳ KL mẫu thấp phương sai $k_{msu}(\theta) = \frac{\pi_{\mathrm{ref}}}{\pi_\theta} - \log\frac{\pi_{\mathrm{ref}}}{\pi_\theta} - 1$. Tổn thất tại vị trí token $u$ là:

$$
\ell_{msu}(\theta)
=
-\min\Big\{
\tau_{msu}(\theta)\widehat{A}_{ms},\;
\operatorname{clip}\!\big(\tau_{msu}(\theta),\, 1 - \epsilon_{\mathrm{low}},\, 1 + \epsilon_{\mathrm{high}}\big)\widehat{A}_{ms}
\Big\}
+ \beta_{\mathrm{KL}} k_{msu}(\theta).
\tag{16}
$$

Gọi $Z_m = \sum_{s=1}^G |y_{ms}|$ là tổng số token trả lời hợp lệ của câu hỏi $m$ (bỏ qua token đệm và prompt). Tổn thất của câu hỏi $m$ và tổn thất trên một minibatch huấn luyện gồm $n_{\mathrm{batch}}$ câu hỏi lần lượt là:

$$
\mathcal{L}_m(\theta)
=
\frac{1}{Z_m} \sum_{s=1}^G \sum_{u=1}^{|y_{ms}|} \ell_{msu}(\theta),
\qquad
\mathcal{L}_{\mathrm{batch}}(\theta)
=
\frac{\sum_{m=1}^{n_{\mathrm{batch}}} Z_m \mathcal{L}_m(\theta)}{\sum_{m=1}^{n_{\mathrm{batch}}} Z_m}.
\tag{17}
$$

Trong pha hiệu chuẩn của nhánh Text, gradient câu hỏi của đơn vị $j$ là $\mathbf{g}_{mj}^{\mathrm{txt}} = \nabla_{\mathbf{l}_j} \mathcal{L}_m(\theta)$. Với nhánh Vision, $\ell_{msu}(\theta)$ được nhân với trọng số độ nhạy thị giác $w_{msu}^{\mathrm{vis}}$ như phương trình (6) trước khi lấy đạo hàm theo $\mathbf{v}_i$.

### A.2. Cấu trúc Đơn vị Kênh MLP và Bảo đảm Đóng băng Tuyệt đối (Bitwise Freeze)

**Đơn vị kênh trong ViT và LLM.** Trong một khối MLP chuẩn của ViT có dạng $\mathrm{MLP}(\mathbf{h}) = W_{\mathrm{out}} \phi(W_{\mathrm{in}} \mathbf{h} + \mathbf{b}_{\mathrm{in}}) + \mathbf{b}_{\mathrm{out}}$ với chiều ẩn trung gian $d_{\mathrm{ff}}$, kênh thứ $q \in \{1, \dots, d_{\mathrm{ff}}\}$ đóng góp số hạng $\mathbf{w}_{\mathrm{out}, :, q} \, \phi(\mathbf{w}_{\mathrm{in}, q, :}^\top \mathbf{h} + b_{\mathrm{in}, q})$. Ta định nghĩa một đơn vị kênh $\mathbf{v}_i$ gồm bộ ba $(\mathbf{w}_{\mathrm{in}, q, :},\, b_{\mathrm{in}, q},\, \mathbf{w}_{\mathrm{out}, :, q})$ (hoặc một bó gồm $B_{\mathrm{ch}}$ kênh liên tiếp để giảm chi phí quản lý chỉ số), có kích thước $c_i = B_{\mathrm{ch}}(2 d_{\mathrm{vis}} + 1)$. Tương tự, với MLP có cổng (SwiGLU) trong LLM $\mathrm{MLP}(\mathbf{h}) = W_{\mathrm{down}} \big(\operatorname{SiLU}(W_{\mathrm{gate}}\mathbf{h}) \odot (W_{\mathrm{up}}\mathbf{h})\big)$, một kênh tương ứng gom hàng thứ $q$ của $W_{\mathrm{gate}}$, hàng thứ $q$ của $W_{\mathrm{up}}$ và cột thứ $q$ của $W_{\mathrm{down}}$; các ma trận chiếu attention ($W_Q, W_K, W_V, W_O$) được chia theo hàng đầu ra.

**Chế độ cô lập tham số và bảo đảm không trôi ngoài Ticket.** Trước nhiệm vụ $t$, tùy theo ngân sách dung lượng chuỗi nhiệm vụ, tập đơn vị tự do $\mathcal{F}_t^M$ ($M \in \{V, L\}$) có thể được đặt ở chế độ *tách rời cứng* ($\mathcal{F}_t^M = \mathcal{P}_M \setminus \bigcup_{s < t} \mathcal{S}_s^M$, khóa vĩnh viễn các ticket đã học như PackNet/LoRI) hoặc *tái phân bổ có phạt chi phí* ($\mathcal{F}_t^M = \mathcal{P}_M$, cho phép mở lại đơn vị cũ nếu lợi ích vượt xa chi phí $\Omega_t$). Trong cả hai chế độ, tại nhiệm vụ $t$ hiện hành, gọi $M_t \in \{0, 1\}^{|\theta|}$ là mặt nạ nhị phân của ticket đang hoạt động ($\mathcal{S}_t^L$ trong $T_0$ bước đầu, và $\mathcal{S}_t^V \cup \mathcal{S}_t^L$ trong $N_V$ bước sau). Khi chạy AdamW:

1. Mọi tensor không chứa bất kỳ tọa độ nào của $M_t$ được đặt `requires_grad = False`.
2. Trên các tensor có một phần tọa độ thuộc $M_t$, một gradient hook nhân trực tiếp $\mathbf{g} \leftarrow \mathbf{g} \odot M_t$ *trước* bước gom gradient phân tán (all-reduce / reduce-scatter), đồng thời buộc `weight_decay = 0` trên toàn bộ tọa độ ngoài $M_t$ (hoặc dùng decoupled weight decay đã nhân mặt nạ $M_t$).

Với khởi tạo trạng thái momen Adam bằng $0$ ở đầu chặng, tọa độ có $M_{t,\alpha} = 0$ nhận gradient đúng bằng $0$ ở mọi bước, kéo theo $m_\alpha = 0$, $v_\alpha = 0$ và bước cập nhật bằng $0$ chính xác trên bản sao trọng số thực `fp32`, bảo đảm trọng số lưu ra trùng khớp từng bit so với $\theta_{t-1}$ trên toàn miền bù $\overline{M}_t$.

---

## Phụ lục B. Chứng minh các Mệnh đề Cơ chế ở Mục 3

### B.1. Chứng minh Động lực Dịch chuyển Chuẩn hóa Phương sai và Pha loãng Token (Phương trình (3)–(4))

**Mô hình thống kê bước.** Xét một tọa độ tham số Vision $k$ trong $N$ bước cập nhật liên tiếp với tốc độ học hằng số $\eta > 0$. Giả sử tại mỗi bước $n \in \{1, \dots, N\}$, gradient minibatch quan sát được có phân rã:

$$
g_{k, n} = \mu_k + \xi_{k, n}^{\mathrm{vis}} + \xi_{k, n}^{\mathrm{txt}},
\tag{18}
$$

trong đó $\mu_k \in \mathbb{R}$ là thành phần tín hiệu kỳ vọng thật từ các quyết định phụ thuộc ảnh; $\xi_{k, n}^{\mathrm{vis}}$ là nhiễu lấy mẫu từ các token phụ thuộc ảnh có kỳ vọng $0$, phương sai $\sigma_{k, \mathrm{vis}}^2$; và $\xi_{k, n}^{\mathrm{txt}}$ là nhiễu từ các token văn bản không phụ thuộc ảnh có kỳ vọng $0$, phương sai $\sigma_{k, \mathrm{txt}}^2$, độc lập với $\xi_{k, n}^{\mathrm{vis}}$ và độc lập qua các bước $n$. Khi đó phương sai tổng trên mỗi bước là $\sigma_k^2 = \sigma_{k, \mathrm{vis}}^2 + \sigma_{k, \mathrm{txt}}^2 > 0$, momen bậc hai dừng là $s_k^2 = \mathbb{E}[g_{k,n}^2] = \mu_k^2 + \sigma_k^2$, và SNR cấp bước ở (3) là:

$$
\rho_k = \frac{\mu_k^2}{\mu_k^2 + \sigma_k^2}
= \frac{\mu_k^2}{\mu_k^2 + \sigma_{k, \mathrm{vis}}^2 + \sigma_{k, \mathrm{txt}}^2}.
\tag{19}
$$

Từ (19) thấy ngay: mọi lượng phương sai thuần văn bản $\sigma_{k, \mathrm{txt}}^2 > 0$ đều làm giảm nghiêm ngặt $\rho_k$ khi $\mu_k \neq 0$.

**Kỳ vọng lợi ích và dịch chuyển dưới chuẩn hóa RMS.** Xét quy tắc cập nhật chuẩn hóa theo căn momen bậc hai dừng (xấp xỉ tiền điều kiện cố định của Adam khi bộ ước lượng momen bậc hai hội tụ về $s_k^2$ và $\epsilon_A \to 0$):

$$
\Delta v_{k, n} = \eta \frac{g_{k, n}}{\sqrt{s_k^2}},
\qquad
\Delta v_k^{(N)} = \sum_{n=1}^N \Delta v_{k, n} = \frac{\eta}{\sqrt{s_k^2}} \sum_{n=1}^N g_{k, n}.
\tag{20}
$$

Lấy kỳ vọng tuyến tính của tổng $N$ bước:

$$
\mathbb{E}\big[\mu_k \Delta v_k^{(N)}\big]
= \mu_k \frac{\eta}{\sqrt{s_k^2}} \sum_{n=1}^N \mathbb{E}[g_{k, n}]
= \eta N \frac{\mu_k^2}{\sqrt{\mu_k^2 + \sigma_k^2}}
= \eta N |\mu_k| \sqrt{\rho_k},
\tag{21}
$$

chứng minh vế trái của (4). Tiếp theo, vì các biến ngẫu nhiên $\{g_{k, n}\}_{n=1}^N$ độc lập với kỳ vọng $\mu_k$ và phương sai $\sigma_k^2$, ta có $\mathbb{E}\big[\big(\sum_{n=1}^N g_{k, n}\big)^2\big] = \big(\mathbb{E}\sum_{n=1}^N g_{k, n}\big)^2 + \operatorname{Var}\big(\sum_{n=1}^N g_{k, n}\big) = N^2 \mu_k^2 + N \sigma_k^2$. Chia cho $s_k^2$ thu được:

$$
\mathbb{E}\big[(\Delta v_k^{(N)})^2\big]
= \frac{\eta^2}{s_k^2} \big( N^2 \mu_k^2 + N \sigma_k^2 \big)
= \eta^2 \left( N^2 \frac{\mu_k^2}{s_k^2} + N \frac{\sigma_k^2}{s_k^2} \right)
= \eta^2 \big( N^2 \rho_k + N (1 - \rho_k) \big),
\tag{22}
$$

chứng minh vế phải của (4).

**Điều kiện để đóng băng thắng cập nhật ngây thơ.** Giả sử việc dịch chuyển tọa độ $k$ gây ra tổn thất bậc hai kỳ vọng trên các nhiệm vụ cũ bằng $\frac{1}{2} \Omega_{\mathrm{old}, k} \mathbb{E}[(\Delta v_k^{(N)})^2]$ với độ nhạy thật $\Omega_{\mathrm{old}, k} > 0$. Mức thay đổi hiệu năng ròng tổng hợp (tiếp thu mới trừ tổn thất cũ) so với phương án đóng băng ($\Delta v_k^{(N)} = 0$, hiệu năng ròng bằng $0$) là:

$$
\mathcal{U}_{\mathrm{net}}(k)
= \eta N |\mu_k| \sqrt{\rho_k}
- \frac{1}{2} \Omega_{\mathrm{old}, k} \eta^2 \big( N^2 \rho_k + N(1 - \rho_k) \big).
\tag{23}
$$

Cố định $\eta, N, \Omega_{\mathrm{old}, k} > 0$ và $|\mu_k|$ bị chặn (hoặc cho $\sigma_{k, \mathrm{txt}}^2 \to \infty$, hay $|\mu_k| \to 0$): khi $\rho_k \to 0$, số hạng thứ nhất tiến tới $0$ trong khi số hạng thứ hai tiến tới $-\frac{1}{2} \Omega_{\mathrm{old}, k} \eta^2 N < 0$. Do đó tồn tại ngưỡng $\rho_k^\star > 0$ sao cho với mọi $\rho_k < \rho_k^\star$, $\mathcal{U}_{\mathrm{net}}(k) < 0$, tức **mở tham số này làm mô hình tệ hơn đóng băng**. Ngược lại, khử $\sigma_{k, \mathrm{txt}}^2$ giúp nâng $\rho_k$; nếu $\rho_k$ vượt ngưỡng $\rho_k^\star$ (khi $\eta$ đủ nhỏ sao cho $\eta \Omega_{\mathrm{old}, k} N < 2|\mu_k|/\sqrt{\rho_k}$), ta có $\mathcal{U}_{\mathrm{net}}(k) > 0$, vượt lên trên phương án đóng băng. $\square$

### B.2. Cơ sở Giảm Mục tiêu Cục bộ cho Điểm $\mathrm{Gain}_g$

Xét hàm mất mát minibatch $f_g(\mathbf{u})$ theo riêng đơn vị tham số $g$ khi giữ cố định các đơn vị khác, giả sử $\nabla f_g$ liên tục Lipschitz với hằng số $L_g > 0$. Với bước đi ngược gradient đã tiền điều kiện đường chéo $\delta \mathbf{u} = -\eta D_g^{-1} \mathbf{g}$ trong đó $D_g = \operatorname{diag}(d_{g1}, \dots, d_{gc_g}) \succ 0$ và $d_{\min, g} = \min_k d_{gk}$, bổ đề trơn bậc hai cho cận dưới mức giảm mất mát:

$$
f_g(\mathbf{u}) - f_g(\mathbf{u} + \delta \mathbf{u})
\ge -\mathbf{g}^\top \delta \mathbf{u} - \frac{L_g}{2} \|\delta \mathbf{u}\|_2^2
\ge \eta \left( 1 - \frac{L_g \eta}{2 d_{\min, g}} \right) \sum_{k=1}^{c_g} \frac{g_k^2}{d_{gk}}.
\tag{24}
$$

Khi $0 < \eta \le d_{\min, g} / L_g$, hệ số trong ngoặc không nhỏ hơn $1/2$. Trong bối cảnh hiệu chuẩn nhiễu, thay $g_k^2$ trực tiếp bằng $\hat{v}_{gk}$ sẽ cộng cả phần phương sai nhiễu không tạo ra dịch chuyển trung bình có hướng vào điểm số; việc MATC thay tử số bằng ước lượng kỳ vọng bình phương đã khử chệch $\hat{\mu}_{gk, +}^2$ ở (9) tương ứng với đo độ giảm của *hàm mục tiêu quần thể kỳ vọng* $\mathbb{E}[f_g]$ dọc theo bước trung bình $-\eta D_g^{-1} \boldsymbol{\mu}_g$. Giống như mọi tiêu chí cục bộ trước huấn luyện, cận này tạo cơ sở xếp hạng giữa các đơn vị ứng viên chứ không bảo đảm toàn bộ quỹ đạo phi tuyến nhiều bước của Adam.

### B.3. Mệnh đề 2: Điểm mù Bậc nhất tại Đầu Nhiệm vụ và Sự Tách vai Nhờ $(\Omega^Z, \text{Text-First})$

**Mệnh đề 2.** *Xét tại trạng thái đầu nhiệm vụ $(v^{(0)}, l^{(0)})$ ba đơn vị Vision $\mathbf{v}_a, \mathbf{v}_b, \mathbf{v}_c$ có cùng số tham số $c$: (a) $\mathbf{v}_a$ dư thừa hoàn toàn với $D_a(I) \equiv 0$; (b) $\mathbf{v}_b$ từng điều khiển đặc trưng quyết định của nhiệm vụ cũ $s < t$ với $\mathbb{E}_{I\sim\mathcal{D}_s}\|\widetilde{D}_b(I)\|_F^2 = \beta > 0$, nhưng trên nhiệm vụ hiện tại $D_b(I)^\top \nabla_{\operatorname{vec}(Z)} \log \pi_{l^{(0)}}(Y \mid Z_{v^{(0)}}(I), Q) \equiv \mathbf{0}$ với mọi $(I, Q) \in \mathcal{D}_t$ và mọi chuỗi $Y$; (c) $\mathbf{v}_c$ thỏa mãn $D_c(I)^\top \nabla_{\operatorname{vec}(Z)} \log \pi_{l^{(0)}}(Y \mid Z_{v^{(0)}}(I), Q) \equiv \mathbf{0}$ tại $l^{(0)}$, nhưng sau bước cập nhật ngôn ngữ $l^{(0)} \to l^{(T_0)}$ ta có $\mathbb{E}_{\mathcal{D}_t}[D_c(I)^\top \mathbf{e}_{l^{(T_0)}}(I, Q)] = \boldsymbol{\nu} \neq \mathbf{0}$ và $\Omega_{t, c}^Z = 0$ (hoặc nhỏ). Khi đó:*

1. *Mọi thuật toán hiệu chuẩn chỉ sử dụng các chuỗi rollout và đạo hàm bậc nhất thu tại $(v^{(0)}, l^{(0)})$ trên $\mathcal{D}_t$ đều quan sát vector gradient bằng $\mathbf{0}$ giống hệt nhau trên cả $\mathbf{v}_a, \mathbf{v}_b, \mathbf{v}_c$ (không thể phân biệt ba đơn vị tốt hơn đoán ngẫu nhiên).*
2. *Trong MATC, thống kê $\Omega_{t, b}^Z \ge \beta > 0 = \Omega_{t, a}^Z$ tách riêng $\mathbf{v}_b$ là đơn vị có chi phí bảo toàn cao, còn hiệu chuẩn tại $(v^{(0)}, l^{(T_0)})$ cho gradient kỳ vọng $\boldsymbol{\nu} \neq \mathbf{0}$ trên $\mathbf{v}_c$ (vẫn bằng $\mathbf{0}$ trên $\mathbf{v}_a$), tách riêng $\mathbf{v}_c$ là đơn vị duy nhất có lợi ích học dương.*

*Chứng minh.* (1) Theo quy tắc dây chuyền trên từng token $u$, $\nabla_{\mathbf{v}_r} \ell_{msu}(v^{(0)}, l^{(0)})$ là tổ hợp tuyến tính của các tích $D_r(I_m)^\top \nabla_{\operatorname{vec}(Z)} \log \pi_{l^{(0)}}(y_{msu} \mid Z_{v^{(0)}}(I_m), Q_m, y_{ms,<u})$ (áp dụng cho cả chính sách hiện hành lẫn chính sách tham chiếu nếu tham chiếu cũng khởi tạo tại $\theta_{t-1}$). Theo giả thiết, tích này bằng $\mathbf{0}$ từng mẫu cho cả $r \in \{a, b, c\}$, nên toàn bộ thống kê bậc nhất và bậc hai của gradient hiệu chuẩn tại $(v^{(0)}, l^{(0)})$ đồng nhất bằng $0$ cho cả ba đơn vị. (2) Khẳng định thứ hai suy trực tiếp từ định nghĩa $\Omega_{t, i}^Z$ ở (11) và đạo hàm kỳ vọng (1) tại trạng thái $l^{(T_0)}$. $\square$

---

## Phụ lục C. Chi tiết các Bộ Ước lượng Thống kê và Độ phức tạp

### C.1. Làm trơn Trọng số Token Thị giác và Momen Hiệu chuẩn Hữu hạn Mẫu

**Quy tắc chuẩn hóa trọng số token $w_{msu}^{\mathrm{vis}}$.** Từ độ lệch log-xác suất $\delta_{msu}$ ở (5), để tránh trường hợp một token cá biệt có logit cực đoan chiếm toàn bộ trọng số của câu hỏi $m$, ta chặn trên ở phân vị hoặc dùng hàm làm trơn tuyến tính có sàn nhỏ $\varepsilon_w \in [0, 0{,}1]$ trên các token trả lời hợp lệ của câu hỏi $m$:

$$
\tilde{\delta}_{msu} = \min\{\delta_{msu},\, \delta_{\max}\},
\qquad
w_{msu}^{\mathrm{vis}}
=
(1 - \varepsilon_w)
\frac{Z_m \, \tilde{\delta}_{msu}}{\sum_{s'=1}^G \sum_{u'=1}^{|y_{ms'}|} \tilde{\delta}_{ms'u'} + \epsilon_0}
+ \varepsilon_w.
\tag{25}
$$

Khi toàn bộ câu trả lời trong câu hỏi $m$ hoàn toàn không phụ thuộc ảnh ($\tilde{\delta}_{msu} = 0\;\forall s, u$), số hạng đầu bằng $0$ và $w_{msu}^{\mathrm{vis}} = \varepsilon_w$ (với mặc định $\varepsilon_w = 0$ để triệt tiêu hẳn các mẫu không dùng ảnh khi hiệu chuẩn ViT). Khi có ít nhất một token nhạy ảnh và đặt $\varepsilon_w = 0$, trung bình trọng số trên $Z_m$ token đúng bằng $1$, giữ nguyên thang tổng quát của hàm mất mát câu hỏi.

**Momen mẫu không chệch giữa các câu hỏi.** Với $n_{\mathrm{cal}} > 1$ câu hỏi hiệu chuẩn độc lập, gọi $g_{mgk}$ là tọa độ thứ $k$ của gradient câu hỏi $m$ trên đơn vị $g$ (đã tính gộp cả $G$ câu trả lời của câu hỏi đó nên không nhầm các câu trả lời cùng câu hỏi là mẫu độc lập). Trung bình và phương sai mẫu không chệch là:

$$
\hat{\mu}_{gk} = \frac{1}{n_{\mathrm{cal}}} \sum_{m=1}^{n_{\mathrm{cal}}} g_{mgk},
\qquad
\hat{\sigma}_{gk}^2 = \frac{1}{n_{\mathrm{cal}} - 1} \sum_{m=1}^{n_{\mathrm{cal}}} \big(g_{mgk} - \hat{\mu}_{gk}\big)^2.
\tag{26}
$$

Vì $\mathbb{E}[\hat{\mu}_{gk}^2] = \mu_{gk}^2 + \operatorname{Var}(\hat{\mu}_{gk}) = \mu_{gk}^2 + \sigma_{gk}^2 / n_{\mathrm{cal}}$ và $\mathbb{E}[\hat{\sigma}_{gk}^2] = \sigma_{gk}^2$, hiệu $\hat{\mu}_{gk}^2 - \hat{\sigma}_{gk}^2 / n_{\mathrm{cal}}$ là ước lượng không chệch chính xác của $\mu_{gk}^2$; phép cắt dưới tại $0$ trong phương trình (8) đảm bảo tính không âm khi cỡ mẫu hữu hạn.

### C.2. Ước lượng Rademacher Hutchinson cho Độ nhạy Biểu diễn Ảnh $\Omega^Z$

**Chuẩn hóa biểu diễn ảnh đầu ra ViT.** Với ảnh $I$ tạo ra $M$ vector token thị giác $\mathbf{z}_1(I), \dots, \mathbf{z}_M(I) \in \mathbb{R}^{d_Z}$ đi vào bộ giải mã (nếu kiến trúc có thêm $L_{\mathrm{ds}}$ nhánh chiếu trung gian kiểu DeepStack thì ghép nối các tập token đã chuẩn hóa riêng theo từng nhánh với trọng số đều $1/\sqrt{L_{\mathrm{ds}}+1}$), ta chuẩn hóa từng token về chuẩn đơn vị để không phụ thuộc thang biên độ tuyệt đối rồi chia cho $\sqrt{M}$ để đồng nhất trọng số giữa các ảnh có độ phân giải khác nhau:

$$
\tilde{\mathbf{z}}_r(I) = \frac{1}{\sqrt{M}} \frac{\mathbf{z}_r(I)}{\sqrt{\|\mathbf{z}_r(I)\|_2^2 + \delta_Z^2}},
\qquad
\widetilde{Z}_v(I) = \big[\tilde{\mathbf{z}}_1(I), \dots, \tilde{\mathbf{z}}_M(I)\big]^\top.
\tag{27}
$$

**Tính không chệch và cách tính bằng 1 lượt ViT-backward.** Lấy $K_{\mathrm{rad}}$ vector ngẫu nhiên độc lập $\mathbf{u}^{(q)} \sim \operatorname{Unif}(\{\pm 1\}^{M d_Z})$ ($q = 1, \dots, K_{\mathrm{rad}}$, thực tế chỉ cần $K_{\mathrm{rad}} = 1$ hoặc $2$ khi lấy trung bình qua vài trăm ảnh). Xét vô hướng $h^{(q)}(v; I) = \langle \mathbf{u}^{(q)}, \operatorname{vec}(\widetilde{Z}_v(I)) \rangle$. Đạo hàm của nó theo đơn vị Vision $\mathbf{v}_i$ là $\nabla_{\mathbf{v}_i} h^{(q)}(v; I) = \widetilde{D}_i(I)^\top \mathbf{u}^{(q)}$. Vì $\mathbb{E}[\mathbf{u}^{(q)} (\mathbf{u}^{(q)})^\top] = I_{M d_Z}$, kỳ vọng bình phương chuẩn Euclid của đạo hàm này là:

$$
\mathbb{E}_{\mathbf{u}^{(q)}} \Big[ \big\| \nabla_{\mathbf{v}_i} h^{(q)}(v; I) \big\|_2^2 \Big]
= \mathbb{E}_{\mathbf{u}^{(q)}} \Big[ \operatorname{tr}\!\big( \widetilde{D}_i(I)^\top \mathbf{u}^{(q)} (\mathbf{u}^{(q)})^\top \widetilde{D}_i(I) \big) \Big]
= \operatorname{tr}\!\big( \widetilde{D}_i(I)^\top \widetilde{D}_i(I) \big)
= \big\| \widetilde{D}_i(I) \big\|_F^2.
\tag{28}
$$

Nhờ đồng nhất thức (28), trên tập mẫu $n_F$ ảnh $\{I_m\}_{m=1}^{n_F}$ ở cuối nhiệm vụ $s$, bộ ước lượng thực tế chỉ là:

$$
\widehat{F}_{s, i}^Z
=
\frac{1}{c_i \, n_F \, K_{\mathrm{rad}}}
\sum_{m=1}^{n_F} \sum_{q=1}^{K_{\mathrm{rad}}}
\Big\| \nabla_{\mathbf{v}_i} \big\langle \mathbf{u}_{m}^{(q)}, \operatorname{vec}(\widetilde{Z}_v(I_m)) \big\rangle \Big\|_2^2.
\tag{29}
$$

**Phân tích chi phí tính toán và lưu trữ.** Việc tính (29) **không chạy qua LLM và không sinh chuỗi văn bản**: ta chỉ chạy luồng `model.visual(I_m)` và truyền ngược đạo hàm vô hướng qua riêng bộ mã hóa ảnh (thường nhỏ hơn LLM từ $5$ đến $20$ lần về số tham số và ngắn hơn hàng chục lần về chiều dài chuỗi token). Về bộ nhớ lưu trữ qua các nhiệm vụ, mỗi đơn vị kênh Vision $i$ chỉ lưu đúng **một số thực dấu phẩy động** $\Omega_{t, i}^Z$ (với vài chục nghìn kênh MLP trong ViT, tổng dung lượng dưới $1\text{ MB}$). Để đưa $\Omega_{t, i}^Z$ và $\Omega_{t, ik}^\pi$ về cùng đơn vị đo không thứ nguyên trong công thức (12) mà không phụ thuộc quy ước chuẩn hóa logits hay độ dài chuỗi, mỗi đại lượng $F_s^\pi$ và $F_s^Z$ có thể được chia cho trung bình cộng trên các tọa độ Vision trước khi cộng tích lũy (hoặc hấp thụ tỷ lệ vào hệ số $\gamma_Z$).

### C.3. Dự báo Dịch chuyển $\widehat{\Delta^2}_{gk}(N)$ có Quán tính Bộ tối ưu

Ở công thức cơ bản (4), ta xét bước không quán tính để làm nổi bật bản chất SNR. Khi triển khai với Adam có hệ số momen bậc nhất $\beta_1 \in [0, 1)$ được khởi tạo lại ở đầu chặng $N$ bước và giữ cố định mẫu số chuẩn hóa $d_{gk}$ từ hiệu chuẩn, trọng số tích lũy của nhiễu bước thứ $h \in \{1, \dots, N\}$ lên tổng dịch chuyển cuối chặng là $w_h(N) = \sum_{n=h}^N \frac{(1 - \beta_1)\beta_1^{n-h}}{1 - \beta_1^n}$, với tổng năng lượng quán tính $E(N) = \sum_{h=1}^N w_h(N)^2$ (khi $\beta_1 = 0$, $w_h(N) = 1$ nên $E(N) = N$). Cộng cả dịch chuyển kỳ vọng có hướng, phương sai nhiễu qua các minibatch tương lai và bất định khi ước lượng trung bình từ $n_{\mathrm{cal}}$ mẫu hiệu chuẩn (tương tự khai triển momen trong IAT+), bình phương dịch chuyển dự báo của tọa độ $k$ trong đơn vị $g$ là:

$$
\widehat{\Delta^2}_{gk}(N)
=
\eta^2
\left[
N^2 \frac{\hat{\mu}_{gk, +}^2}{d_{gk}^2}
+
E(N) \frac{\hat{\sigma}_{gk}^2}{n_{\mathrm{batch}} \, d_{gk}^2}
+
N^2 \frac{\hat{\sigma}_{gk}^2}{n_{\mathrm{cal}} \, d_{gk}^2}
\right].
\tag{30}
$$

Thay $\beta_1 = 0$ ($E(N) = N$), $\epsilon_A \to 0$ và $n_{\mathrm{cal}} \to \infty$ vào (30) thu lại đúng dạng gọn $\eta^2(N^2 \hat{\rho}_{gk} + N(1 - \hat{\rho}_{gk}))$ của phương trình (4) trong chính văn.

---

## Phụ lục D. Bộ giải Chọn Ticket và Thuật toán Tổng thể

### D.1. Bài toán Phân bổ có Ràng buộc và Quy tắc Xử lý Mất Tương phản Phần thưởng

**Bài toán chọn cho từng nhánh.** Để giữ dung lượng cân đối giữa các vị trí độ sâu trong mạng và giữa các nhiệm vụ trong chuỗi $T$ nhiệm vụ, mỗi nhánh $M \in \{L, V\}$ tại nhiệm vụ $t$ có trần tổng số tham số được cấp $K_{t, M}$ và trần theo từng tầng/mô-đun $K_{t, M, \ell}$ (ví dụ chia đều phần dung lượng còn trống $\lceil n_{t, \ell}^{\mathrm{free}} / (T - t + 1) \rceil$ khi dùng chế độ ticket tách rời cứng).

- Với **nhánh Text** tại Bước 1 (chân trời $N_T$), ta chuẩn hóa điểm theo trung vị dương trong nội bộ nhánh Text: $\widetilde{\mathrm{Gain}}_j^L = \mathrm{Gain}_j^L(N_T) / \operatorname{med}_+(\mathrm{Gain}^L)$, $\widetilde{\mathrm{Cost}}_j^L = \mathrm{Cost}_j^L(N_T) / \operatorname{med}_+(\mathrm{Cost}^L)$, đặt $\mathrm{Score}_j^L = \widetilde{\mathrm{Gain}}_j^L - \lambda_L \widetilde{\mathrm{Cost}}_j^L$, và chọn tập đơn vị tự do có $\mathrm{Gain}_j^L > 0$ tối đa hóa tổng điểm có trọng số kích thước $\sum_{j \in \mathcal{S}_t^L} c_j \mathrm{Score}_j^L$ dưới hai trần $K_{t, L}$ và $K_{t, L, \ell}$ (bằng cách duyệt tham lam theo thứ tự $\mathrm{Score}_j^L$ giảm dần và bỏ qua đơn vị vượt trần tầng).
- Với **nhánh Vision** tại Bước 2 (chân trời $N_V = N_T - T_0$), ta lọc trước tập đạt chuẩn qua Cổng chọn lọc an toàn $\mathcal{E}_t^V$ ở phương trình (14) ($\mathrm{Gain}_i^V(N_V) > 0$ và $\mathrm{Score}_i^V > \tau_{\mathrm{gate}}$), sau đó duyệt giảm dần theo $\mathrm{Score}_i^V$ trong nội bộ $\mathcal{E}_t^V$ dưới hai trần $K_{t, V}$ và $K_{t, V, \ell}$:

$$
\max_{\mathcal{S}_t^V \subseteq \mathcal{E}_t^V}
\sum_{i \in \mathcal{S}_t^V} c_i \, \mathrm{Score}_i^V
\quad \text{s.t.} \quad
\sum_{i \in \mathcal{S}_t^V} c_i \le K_{t, V},
\quad
\sum_{i \in \mathcal{S}_t^V \cap \mathcal{P}_{V,\ell}} c_i \le K_{t, V, \ell} \;\;\forall \ell.
\tag{31}
$$

Vì mọi phần tử ngoài $\mathcal{E}_t^V$ đã bị loại từ trước, nghiệm thu được luôn có tổng số tham số thực tế $\le K_{t, V}$ và tự động bằng $\emptyset$ khi $\mathcal{E}_t^V = \emptyset$.

**Kiểm tra tương phản phần thưởng.** Trong RLVR nhóm (GRPO/GSPO), nếu cả $G$ câu trả lời của một câu hỏi đều đúng hoặc đều sai thì $\widehat{A}_{ms} = 0$ (ngoại trừ thành phần phạt KL nhỏ). Giống quy ước an toàn của IAT+, mỗi pha hiệu chuẩn yêu cầu có ít nhất một số lượng tối thiểu câu hỏi có độ tương phản phần thưởng ($\operatorname{std}_s(R_{ms}) > 0$); nếu lô hiệu chuẩn đầu tiên chưa có tương phản, thuật toán lấy thêm tối đa $R_{\max}$ lô hiệu chuẩn mà không cập nhật mô hình trước khi kết luận thiếu tín hiệu và giữ ticket rỗng cho nhánh đó.

### D.2. Thuật toán Tổng thể (Algorithm 1)

```text
Thuật toán 1: Modality-Aware Ticket Calibration (MATC) cho Nhiệm vụ t
──────────────────────────────────────────────────────────────────────────────────────────
Đầu vào: Trọng số đầu task θ_{t-1} = (v^{(0)}, l^{(0)}); dữ liệu task hiện tại D_t;
         thống kê lịch sử (Ω_t^π, Ω_t^Z); tập đơn vị tự do (F_t^V, F_t^L);
         tổng số bước N_T, bước khởi động Text T_0, trần dung lượng (K_{t,L}, K_{t,V}).
Đầu ra:  Trọng số cuối task θ_t; thống kê cập nhật (Ω_{t+1}^π, Ω_{t+1}^Z).

1:  // --- Bước 1: Hiệu chuẩn & thích nghi khởi động nhánh Text ---
2:  Sinh rollout tại (v^{(0)}, l^{(0)}) trên n_cal câu hỏi từ D_t (không cập nhật trọng số).
3:  Thu gradient toàn chuỗi g_{mj}^{txt}; tính Gain_j^L(N_T) theo (9) và Cost_j^L(N_T) theo (12).
4:  Chọn ticket ngôn ngữ S_t^L ⊆ F_t^L theo điểm chuẩn hóa Score_j^L dưới trần K_{t,L}.
5:  Huấn luyện RLVR thưa chỉ trên S_t^L (khóa toàn bộ ViT và phần ngoài S_t^L) trong T_0 bước
    để thu trạng thái ngôn ngữ đã thích nghi bộ đọc (v^{(0)}, l^{(T_0)}).

6:  // --- Bước 2: Hiệu chuẩn khử pha loãng & lọc an toàn nhánh Vision ---
7:  Đặt N_V ← N_T - T_0. Sinh rollout hiệu chuẩn mới tại (v^{(0)}, l^{(T_0)}) trên D_t.
8:  Với mỗi rollout, chạy 1 lượt forward làm phẳng ảnh Z̄_v(I_m) để tính δ_{msu} theo (5)
    và trọng số w_{msu}^{vis} theo (25); thu gradient khử pha loãng g_{mi}^{vis} theo (6).
9:  Tính Gain_i^V(N_V) theo (9), Cost_i^V(N_V) theo (12) và điểm ròng Score_i^V theo (13).
10: Lọc tập đạt chuẩn E_t^V theo Cổng an toàn (14); giải (31) để chọn ticket thị giác S_t^V
    (nếu E_t^V = ∅ thì S_t^V = ∅, giữ ViT đóng băng).

11: // --- Bước 3: Huấn luyện thưa đồng thời & cập nhật bộ nhớ không replay ---
12: Khởi tạo lại trạng thái Adam trên ticket mới; huấn luyện RLVR thưa trên S_t^V ∪ S_t^L
    trong N_V bước còn lại (weight_decay = 0 và triệt tiêu gradient ngoài S_t^V ∪ S_t^L) → thu θ_t.
13: Nếu t < T:
14:     Lấy mẫu rollout on-policy từ θ_t trên D_t để cộng tích lũy Ω_{t+1}^π theo (10).
15:     Chạy ước lượng Rademacher chỉ qua ViT trên ảnh D_t để cộng tích lũy Ω_{t+1}^Z theo (29).
16: Xóa toàn bộ dữ liệu và rollout của D_t; trả về θ_t và (Ω_{t+1}^π, Ω_{t+1}^Z).
```

---

## Phụ lục E. Mở rộng cho Khóa Lẫn nhau Hai chiều (Bidirectional Partner Probing)

Trong chính văn (Mục 4.4), lịch `Text-First` giải quyết điểm mù đọc ảnh với chi phí bằng $0$ bước huấn luyện bỏ đi, dựa trên giả thiết nhánh Text có thể tự cải thiện bước đầu nhờ các đặc trưng thị giác đã có sẵn rồi kéo theo sự thay đổi của bộ lọc đọc $\mathbf{e}_l$. Phụ lục này ghi lại phương án mở rộng cho trường hợp biên **khóa lẫn nhau hai chiều (*mutual deadlock*)**: tồn tại cặp đơn vị $(\mathbf{v}_i, \mathbf{l}_j)$ nằm ngoài ticket ban đầu mà chỉ khi *một trong hai* được mở thử trước để làm thay đổi đối tác cụ thể ở nhánh kia thì lợi ích phối hợp mới xuất hiện.

**Sàng lọc tương tác cặp với chi phí tuyến tính.** Giả sử quanh ticket cơ sở $(\mathcal{S}_0^V, \mathcal{S}_0^L)$ ta xét một danh sách nhỏ gồm $n_V$ bó ứng viên thay thế ở Vision $\{\mathbf{v}_1, \dots, \mathbf{v}_{n_V}\}$ (so với bó biên $\mathbf{v}_0 \in \mathcal{S}_0^V$) và $n_L$ bó ứng viên thay thế ở Text $\{\mathbf{l}_1, \dots, \mathbf{l}_{n_L}\}$ (so với bó biên $\mathbf{l}_0 \in \mathcal{S}_0^L$), tất cả đều đã vượt qua kiểm tra trần rủi ro lịch sử $\mathrm{Cost}$. Duyệt trực tiếp mọi cặp đòi hỏi $O(n_V n_L)$ quỹ đạo huấn luyện thử. Thay vào đó, ta có thể ước lượng ma trận tương tác mở trễ chỉ bằng $O(n_V + n_L)$ lượt thử ngắn hai bước trên bản sao:

1. *Chiều Text $\to$ Vision:* Với mỗi lựa chọn Text $b \in \{0, 1, \dots, n_L\}$, tạm khóa vị trí Vision đang xét, cập nhật một bước trên bản sao với bó Text $\mathbf{l}_b$, tính bước cập nhật dự kiến $\mathbf{u}_{a \mid b}$ ở bước hai cho *toàn bộ* ứng viên Vision $a \in \{0, \dots, n_V\}$ trong cùng một lượt lan truyền ngược, rồi chấm điểm khớp hướng trên lô câu hỏi độc lập $\mathcal{D}_{\mathrm{eval}}$ bằng tích vô hướng $Q_{a \mid b}^V = \langle \hat{\mathbf{p}}_a^V, \mathbf{u}_{a \mid b} \rangle$ (với $\hat{\mathbf{p}}_a^V$ là policy gradient khử pha loãng của phần thưởng kỳ vọng).
2. *Chiều Vision $\to$ Text:* Đổi vai hai nhánh với $a \in \{0, 1, \dots, n_V\}$ để thu bảng điểm $Q_{b \mid a}^L$ bằng đúng $n_V + 1$ lượt tương tự.

**Hiệu bốn ô và xác nhận không suy giảm.** Từ hai bảng điểm, độ thay đổi giá trị tương đối khi ghép cặp $(i, j)$ so với lựa chọn gốc $(0, 0)$ được đo bằng hiệu kép (*difference-in-differences*):

$$
R_{ij}^{L \to V} = \big(Q_{i \mid j}^V - Q_{0 \mid j}^V\big) - \big(Q_{i \mid 0}^V - Q_{0 \mid 0}^V\big),
\qquad
R_{ij}^{V \to L} = \big(Q_{j \mid i}^L - Q_{0 \mid i}^L\big) - \big(Q_{j \mid 0}^L - Q_{0 \mid 0}^L\big).
\tag{32}
$$

Phép trừ kép triệt tiêu đóng góp cộng tính riêng của từng nhánh để cô lập phần lợi ích chỉ xuất hiện khi đúng cặp $(i, j)$ đi cùng nhau (trong động lực gradient trơn bước nhỏ với gradient ban đầu của nhánh nhận gần $0$, $R_{ij}$ tỉ lệ thuận với tương tác phần thưởng học chung nhiều bước ở bậc dẫn đầu). Cặp ứng viên đứng đầu chỉ được chấp nhận thay vào ticket chính thức nếu sau một chặng học chung xác nhận ngắn từ cùng điểm xuất phát, bốn cấu hình $\{(0,0), (i,0), (0,j), (i,j)\}$ cho thấy cặp $(i,j)$ đạt phần thưởng xác nhận cao hơn cấu hình gốc $(0,0)$ mà không vượt ngân sách chi phí can nhiễu (12). Nhờ bước xác nhận bao gồm cả $(0,0)$, phần mở rộng này đảm bảo không làm giảm chất lượng so với ticket cơ sở của MATC, nhưng do phát sinh chi phí huấn luyện bản sao nên chỉ được xem là mô-đun mở rộng cho các miền tác vụ có hiện tượng khóa lẫn nhau mạnh.
