# Phản biện nghiêm khắc Proposal V6 theo chuẩn ICML/NeurIPS (tầng ý tưởng, lập luận, method)

*Rubric chính: `golden_standard.md` (6 trụ cột, bảng Reject/Accept, 3 acid test). Không đánh giá thực nghiệm hay văn phong, trừ khi chúng ảnh hưởng tới tính khả thi của chính method.*

---

## 0. Tóm tắt claim theo cách reviewer hiểu

Trong học liên tục bằng RLVR với ticket thưa (một tập nhỏ channel MLP ở ViT và LLM được phép cập nhật), bộ chọn dựa trên gradient rollout ban đầu sẽ bỏ sót những **cặp** nhóm (Vision, Text) mà giá trị của mỗi bên chỉ xuất hiện khi bên kia đã được cập nhật. V6 đề xuất: (i) cho một nhánh học thử một bước với từng lựa chọn, đo phản ứng gradient của các nhóm chưa mở ở nhánh kia; (ii) lấy hiệu bốn ô (difference-in-differences) để có điểm tương tác $R$; (iii) đề cử một cặp và xác nhận bằng bốn quỹ đạo học thật, chọn theo reward trên dữ liệu độc lập. Về lý thuyết, trong gradient ascent xác định với bước nhỏ, $R$ liên hệ với tương tác học chung $I_H$ (đặc biệt $I_3 = 5R + O(\eta^4)$).

---

## 1. Điểm và kết luận

| | |
|---|---|
| **Điểm tổng (thang 1–10 kiểu NeurIPS cũ)** | **4 / 10 — Weak Reject (borderline)** |
| **Độ tự tin của reviewer** | 4 / 5 |
| **Một câu kết luận** | Bài toán con được định nghĩa sạch và trung thực, nhưng lý thuyết của chính proposal ngụ ý hiện tượng mục tiêu không đáng kể trong vùng mà lý thuyết còn đúng; phép thử cốt lõi về bản chất là ước lượng Hessian chéo bằng sai phân hữu hạn mà chưa so với cách tính trực tiếp; và mạch Gap → Method bị gãy giữa động lực "modality mismatch / continual learning" với một method hoàn toàn chung chung về cặp khối tham số. |

### Chấm theo 6 trụ cột (thang 1–5)

| Trụ cột | Điểm | Lý do ngắn |
|---|:-:|---|
| 1. Motivation & chẩn đoán gốc rễ | 2,5 | Cơ chế điểm mù có điều kiện được nêu rõ, nhưng chưa chứng minh nó tồn tại và đáng kể trên VLM; "why naive fixes fail" chỉ đúng trong một lớp bộ chọn bị giới hạn có chủ ý. |
| 2. Research gap mang tính cấu trúc | 2 | Related work liệt kê, thiếu hẳn các dòng gần nhất (modality imbalance, saliency bậc hai, phát hiện tương tác, tìm kiếm mask). Gap hiện đọc như delta gap. |
| 3. Core insight & tính mới tư duy | 3 | Có một ý đáng giá ("đo tương tác cặp với chi phí tuyến tính bằng cách thay đối tác"), nhưng bị chôn và chưa được tách khỏi HVP sai phân hữu hạn. |
| 4. Chuỗi Gap → Insight → Method → Contribution | 2 | Phương trình (2), modality mismatch và khung CL không được method sử dụng; module bảo vệ (14)–(15) là bộ phận rời. |
| 5. Method có nguyên lý, tối giản | 2,5 | Điểm $R$ có gốc từ thiết kế nhân tố, nhưng quy tắc đề cử (lấy max hai chiều, một cặp, chọn $H$) lệch với mục tiêu thật $G_H$; nhiều ngưỡng tay. |
| 6. Toán chặt chẽ, không mathiness | 3 | Các mệnh đề đúng và được kiểm bằng số hữu tỉ, nhưng giả thiết (tiền điều kiện cố định, $\eta\to0$) vỡ đúng ở cấu hình pilot (AdamW bước đầu); Hoeffding (12) mang tính trang trí. |

---

## 2. Điểm mạnh (công bằng với tác giả)

1. **Mục tiêu được định nghĩa bằng đại lượng đo được**: $U_H$, $I_H$, $C_H$ và đẳng thức $G_H = I_H - C_H$ là cách đặt bài toán sạch, tránh được lỗi "tương tác mạnh nên chọn".
2. **Mệnh đề 3** là một kết quả bất khả thi gọn: mọi bộ chọn chỉ nhìn thông tin bậc nhất trên quỹ đạo gốc không phân biệt được cặp ẩn.
3. **Tính phản bác được rất tốt**: bảng §9, dự đoán dấu của $e_2, e_4$, phân rã $\Delta_{\rm miss} / \Delta_{\rm select}$, các đối chứng hoán vị đối tác và tráo ảnh. Đây là điểm vượt trội so với đa số proposal.
4. **Trung thực về phạm vi**: tác giả tự đưa phản ví dụ §6.3 và §4.2.

Những điểm này giữ bài ở mức "borderline" thay vì "clear reject". Nhưng chúng là phẩm chất của *quy trình khoa học*, không bù được các vấn đề ở *ý tưởng*.

---

## 3. Điểm yếu chính (Major)

### W1. Lý thuyết của chính V6 ngụ ý: trong vùng nó còn đúng, gần như không bao giờ nên đổi cặp

**Vấn đề.** Theo (6) và (11b), lợi ích của cặp ẩn là bậc $\eta^3$. Trong khi đó, chi phí hy sinh $C_H$ khi bỏ một bó gốc có gradient $p_0 = O(1)$ là bậc nhất: mất khoảng $H\eta\|p_0\|_P^2$. Theo đúng tiêu chí của §3.2 (đổi cặp thắng khi và chỉ khi $I_H > C_H$), với $\eta \to 0$ thì đổi cặp chỉ có lợi khi bó gốc bị thay ra đã gần như "chết" ($\|p_0\| = O(\eta)$). Nói cách khác:

- Trong vùng **nhiễu loạn nhỏ** mà Mệnh đề 1–2 có hiệu lực, hiện tượng "cặp tốt bị bỏ sót" là không đáng kể so với lợi ích bậc nhất.
- Trong vùng mà đổi cặp **thực sự có lợi** (ví dụ §6 với bước 0,1 và $\kappa = 0{,}9$, hệ số cùng cỡ), khai triển Taylor không còn kiểm soát được, nên $I_3 = 5R$ không có căn cứ.

Đây chính là câu trả lời cho **acid test 2**: reviewer có thể bác bài trong ba câu chỉ bằng cách đặt (6) cạnh §3.2.

**Cách sửa.**
- Nói thẳng rằng hiện tượng là **phi nhiễu loạn** (horizon dài, bước hữu hạn) và thay khung lý thuyết. Một khung tự nhiên hơn: cặp ẩn là **hướng yên ngựa / plateau** của động lực học đa tuyến tính (như $J = \lambda xy$). Theo dòng gradient, $x, y$ tăng theo $e^{\lambda t}$, thời gian thoát cỡ $\log(1/\varepsilon)/\lambda$ (xem Saxe et al., 2014; Jacot et al., 2021 về saddle-to-saddle). Khi đó đại lượng cần xếp hạng là **tốc độ thoát**, tức độ cong chéo (giá trị suy biến của khối $K_{v_i l_j}$ trên tọa độ chuẩn hóa), không phụ thuộc $H$ sau giai đoạn đầu. Điều này giải quyết luôn vấn đề đảo hạng theo $H$ ở §6.3.
- Hoặc thiết kế lại để **chỉ thay các slot có $C_H \approx 0$**: ví dụ dành riêng một phần ngân sách "thăm dò" không bị chiếm bởi bó có ích bậc nhất. Khi đó tiêu chí $I_H > C_H$ trở thành $I_H > 0$ và câu chuyện nhất quán với lý thuyết.

### W2. Giả thiết optimizer vỡ đúng ở cấu hình pilot

**Vấn đề.** Mệnh đề 1–2 giả định tiền điều kiện $P$ cố định, xác định dương, độc lập với mask và $\eta \to 0$. Pilot dùng **AdamW khởi tạo lại đầu task**. Ở bước đầu của Adam (có hiệu chỉnh bias), $\hat m/\sqrt{\hat v} = g/|g|$, tức cập nhật xấp xỉ $\mathrm{lr}\cdot\mathrm{sign}(g)$. Ở bước thử thứ hai, nhóm nhận vừa được mở cũng có trạng thái Adam mới, nên $u_{j|a} \approx \mathrm{lr}\cdot\mathrm{sign}(\hat g_j)$. Hệ quả:

- "Tiền điều kiện" là $\mathrm{diag}(1/|g|)$, phụ thuộc chính gradient: phá vỡ giả thiết của (6), (11b).
- Độ lớn bước không còn tỷ lệ với độ lớn gradient. Thang $\eta^3$ và hệ số $5$ mất ý nghĩa.
- Với rollout nhiễu, $\mathrm{sign}(\hat g_j)$ của nhóm có tín hiệu yếu là gần như ngẫu nhiên. $Q$ khi đó đo $\langle g, \mathrm{sign}(g + \text{nhiễu})\rangle$, phụ thuộc SNR theo từng tọa độ chứ không phải $c^\top P c$.

Đây là "bước nhảy niềm tin" (trụ cột 6) mà rubric nêu đích danh: lý thuyết chứng minh cho đối tượng A, thuật toán chạy B.

**Cách sửa** (chọn một):
- Suy dẫn lại cầu nối cho **sign descent / Adam bước đầu** (ví dụ §6 đã dùng cập nhật theo dấu, có thể tổng quát hóa).
- Dùng **SGD với tiền điều kiện cố định** (hoặc Adam với $v$ ước lượng trước trên $D_0$ rồi đóng băng) **chỉ trong các bước thăm dò**, để phép đo khớp lý thuyết, còn huấn luyện thật vẫn dùng AdamW.
- Hoặc hạ (11b) xuống vai trò "trực giác", bỏ các dự đoán định lượng ($I_3 = 5R$) khỏi H1.

### W3. Phép thử cốt lõi là HVP sai phân hữu hạn, nhưng baseline tính Hessian chéo trực tiếp bị loại bằng định nghĩa

**Vấn đề.** Thay đổi gradient của nhóm $j$ sau một bước trên $S$ là $\nabla_y J(\eta P_S p_S, 0) - \nabla_y J(0,0) \approx \eta K_{jS} P_S p_S = \eta c$, tức một **tích Hessian–vector (HVP) bằng sai phân hữu hạn**. HVP chính xác có thể tính bằng thủ thuật Pearlmutter với chi phí cỡ hai lần lan truyền ngược, không cần bước học, không cần sinh lại rollout. Với mỗi lựa chọn Vision $v_i$, một HVP cho ngay $c$ của **mọi** ứng viên Text. Chi phí vẫn tuyến tính $O(n_V + n_L)$ như V6.

Mệnh đề 3 nói rõ nó "không áp dụng cho bộ chọn có quyền đo Hessian". Như vậy **lý do "các cách sửa hiển nhiên thất bại" (trụ cột 1) đang loại trừ đúng cách sửa hiển nhiên nhất**. Một reviewer sẽ hỏi ngay: tính mới nằm ở đâu ngoài việc thay autodiff bằng bước học thật? Liên hệ với saliency bậc hai trong pruning (OBD, LeCun 1990; OBS, Hassibi & Stork 1993; WoodFisher, Singh & Alistarh 2020) cũng chưa được nhắc.

**Cách sửa.**
- Đưa **HVP/cross-curvature screening** tại $\theta_0$ thành baseline bắt buộc ở §7.3.
- Nêu lập luận cụ thể vì sao bước học thật tốt hơn: (a) sinh lại rollout on-policy làm thay đổi phân phối dữ liệu, mà HVP của surrogate GSPO tại $\theta_0$ không phản ánh; (b) ước lượng HVP của reward kỳ vọng qua score function có phương sai bậc hai rất lớn; (c) clipping và mask làm hàm không trơn. Nếu không lập luận được, nên **chấp nhận HVP là method** và bán ý tưởng như "sàng lọc độ cong chéo giữa hai khối", điều này gọn và có nguyên lý hơn.

### W4. Research gap đang là delta gap, related work thiếu các dòng gần nhất

**Vấn đề.** Gap hiện tại đọc như: "các bộ chọn dựa trên gradient (GraSP, RigL, GPS) dùng tín hiệu bậc nhất tại điểm hiện tại; chúng tôi thay đối tác để bắt tương tác chéo modality trong RLVR CL". Đây là kiểu "chưa ai làm X cho bối cảnh Y". Những dòng nghiên cứu mà reviewer ICML sẽ hỏi ngay:

- **Modality imbalance / greedy learning**: Wu et al., ICML 2022 ("greedy nature of multimodal DNNs"); Huang et al., ICML 2022 ("Modality Competition", có chứng minh); Peng et al., CVPR 2022 (OGM-GE). Đây là tiền thân trực tiếp của ý "một nhánh chưa nhận tín hiệu vì nhánh kia chưa thích nghi".
- **Saliency bậc hai và tương tác**: OBD/OBS/WoodFisher; phát hiện tương tác đặc trưng (Neural Interaction Detection, Tsang et al., 2018); chỉ số tương tác Shapley.
- **Tìm kiếm cấu trúc/mask có thử nghiệm**: dynamic sparse training có khám phá ngẫu nhiên (SET, RigL), bandit tổ hợp, successive halving, one-shot NAS. Vòng xác nhận bốn ô về bản chất là "đề xuất ứng viên rồi thử thật", nên cần đặt cạnh các phương pháp này.

**Cách sửa: viết lại gap theo dạng căng thẳng cấu trúc.** Ví dụ:

> *Mọi bộ chọn tham số dựa trên saliency đều ngầm giả định giá trị của các nhóm là **cộng tính** quanh điểm hiện tại. Nhóm phương pháp bậc nhất rẻ (O(n) gradient) nhưng mù với các cặp có gradient riêng bằng 0 mà tương tác khác 0 (Mệnh đề 3). Tìm kiếm cặp chính xác thì thấy được tương tác nhưng cần O(n_V · n_L) quỹ đạo huấn luyện. Chúng tôi chỉ ra rằng tương tác cặp giữa hai khối có thể được xếp hạng với O(n_V + n_L) phép thăm dò, bằng cách nhiễu một khối và đọc phản ứng của toàn bộ khối kia.*

Câu này mới là đóng góp có trọng lượng. Hiện nó chỉ xuất hiện gián tiếp trong một đoạn chi phí ở §5.4.

### W5. Chuỗi Gap → Method gãy: động lực về modality và CL không được method dùng

**Vấn đề.**
- Phương trình (2) ($D_i^\top e_l$) và toàn bộ §1.1 về "độ phủ giám sát" là lập luận riêng cho ViT–LLM. Nhưng §4–§5 hoàn toàn chung: $S$ và $j$ là hai khối tham số bất kỳ. Không có bước nào của thuật toán dùng tính chất "ViT xử lý ảnh độc lập câu hỏi" hay cấu trúc Jacobian $D_i$.
- Khung **continual learning không replay** chỉ xuất hiện ở module bảo vệ (14)–(15), và proposal tự nói module này dùng chung cho mọi bộ chọn, không phải đóng góp. Method chính chỉ hoạt động trong 4 bước đầu task, không có gì đặc thù CL.
- Theo `research_evolution.md`, ý tưởng gốc là *bảo toàn quan hệ ảnh–ngôn ngữ để giảm quên*. V6 đã trôi sang *tăng khả năng học mới ở đầu task*. Tiêu đề và thiết lập vẫn giữ khung CL, nên reviewer sẽ thấy lệch.

**Acid test 1 (rút gọn):** bỏ §5.8, bỏ phương trình (2), bỏ cả khung CL, câu chuyện của §3–§6 **không thay đổi gì**. Theo rubric, các phần đó đang là trang trí.

**Cách sửa: chọn một trong hai khung và cắt phần còn lại.**
- **Khung A (khuyến nghị):** "Các cặp khối bổ trợ bị bỏ sót trong tinh chỉnh RL thưa". VLM chỉ là testbed có hai khối tự nhiên. Đối chứng "hai bó cùng nhánh" trở thành thí nghiệm về tính tổng quát thay vì mối đe dọa. Bảo vệ kiến thức cũ dùng CPO nguyên bản như điều kiện cố định.
- **Khung B:** giữ modality, nhưng khi đó method phải **khai thác** cấu trúc modality. Ví dụ: vì token ảnh dùng chung cho mọi câu hỏi, có thể gộp phản ứng của Vision qua nhiều câu hỏi cùng ảnh để giảm phương sai; hoặc dùng $D_i$ (không cần reward) để giới hạn trước không gian ứng viên Vision về các hướng mà LLM hiện chưa đọc. Nếu chọn khung B thì H3 (đúng ảnh) phải là kết quả trung tâm, không phải phân tích phụ.

### W6. Tiêu chí đề cử lệch với mục tiêu, kể cả khi đo chính xác

**Vấn đề.**
- Mục tiêu thật là $G_H = I_H - C_H$. Điểm $R$ chỉ xếp hạng $I_H$ (và chỉ khi $A = 0$ hoặc $H = 3$). Bảng §6.3 của chính proposal cho thấy: ở $H = 2$ đề cử B thua phương án gốc trong khi A thắng; ở $H = 4$ đề cử B thua C. Với điểm đo **chính xác**, method vẫn chọn sai.
- Quy tắc **lấy max hai chiều** được thừa nhận là "giả thuyết thực nghiệm", không có suy dẫn. Mệnh đề 2 chỉ áp dụng cho từng chiều.
- Chỉ đề cử **một** cặp, nên mọi sai số xếp hạng đều chuyển thẳng thành $\Delta_{\rm miss}$.

**Cách sửa.**
- Bảng $Q$ đã chứa đủ thông tin để ước lượng các thay thế đơn: $(Q_{j|0} - Q_{0|0})$ là giá trị mở trễ của riêng $l_j$. Dùng nó để ước lượng $\widehat G \approx \widehat I - \widehat C$ và **đề cử theo $\widehat G$**, không theo $R$.
- Đề cử **top-k** (ví dụ k = 2–3) với cận tin cậy trên (UCB), xác nhận bằng successive halving thay vì cố định bốn ô. Chi phí tăng ít nhưng $\Delta_{\rm miss}$ giảm trực tiếp.
- Thay max hai chiều bằng một tổng hợp có cơ sở: dưới giả thiết của Mệnh đề 2 cho cả hai chiều, $I_H$ là một tổ hợp xác định của hai điểm; hãy suy ra tổ hợp đó, hoặc bỏ cách lấy max và báo từng chiều.

### W7. Tầm ảnh hưởng của quyết định quá nhỏ so với nhiễu

**Vấn đề.** Mỗi task, V6 chỉ quyết định **một lần thay**, mỗi nhánh tối đa 1/8 ngân sách nhánh, trong một thư viện 16 cặp. Proposal tự trích Multiple Ticket Hypothesis rằng mask ngẫu nhiên rất cạnh tranh trong RLVR. Nếu chất lượng mask nói chung ít quan trọng, thì cải thiện một phần tám mask bằng tương tác bậc ba khó tạo khác biệt đo được. Tính toán độ phân giải ở §7.5 cũng xác nhận: cần khoảng 1.537 cụm để phân giải $\tau/2$, trong khi pilot có 128. Hiệu bốn ô còn nhân sai số lên $4\epsilon$.

Đây là câu hỏi về **significance**, không phải về thực nghiệm: dù method đúng hoàn toàn, có lý do gì để tin hiệu ứng đủ lớn?

**Cách sửa.**
- Trước khi đề xuất method, đặt **phát hiện thực nghiệm** làm đóng góp đầu tiên: trên một thư viện nhỏ duyệt hết, cặp cần phối hợp (định nghĩa ở §7.3) có tồn tại không, chiếm bao nhiêu, mất bao nhiêu reward nếu bỏ sót. Nếu không có, mọi phần còn lại không cần thiết.
- Chỉ ra cơ chế **ghép nối nhiều lần thay** (greedy lặp, mỗi vòng một cặp) và lập luận rằng lợi ích cộng dồn được, hoặc chọn vùng ngân sách rất thấp (ví dụ $K$ = 0,1%) nơi chọn mask thực sự quan trọng.

---

## 4. Điểm yếu phụ (Minor)

1. **Nhiều núm điều chỉnh tay**: $K_V = K/4$, bó = 1/8 ngân sách, $\rho = 0{,}02$, $\tau = 0{,}01$, $\epsilon_s = 0{,}002$, "ít nhất nửa số bó dưới trung vị", sàn dương của $\sigma_g$, quy tắc giải hòa. Mỗi cái hợp lý riêng lẻ, nhưng cộng lại thành tín hiệu "heuristic" mà rubric cảnh báo.
2. **(15) không có suy dẫn**: dạng $\rho\sqrt{c_g}/\sqrt{1 + \Omega^\pi + \Omega^Z}$ là tổ hợp tùy ý của hai thống kê. Nếu giữ, cần xuất phát từ một ràng buộc (ví dụ cận KL theo Fisher), nếu không nên bỏ khỏi method.
3. **Hoeffding (12) là toán trang trí**: cận chọn tốt nhất trong $M$ ứng viên là kiến thức sách giáo khoa, không thuộc ba vai trò thực chất của toán (chẩn đoán lỗi, suy ra thuật toán, bảo đảm tính chất của *method*).
4. **"$p_j = 0$" là trường hợp không tổng quát**: gradient thực không bao giờ đúng bằng 0. Trường hợp $p = \eta b$ hợp lý hơn nhưng khiến tín hiệu nằm ở bậc $\eta^3$, chồng lên vấn đề SNR.
5. **Rào đón quá nhiều làm mờ claim**: gần như mỗi đoạn đều có "có thể", "cần kiểm chứng", "chưa đảm bảo". Trung thực là tốt, nhưng reviewer cần tìm được **một câu khẳng định** có thể bị bác bỏ. Hãy đặt nó ở đầu bài và đẩy các rào đón xuống phần giới hạn.

---

## 5. Ba acid test

| Acid test | Kết quả | Giải thích |
|---|---|---|
| **1. Rút gọn một nửa** | **Đạt một phần** | Lõi (thay đối tác + hiệu bốn ô + xác nhận) đứng được một mình. Nhưng điều đó cũng có nghĩa §5.8, phương trình (2), khung CL và max hai chiều là phần thừa (W5). |
| **2. Devil's advocate trong 3 câu** | **Không đạt** | "(1) Theo (6), lợi ích cặp ẩn là bậc $\eta^3$ còn chi phí bỏ bó gốc là bậc $\eta$, nên trong vùng lý thuyết đúng, đổi cặp hầu như không bao giờ có lợi. (2) Ngoài vùng đó, cầu nối $I_3 = 5R$ không có căn cứ, nhất là với AdamW bước đầu vốn là sign descent. (3) Phép thử còn lại là HVP sai phân hữu hạn, trong khi bộ chọn dùng Hessian bị loại khỏi so sánh bằng định nghĩa." |
| **3. Giá trị sau 3 năm** | **Trung bình** | Ý "tương tác cặp giữa hai khối có thể đo với chi phí tuyến tính" sống được qua mọi backbone. Nhưng lớp vỏ hiện tại (channel gated MLP, GSPO, ticket 1%, DeepStack) gắn rất chặt với cấu hình hôm nay. Muốn sống lâu, phải bán phần lõi chung. |

---

## 6. Đối chiếu bảng Reject/Accept của rubric

| Tiêu chí | V6 đang ở đâu |
|---|---|
| Motivation | Giữa hai cột: có cơ chế, nhưng "cách sửa đơn giản" (HVP, khám phá ngẫu nhiên lặp, mở rộng ngân sách) chưa bị bác bỏ. |
| Research gap | Gần cột Reject: đọc như delta gap. Có sẵn nguyên liệu cho structural gap (giả định cộng tính) nhưng chưa viết ra. |
| Method | Gần cột Reject: nhiều bước, nhiều ngưỡng; tiêu chí đề cử lệch mục tiêu. |
| Toán học | Giữa hai cột: toán gắn với method và có kiểm chứng, nhưng có bước nhảy từ gradient ascent tiền điều kiện cố định sang AdamW/GSPO. |
| Lập luận | Gần cột Accept: điều kiện biên và điểm gãy được nêu rõ, dự đoán cơ chế kiểm tra được. |

---

## 7. Lộ trình sửa theo thứ tự ưu tiên

1. **Chọn khung A** (cặp khối bổ trợ trong tinh chỉnh RL thưa, VLM là testbed). Cắt §5.8 thành điều kiện chung, bỏ (2) khỏi phần method. *(Sửa W5, acid test 1, 3)*
2. **Viết lại insight trung tâm trong một câu** và structural gap theo giả định cộng tính (mẫu ở W4). Bổ sung related work về modality imbalance, saliency bậc hai, phát hiện tương tác, tìm kiếm mask. *(W4)*
3. **Giải quyết mâu thuẫn bậc**: hoặc chuyển sang khung phi nhiễu loạn (yên ngựa, tốc độ thoát $\approx$ độ cong chéo), hoặc thiết kế slot thăm dò có $C_H \approx 0$. *(W1, acid test 2)*
4. **Đưa HVP/cross-curvature tại $\theta_0$ vào làm baseline** và lập luận vì sao bước học thật cần thiết; nếu không lập luận được, dùng HVP làm method. *(W3)*
5. **Sửa tiêu chí đề cử**: ước lượng $\widehat G$ từ chính bảng $Q$, đề cử top-k, bỏ hoặc suy dẫn quy tắc max hai chiều. Khớp optimizer của bước thăm dò với giả thiết lý thuyết, hoặc suy dẫn lại cho sign descent. *(W2, W6)*
6. **Đặt phát hiện thực nghiệm "cặp cần phối hợp có tồn tại và đáng kể" làm kết quả đầu tiên**, trước khi bán method. *(W7)*

### Gợi ý viết lại phần đóng góp (dạng tri thức, không phải danh sách module)

- *Chỉ ra* rằng mọi bộ chọn tham số chỉ dùng thông tin bậc nhất trên quỹ đạo hiện tại đều không phân biệt được các cặp khối có giá trị chỉ khi cùng mở (Mệnh đề 3), và đo trên VLM tần suất cùng mức thiệt hại của hiện tượng này.
- *Chứng minh* rằng phản ứng của một khối khi nhiễu khối kia xếp hạng đúng tương tác học chung trong điều kiện X, và gãy ở điều kiện Y (thay cho Mệnh đề 2 hiện tại, nhưng cho đúng optimizer được dùng).
- *Thiết kế* phép sàng lọc chi phí $O(n_V + n_L)$ dựa trên điều đó, có bảo đảm không tệ hơn mask gốc nhờ bước xác nhận.

---

## 8. Điều gì sẽ nâng điểm lên 6–7

- Một phát hiện thực nghiệm sạch: trên thư viện duyệt hết, có một tỷ lệ đáng kể cặp cần phối hợp, và bộ chọn bậc nhất cùng hiệu chuẩn lại đều bỏ sót chúng.
- Lý thuyết khớp với optimizer thật (hoặc phép thăm dò được thiết kế để khớp lý thuyết), không còn mâu thuẫn bậc $\eta^3$ so với $\eta$.
- Thắng rõ HVP screening và khám phá ngẫu nhiên lặp ở cùng chi phí.
- Một câu insight, một mạch lập luận, các module phụ bị cắt bỏ.

---

### Ghi chú so với phản biện V6 trước đó trong thư mục

`review_proposal_v6.md` kết luận "ý tưởng cốt lõi đã đủ tốt để làm thí nghiệm" và tập trung vào cầu nối mở trễ ↔ học chung (đã được V6 đưa vào thành Mệnh đề 2). Phản biện này khắt khe hơn: tôi đồng ý cầu nối đã được làm cẩn thận, nhưng cho rằng các vấn đề lớn hơn nằm ở mâu thuẫn bậc (W1), giả thiết optimizer (W2), baseline HVP (W3) và sự rời rạc giữa động lực với method (W5), những điểm mà phản biện trước chưa nêu.
