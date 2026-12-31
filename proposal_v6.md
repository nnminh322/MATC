# Chọn ticket Vision khi rollout từ Text có thể bỏ sót điều cần học và cần giữ

**Học suy luận đa phương thức liên tục bằng RLVR không replay**  
Đề xuất nghiên cứu · Phiên bản 6 · 16/12/2026  
[Hai research gap](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L7) · [Phương pháp](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L205) · [Bảo vệ kiến thức cũ](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L398) · [Pilot E1–E3](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L512) · [Quyết định sau pilot](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L720) · [Lịch sử đề tài](/Users/nnminh322/Desktop/personal/Continual/vlm/research_evolution.md) · [Phản biện pilot](/Users/nnminh322/Desktop/personal/Continual/vlm/review_pilot_v6.md)

## Tóm tắt

Một thay đổi ở Vision có thể ảnh hưởng đến nhiều câu hỏi dùng chung biểu diễn ảnh. Khi không được học lại dữ liệu cũ, ta muốn chỉ mở những nhóm tham số cần thiết cho task mới. Nhưng trong RLVR, verifier chấm câu trả lời do Text sinh ra. **Vision có thể vừa là nhánh dễ gây quên hơn, vừa là nhánh mà rollout đánh giá kém chính xác hơn khi chọn ticket.**

| Research gap | V6 xử lý thế nào? | Kiểm chứng |
|---|---|---|
| **1. Modality mismatch** — Sửa đặc trưng ảnh dùng chung có thể gây quên nhiều hơn sửa cách suy luận ở Text. | Chỉ mở một phần ViT. Giới hạn bước ở nhóm từng nhạy với hành vi hoặc biểu diễn ảnh. Nếu các ticket học gần ngang nhau, thử ưu tiên phương án ít rủi ro hơn. | **E1** so mức quên ở cùng mức học mới. **E3** đo lợi ích của bảo vệ Vision. |
| **2. Rollout calibration** — Reward từ Text có thể bỏ sót nhóm Vision cần học hoặc cần giữ. | Xếp hạng riêng từng nhánh. Thử đổi nhóm Text rồi chấm lại Vision, kiểm tra chiều ngược và xác nhận bằng học chung. Dùng lịch sử cho phần task mới không hỏi tới. | **E2** so độ chính xác xếp hạng giữa hai nhánh. **E3** đo tổn thất do chọn sai. |

## 1. Từ nguy cơ quên bất đối xứng đến điểm mù khi chọn ticket

### 1.1. Gap 1 — Vì sao cần chọn lọc khi cập nhật Vision?

**Ảnh chứa nhiều thông tin hơn phần được một câu hỏi giám sát.** Chẳng hạn, một biểu đồ chứa chữ, màu, độ cao và vị trí của từng cột. Câu hỏi mới chỉ yêu cầu tìm cột cao nhất. Nếu ViT thay đổi cách mã hóa chữ nhỏ khi học so sánh độ cao, mô hình có thể đọc sai nhãn cột trong câu hỏi cũ dù reward mới tăng.

Trong kiến trúc đang xét, ViT mã hóa ảnh độc lập với câu hỏi. Một thay đổi ở ViT có thể lan sang nhiều cách sử dụng cùng ảnh. LLM sinh từng token theo ngữ cảnh, nên có thể điều chỉnh một bước suy luận cục bộ mà vẫn giữ nguyên biểu diễn đầu vào. Text cũng có thể quên cách đọc ảnh cũ. Mức trôi đặc trưng và mức giảm điểm cũ cần được đo riêng.

**Giả thuyết E1.** Ở cùng ngân sách và mức học mới, cập nhật Vision có thể gây quên nhiều hơn cập nhật Text. Nếu chỉ học Text đã đủ, có thể giữ nguyên ViT. Nếu task mới cần thay đổi thị giác, ta cần xác định chính xác nhóm Vision nào được phép học.

**Từ bất đối xứng đến ticket.** Theo trực giác của Lottery Ticket Hypothesis, V6 tìm một tập con tham số đủ để thích nghi và khóa phần còn lại. Quyết định này chỉ hữu ích nếu ta nhận diện được cả nhóm cần cập nhật lẫn nhóm cần bảo vệ. Lấy rollout đầu task để chọn nhóm dẫn đến khó khăn thứ hai.

### 1.2. Gap 2 — Vì sao tín hiệu dùng để chọn Vision có thể kém tin cậy hơn?

Trong học tăng cường với phần thưởng có thể kiểm chứng (RLVR), mô hình sinh lời giải $Y$ và verifier chấm kết quả. Gọi $Z_v(I)$ là các đặc trưng Vision của ảnh $I$ đi vào decoder qua mọi đường, kể cả DeepStack. Gộp giao diện cố định vào chính sách Text $\pi_l$. Với câu hỏi $Q$, reward kỳ vọng là

$$
J(v,l)=\mathbb E_{I,Q}\,\mathbb E_{Y\sim\pi_l(\cdot\mid Z_v(I),Q)}
[r(I,Q,Y)] .
\tag{1}
$$

Nếu việc đổi đạo hàm và kỳ vọng hợp lệ, với nhóm Vision $i$ ta có

$$
\nabla_{v_i}J=\mathbb E_{I,Q}\big[D_i(I)^\top e_l(I,Q)\big],
\quad D_i=\frac{\partial Z_v}{\partial v_i},\quad
e_l=\nabla_Z\,\mathbb E_{Y\mid Z,Q}[r].
\tag{2}
$$

$D_i$ mô tả nhóm Vision $i$ có thể thay đổi biểu diễn ảnh theo hướng nào. $e_l$ đo reward hiện tại nhạy với những hướng nào dưới cách đọc ảnh của Text. E2 phân biệt ba nguyên nhân có thể làm tín hiệu chọn Vision kém tin cậy.

1. **Lệch thang và nhiễu.** Gradient qua decoder và giao diện thị giác có thể nhỏ hoặc dao động mạnh khi tới ViT. Đo độ lặp lại và thử chuẩn hóa, tăng rollout. Độ sâu mạng tự nó chưa chứng minh gradient suy hao.
2. **Pha loãng theo token.** Trong lời giải dài, nhiều token có thể ít phụ thuộc vào ảnh. So bước học từ toàn chuỗi với bước từ token nhạy ảnh và token ngẫu nhiên khớp vị trí.
3. **Điểm mù do cách đọc ảnh.** Nếu ViT chưa tách được một chi tiết mới, LLM có thể bỏ qua hướng đặc trưng cần học. Khi các cột của $D_i$ gần trực giao với $e_l$, nhóm có thể thay đổi biểu diễn ảnh đáng kể mà hầu như không nhận tín hiệu. Thêm rollout tại cùng checkpoint có thể chỉ ước lượng chính xác hơn một gradient gần 0.

### 1.3. Một tín hiệu yếu, hai quyết định khác nhau

> **Câu hỏi nghiên cứu.** Khi không replay, làm sao chọn đúng vùng Vision cần cập nhật và bảo vệ nếu việc sửa Vision dễ gây quên, còn rollout từ Text có thể đánh giá sai chính các vùng đó?

**Điều cần học.** Một hướng thị giác chưa được LLM khai thác có thể trở nên hữu ích sau khi Text thích nghi. Thay nhóm Text được học thử rồi chấm lại cùng ứng viên Vision. Kiểm tra chiều ngược vì thay Vision cũng có thể làm lộ một cách đọc mới. Khôi phục điểm đầu và cho hai nhánh học chung để xác nhận lợi ích.

**Điều cần giữ.** Một đặc trưng vẫn cần cho câu hỏi cũ có thể không ảnh hưởng đến reward mới. Trước khi rời mỗi task, lưu độ nhạy theo nhóm của hành vi và biểu diễn ảnh. Dùng chúng để giới hạn bước và thử xếp hạng rủi ro, rồi kiểm tra bằng mức quên thật trên dữ liệu đánh giá độc lập.

**Giới hạn.** Nếu cả ViT lẫn LLM đều không tạo ra hướng cập nhật hữu ích trong các phép thử, thăm dò hai chiều có thể vẫn bỏ sót đặc trưng cần học. Nếu lịch sử không dự báo được mức quên, chưa có cơ sở dùng nó để chọn ticket an toàn hơn.

V6 dùng verifier sẵn có của task, không cần nhãn thị giác phụ hay quy tắc riêng cho từng bộ dữ liệu. Các giả thuyết trên VLM vẫn cần được kiểm chứng.

## 2. Vị trí trong nghiên cứu liên quan

**Thông tin và cách sử dụng ảnh.** [Schrodi và cộng sự](https://arxiv.org/abs/2404.07983) nghiên cứu chênh lệch thông tin ảnh–caption trong mô hình tương phản. Trong mô hình sinh, [Zhang và cộng sự](https://arxiv.org/abs/2610.23983) ghi nhận cách LLM sử dụng token ảnh có thể thay đổi dù kết quả probing của vision encoder tương đối ổn định. [VEPO](https://arxiv.org/abs/2606.03937) khai thác độ nhạy thị giác ở cấp token khi học bằng RL. Các công trình này tạo động lực cho câu hỏi về độ phủ tín hiệu. Chúng chưa chứng minh việc thay đối tác ở cấp nhóm tham số sẽ có ích trong thiết lập đang xét.

**Chọn tham số.** [GraSP](https://arxiv.org/abs/2002.07376) nghiên cứu bảo toàn dòng gradient khi pruning, [RigL](https://proceedings.mlr.press/v119/evci20a.html) điều chỉnh cấu trúc thưa dựa vào gradient, còn [Gradient-based Parameter Selection](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhang_Gradient-based_Parameter_Selection_for_Efficient_Fine-Tuning_CVPR_2024_paper.pdf) dùng gradient để chọn trọng số tinh chỉnh. [Multiple Ticket Hypothesis](https://arxiv.org/html/2602.01599v1) cho thấy nhiều mask ngẫu nhiên nhỏ có thể học tốt trong RLVR trên mô hình ngôn ngữ. Điều đó thúc đẩy E3 đo riêng độ trải của Learn và Forget trên ViT, vì kết quả trên LLM chưa cho biết hai độ trải này trong VLM.

**Học liên tục đa phương thức.** [AIM](https://arxiv.org/abs/2604.14779) phân tích bất đối xứng giữa các thành phần VLM và rủi ro tại projector. [CPO](https://arxiv.org/abs/2607.04364) kiểm soát thay đổi tham số khi học liên tục bằng RLVR không replay. [Seeing is Not Necessary](https://arxiv.org/html/2612.06700v1) ghi nhận tác động của đóng băng Vision nhỏ hơn đóng băng LLM trong thiết lập của họ. E1 vì vậy kiểm tra cả việc đóng băng ViT lẫn chỉ mở giao diện. Điểm cần làm rõ là khi nào việc can thiệp vào đúng cặp Vision–Text có ích và liệu thông tin lịch sử về biểu diễn có giúp phân biệt rủi ro quên ở cùng mức học hay không.

## 3. Ticket hữu ích phải giúp học mới và giữ kiến thức cũ

### 3.1. Thiết lập

Xét chuỗi task có ranh giới đã biết. Tại task hiện tại, thuật toán chỉ dùng dữ liệu train hiện tại, verifier, checkpoint và thống kê tổng hợp theo nhóm được tích lũy từ các task đã kết thúc. Không dùng lại ảnh, câu hỏi, rollout, nhãn hay đặc trưng của task trước. Khi suy luận chỉ dùng một VLM, không cần mã task.

Ticket $(V,L)$ là hai tập nhóm trọng số Vision và Text được phép cập nhật. Những nhóm ngoài ticket vẫn tham gia suy luận. Mỗi nhóm gồm các channel MLP rời nhau trong một tầng. Một channel gồm hàng chiếu vào, cột chiếu ra và các hàng gate, up tương ứng với gated MLP. Ghép theo thứ tự cố định trước khi xem dữ liệu. Giữ attention, embedding, chuẩn hóa, merger và projector cố định trong cấu hình chính. Thử riêng giao diện để xác định khi nào không gian ứng viên này bỏ sót nút thắt.

Cho $c_g$ là số trọng số thực của một nhóm và $c(V)+c(L)\le K$. Gọi $\mathcal A_H$ là $H$ bước học thật từ cùng checkpoint và cùng trạng thái optimizer ban đầu, bao gồm sinh lại rollout, giới hạn cập nhật và ngẫu nhiên huấn luyện $\xi$. Giá trị học trên task hiện tại là

$$
U_H(V,L)=\mathbb E_{\xi}\left[J\big(\mathcal A_H(\theta_0,V,L;\xi)\big)\right].
\tag{3}
$$

Ở đây $J$ đo reward kỳ vọng trên các prompt độc lập của task hiện tại. Đánh giá riêng điểm giải mã theo giao thức benchmark. Chân trời $H$ đo năng lực thích nghi ngắn hạn. Phải đo thêm ở cuối task và cuối chuỗi trước khi kết luận về lợi ích lâu dài.

### 3.2. Đổi nhóm Vision có lợi với lựa chọn Text nào?

Giữ phần chung $B_V,B_L$ của hai mask. Gọi $v_0,l_0$ là hai nhóm đang có và $v_1,l_1$ là hai nhóm đề xuất thay vào, với $c_{v_0}=c_{v_1}$ và $c_{l_0}=c_{l_1}$. Đặt $U_{ab}=U_H(B_V\cup\{v_a\},B_L\cup\{l_b\})$.

| | Text gốc $l_0$ | Text thay thế $l_1$ |
|---|---:|---:|
| Vision gốc $v_0$ | $U_{00}$ | $U_{01}$ |
| Vision thay thế $v_1$ | $U_{10}$ | $U_{11}$ |

Mỗi ô được huấn luyện từ cùng điểm đầu. Chỉ thay quyền cập nhật. Đổi chéo trọng số đã học xong có thể đo độ tương thích giữa hai trạng thái nhưng không tái tạo quỹ đạo mà một mask khác đã tạo ra. Theo [thiết kế thí nghiệm nhân tố](https://arxiv.org/abs/1211.2481), tương tác của hai thay thế là

$$
I_H=(U_{11}-U_{01})-(U_{10}-U_{00}).
\tag{4}
$$

$I_H$ đo mức thay đổi giá trị của việc đổi Vision khi thay đối tác Text. Viết lại theo thứ tự ngược cho cùng kết quả, do đó (4) không cho biết chiều nào làm phát sinh tín hiệu trước. Phép thử có thứ tự ở §5 đảm nhiệm câu hỏi này.

Đặc biệt, nếu $U_{10},U_{01}\le U_{00}<U_{11}$, phương pháp chỉ nhận từng thay thế khi thấy cải thiện ngay sẽ bỏ qua cặp tốt. Đặt $C_H=(U_{00}-U_{10})+(U_{00}-U_{01})$. Khi cả hai thay thế riêng đều thua, $C_H$ là tổng lợi ích phải hy sinh nếu xét riêng từng thay thế. Từ (4),

$$
G_H=U_{11}-U_{00}=I_H-C_H.
$$

**Trong trường hợp này, thay cả cặp cải thiện reward mới khi và chỉ khi $I_H>C_H$.** Ngay cả khi biết chính xác $I_H$, xếp hạng theo tương tác vẫn có thể chọn sai nếu chi phí hy sinh khác nhau giữa các cặp. Để kiểm tra riêng khả năng học, so reward tuyệt đối của bốn phương án và báo cả $U_{11}-U_{01}$ lẫn $U_{11}-U_{10}$ để thấy giá trị của mỗi bên.

### 3.3. Hai kết quả của cùng một quyết định cập nhật

Tại task $k$ với mask $m=(V,L)$, đặt $\theta_H^m=\mathcal A_H(\theta_0,V,L;\xi)$. Dùng cùng quy tắc sinh và thang reward $[0,1]$ trước và sau cập nhật trên từng task. Định nghĩa

$$
\begin{aligned}
\mathrm{Learn}_H(m)&=U_H(m)-J_k(\theta_0),\\
\mathrm{Forget}_H(m)&=\frac{1}{k-1}\sum_{s<k}
\left[J_s(\theta_0)-\mathbb E_\xi J_s(\theta_H^m)\right],\quad k>1.
\end{aligned}
\tag{4a}
$$

Learn cao hơn là học mới tốt hơn. Forget thấp hơn là giữ kiến thức tốt hơn, giá trị âm cho biết cải thiện trên task cũ. Đây là mức thay đổi trong **một lần chuyển task**. Ở task đầu chỉ có Learn. Mức quên tích lũy trong cả chuỗi được đo riêng bằng (17). Trong pilot, $J_s$ của task cũ chỉ được bộ đánh giá tính sau khi các quyết định đã khóa. Không dùng (4a) để truy vấn dữ liệu cũ trong quá trình học.

So một lựa chọn $m$ với đối chứng $b$ bằng $\Delta L=\mathrm{Learn}_H(m)-\mathrm{Learn}_H(b)$ và $\Delta F=\mathrm{Forget}_H(m)-\mathrm{Forget}_H(b)$. Có hai cách cải thiện có ý nghĩa ở cùng ngân sách.

| Kết luận được phép | Điều kiện trên học mới | Điều kiện trên quên |
|---|---|---|
| Học thêm mà mức quên không tăng quá dung sai | $\Delta L\ge\tau_L$ | $\Delta F\le\delta_F$ |
| Giảm quên ở mức học mới không kém đáng kể | $\Delta L\ge-\delta_L$ | $\Delta F\le-\tau_F$ |

$\tau_L,\tau_F$ là mức cải thiện đáng quan tâm. $\delta_L,\delta_F$ là mức suy giảm tối đa có thể chấp nhận trên trục kia. So cả chênh lệch và độ bất định ở §7.8. Nếu học thêm nhưng cũng quên nhiều hơn mức chấp nhận, báo rõ đánh đổi. Nếu muốn kết luận hai mức học **tương đương**, khoảng bất định của $\Delta L$ phải nằm trọn trong $[-\delta_L,\delta_L]$. Thiếu bằng chứng về khác biệt chưa đủ để kết luận tương đương.

$G_H$ của §3.2 chính là $\Delta L$ khi so cặp mới với cặp gốc. Các kết quả về $I_H$ trong §4–5 giải thích một phần của $\Delta L$. Chúng không cho biết dấu của $\Delta F$. Đó là lý do mỗi ô của cùng phép thử cần hai kết quả và một cơ chế kiểm tra rủi ro độc lập với rollout hiện tại.

## 4. Khi nào đổi cách Text đọc ảnh làm lộ một nhóm Vision hữu ích?

### 4.1. Cơ sở lý thuyết cho phép thăm dò ở Gap 2

Xét tập đang được phép học $S$ và nhóm $j$ đang bị đóng băng. Viết tọa độ thay đổi của chúng là $x,y$ với gốc $(0,0)$ tại checkpoint hiện tại. Xét trước trường hợp $S$ thuộc Text và $j$ thuộc Vision. Sau đó đổi vai để kiểm tra phản hồi từ Vision. Phân tích này chỉ xét lợi ích học mới, còn rủi ro quên được xét ở §5.8. Đặt

$$
p_S=\nabla_x J(0,0),\quad p_j=\nabla_y J(0,0),\quad
K_{jS}=\nabla^2_{yx}J(0,0).
$$

**Mệnh đề 1.** Giả sử $J$ trơn bậc ba với các đạo hàm bị chặn trong lân cận đang xét, $p_j=0$, cập nhật bằng gradient ascent đồng thời trên reward kỳ vọng với learning rate $\eta$ và ma trận tiền điều kiện đối xứng xác định dương cố định, tách khối $P_S,P_j$. Với $H$ cố định khi $\eta\to0$, đặt $c=K_{jS}P_Sp_S$. Ta có

$$
\nabla_yJ(\eta P_Sp_S,0)=\eta c+O(\eta^2),
\tag{5}
$$

và lợi ích thật sau $H$ bước khi thêm $j$ vào tập đang học là

$$
\boxed{
J(\theta_H^{S\cup j})-J(\theta_H^S)
=\frac{H(H-1)(2H-1)}{3}\,\eta^3 c^\top P_jc+O_H(\eta^4).
}
\tag{6}
$$

Nếu $c\ne0$, hiệu ứng dương với $H\ge2$ và $\eta$ đủ nhỏ. Khi $H=1$, lợi ích bằng 0 chính xác. Đặc biệt, cả gradient riêng của $j$ lẫn tương tác vô hướng $p_j^\top K_{jS}p_S$ đều có thể bằng 0 nhưng nhóm vẫn đáng được đưa vào vòng thử.

*Chứng minh.* Ký hiệu $x_k,y_k$ là trạng thái học chung và $\bar x_k$ là trạng thái khi chỉ học $S$. Các bước tại thời điểm $k$ đều lấy gradient trước khi thay đổi bất kỳ khối nào. Khai triển quanh gốc và cộng truy hồi với $k\le H$ cho

$$
\begin{aligned}
x_k&=k\eta P_Sp_S+O_H(\eta^2),\\
y_k&=\binom{k}{2}\eta^2P_jc+O_H(\eta^3),\\
x_k-\bar x_k&=\binom{k}{3}\eta^3P_SK_{Sj}P_jc+O_H(\eta^4).
\end{aligned}
$$

Dòng hai cộng các bước $\eta P_j(k\eta c+O_H(\eta^2))$. Dòng ba trừ hai truy hồi của $S$ rồi cộng tác động ngược $\eta P_SK_{Sj}y_k$ tới bậc ba. Tại $(\bar x_H,0)$, hai gradient là $p_S+O_H(\eta)$ và $H\eta c+O_H(\eta^2)$. Dùng Taylor cho dịch chuyển $(x_H-\bar x_H,y_H)$ và $K_{Sj}=K_{jS}^\top$. Hai hệ số đóng góp ở bậc ba là $\binom H3$ và $H\binom H2$. Tổng của chúng cho (6).

Hạng thứ nhất trong tổng vừa nêu mô tả phản hồi từ nhóm mới về tập $S$. Nó xuất hiện từ bước thứ ba. Với hai bước, lợi ích đến từ việc $j$ thực sự được cập nhật ở bước thứ hai. Vì thế hai bước là mức tối thiểu trong mô hình này để sàng lọc, còn thí nghiệm với $H\ge3$ mới kiểm tra được tác động ngược trong quỹ đạo dài hơn.

### 4.2. Phạm vi và phản ví dụ khi gradient nhỏ

Có ba giới hạn cần đưa thẳng vào thiết kế.

**Thêm nhóm và thay nhóm.** Công thức (6) so với việc giữ $j$ đóng băng. Một nhóm khác cùng chi phí có thể đem lại lợi ích lớn hơn. Đó là lý do cần bốn phương án ở (4).

**Gần 0 và bằng 0.** Xét một họ bài toán có $p_j=\eta b$ với $b$ bị chặn và các điều kiện trơn đồng đều. Ký hiệu $\langle u,v\rangle_j=u^\top P_jv$. Cùng phép cộng truy hồi cho hệ số của $\eta^3$ trong chênh lệch reward bằng

$$
H\langle b,b\rangle_j+
H(2H-1)\langle b,c\rangle_j+
\frac{H(H-1)(2H-1)}3\langle c,c\rangle_j.
\tag{7}
$$

Cụ thể, $y_k$ nhận thêm $k\eta^2P_jb$, $x_k-\bar x_k$ nhận thêm $\binom k2\eta^3P_SK_{Sj}P_jb$ và gradient cuối theo $y$ có thêm $\eta b$. Hạng chéo có thể âm. Ví dụ $J=0{,}5+x-0{,}4\eta y+xy$ gần gốc với $P_S=P_j=1$. Sau một bước, gradient theo $y$ đổi từ $-0{,}4\eta$ sang $0{,}6\eta$. Độ lớn tăng nhưng mở cả hai ngay từ đầu làm reward sau hai bước thấp hơn chỉ mở $x$ một lượng $0{,}08\eta^3+0{,}08\eta^5$.

**Động lực thực.** Hai khối Hessian liên hệ qua phép chuyển vị, nhưng $K_{VL}P_Lp_L$ và $K_{LV}P_Vp_V$ phụ thuộc hai hướng cập nhật khác nhau. Không yêu cầu cả hai cùng lớn. Nếu cả hai gradient đều đúng bằng 0 và optimizer không có trạng thái thúc đẩy, $J=0{,}5+\lambda xy$ tại gốc cho thấy mở đúng cặp vẫn đứng yên. Hệ số trong (6) không tự chuyển sang GSPO với Adam, clipping, các bước ngẫu nhiên hoặc $H$ rất lớn. Tín hiệu bậc ba còn có thể nhỏ hơn nhiễu. Những giới hạn này thúc đẩy một phép đo dùng bước thật và một vòng xác nhận độc lập.

## 5. Hiệu chuẩn theo từng nhánh và bảo vệ đặc trưng ảnh

Chia ngân sách Vision và Text trước khi xếp hạng để tránh loại ViT chỉ vì lệch thang (§5.1). Thử các nhóm Vision bị xếp thấp với những lựa chọn Text khác nhau, rồi khôi phục điểm đầu để kiểm tra bằng học chung (§5.2–5.6). Giới hạn thay đổi theo độ nhạy lịch sử trong cả bước thử và bước thật (§5.8). Thăm dò hai chiều là một cách tìm tín hiệu bị bỏ sót. E2 kiểm tra cả những cách đơn giản hơn như chuẩn hóa hay tăng rollout.

### 5.1. Giảm ảnh hưởng của lệch thang khi tạo ticket ban đầu

Chia train hiện tại theo cụm ảnh gốc hoặc bài toán gốc, giữ các biến thể trong cùng cụm.

| Phần | Công dụng |
|---|---|
| $D_0$ | Tạo mask gốc và phân tầng nhóm ứng viên |
| $D_1$ | Sinh các bước thử trên bản sao |
| $D_2$ | Chấm bước đề xuất trên prompt độc lập để sàng lọc |
| $D_3$ | Học lại từng cặp bằng RLVR sau khi khóa danh sách |
| $D_4$ | Chọn checkpoint trên ảnh chưa dùng cho bốn bước trên |

Tập test dành riêng cho bộ đánh giá. Sau khi khóa ticket, chỉ dùng lại phần train được phép theo giao thức của pilot hoặc thí nghiệm xác nhận. Mọi nhánh bắt đầu từ cùng trọng số, trạng thái optimizer, lịch learning rate và giới hạn thay đổi. Ghép lịch prompt và seed khi phù hợp. Sau khi trọng số phân kỳ, sinh rollout mới theo từng chính sách.

Dùng tọa độ $x_g=(\theta_g-\bar\theta_g)/\sigma_g$ với $\bar\theta$ là điểm đầu task và $\sigma_g$ là căn trung bình bình phương trọng số nhóm của checkpoint gốc, có sàn dương cố định. Cả gradient và bước khi lấy tích vô hướng phải ở cùng hệ tọa độ. Chia ngân sách $K_V+K_L=K$ trước khi so bộ chọn. Ở mỗi nhánh, trên một nửa $D_0$ tạo bước optimizer dự kiến cho từng nhóm, chấm bằng tích vô hướng với gradient reward của nửa còn lại, đổi vai rồi lấy trung bình. Chọn theo điểm trên chi phí, ưu tiên dương, để tạo $(V_0,L_0)$. Khi không đủ nhóm có điểm dương, các vị trí thăm dò còn lại được bốc thăm phân tầng với cùng quy tắc ở các đối chứng. Việc xếp thấp ở bước này không cấm thử nhóm ở giai đoạn sau.

### 5.2. Thử xem giá trị của một nhóm có đổi theo đối tác không

Chọn một vị trí Vision có nhóm gốc $v_0$ và ứng viên $v_1$, một vị trí Text có nhóm gốc $l_0$ và các ứng viên $l_j$. Giữ nguyên lõi $B=(B_V,B_L)$ sau khi bỏ hai vị trí đang xét khỏi mask. Để đo Vision → Text, lần lượt dùng $S_a=B\cup\{v_a\}$ với $a=0,1$. Ở cả hai lần, **toàn bộ lựa chọn tại vị trí Text đang xét đều tạm đóng băng trong bước đầu**.

1. Tạo bản sao tại $\theta_0$. Thực hiện một bước học chính sách trên $S_a$ bằng $D_1$ để thu $\theta_1^a$.
2. Sinh rollout mới ở $\theta_1^a$. Tính bước chung thứ hai $d_{S_a}$ và bước dự kiến $u_{j|a}$ của từng lựa chọn Text, gồm cả $l_0$, bằng cùng một lần lan truyền ngược. Tính cả tiền điều kiện, learning rate và bán kính bảo vệ. Chưa ghi các bước Text ứng viên vào checkpoint.
3. Đặt $\bar\theta_2^a=\theta_1^a+d_{S_a}$. Trên $D_2$ sinh rollout ở $\bar\theta_2^a$ và tính

$$
Q_{j|a}=\left\langle\nabla_{l_j}J(\bar\theta_2^a),u_{j|a}\right\rangle .
\tag{8}
$$

Chấm tại $\bar\theta_2^a$ để phản ánh việc bước chung thứ hai cũng vừa được thực hiện. Nếu gradient theo $j$ là $L_j$-Lipschitz dọc bước thử, Taylor cho

$$
\left|J(\bar\theta_2^a+u_{j|a})-J(\bar\theta_2^a)-Q_{j|a}\right|
\le \tfrac12 L_j\|u_{j|a}\|^2 .
\tag{9}
$$

Đây là cận có điều kiện theo các bước đã đề xuất. Trong thiết lập (6) ở $H=2$, giá trị chính là $2\eta^3 c^\top P_jc+O(\eta^4)$ và phần dư (9) là $O(\eta^4)$. Nếu mở $j$ ngay từ đầu cũng tạo bước đầu bằng 0, trạng thái optimizer được xử lý nhất quán và việc mở $j$ không thay đổi bước chung, phép so trùng với hai bước học đồng thời. Trong các trường hợp khác, (8) đo hiệu ứng mở trễ một bước. Bắt buộc kiểm tra lại ứng viên khi mở cả hai từ đầu. Nếu global clipping phụ thuộc mask, cố định hệ số chung trong sàng lọc, khôi phục clipping thật lúc xác nhận và báo độ lệch.

**Phép thử trực tiếp cho Vision.** Ở chiều Text → Vision, đặt $S_b=B\cup\{l_b\}$ rồi chấm các lựa chọn Vision theo đúng ba bước trên. Không chuyển trọng số thử từ chiều này sang chiều kia.

### 5.3. Tách gradient dùng để học và gradient dùng để đo

Dùng mục tiêu [GSPO](https://arxiv.org/html/2507.18071v2) cùng optimizer của quá trình huấn luyện để tạo $d$ và $u$. Ước lượng (8) sử dụng [policy gradient](https://proceedings.neurips.cc/paper_files/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html) của reward kỳ vọng. Với $n$ prompt, $m\ge2$ chuỗi lấy mẫu độc lập cho mỗi prompt,

$$
\hat p_j=\frac1n\sum_{i=1}^n\frac1m\sum_{b=1}^m
(r_{ib}-\bar r_{i,-b})\nabla_j\log\pi_\theta(Y_{ib}\mid I_i,Q_i).
\tag{10}
$$

$\bar r_{i,-b}$ là trung bình reward các chuỗi khác của cùng prompt, dừng gradient qua baseline. Dùng tổng log xác suất của chuỗi theo đúng phân phối sinh, gồm nhiệt độ và quy tắc dừng. Với hỗ trợ ổn định, điều kiện đổi đạo hàm và kỳ vọng, cùng dữ liệu chấm độc lập với bước đề xuất, $\langle\hat p_j,u_{j|a}\rangle$ không chệch cho (8). Không coi gradient surrogate đã clipping hoặc chuẩn hóa độ dài là đạo hàm chính xác của (1). Dùng gradient đó làm đối chứng rẻ hơn.

Ước lượng không chệch của từng điểm vẫn có thể cho thứ hạng sai khi so nhiều nhóm. Báo tỷ lệ prompt có phương sai reward khác 0, tương quan giữa hai lần chia ảnh, độ lặp lại nhóm dẫn đầu và độ ổn định của thay thế. Nếu vẫn không có tín hiệu khi đạt trần lấy mẫu, ghi nhận thiếu tín hiệu và giữ phương án gốc trong vòng xác nhận.

### 5.4. Thăm dò hai chiều để tìm ứng viên bị rollout bỏ sót

Mỗi vị trí có thể gồm một bó nhóm MLP để thay được một phần đáng kể của ngân sách. Tại mỗi nhánh, lấy một bó trong mask gần ngưỡng được chọn, sau đó lấy ngẫu nhiên các bó rời nhau ngoài mask có cùng chi phí. Phân tầng theo độ sâu và điểm ban đầu, dành ít nhất nửa số bó cho phần dưới trung vị ngoài mask. Cố định các bó trước khi tính (8). Nếu kích thước channel khác nhau, ghép với nhóm cùng kích thước trong cùng nhánh và làm tròn xuống đến mức chung khả thi.

Gọi $i=1,\ldots,n_V$ và $j=1,\ldots,n_L$ là các bó ngoài mask. Ký hiệu $Q^L_{j|i}$ là điểm của Text $l_j$ khi Vision $v_i$ được mở trước, $Q^V_{i|j}$ là điểm theo chiều ngược lại. Chỉ số 0 luôn là lựa chọn gốc. Tính hai hiệu số

$$
\begin{aligned}
R^{V\to L}_{ij}
&=(Q^L_{j|i}-Q^L_{0|i})-(Q^L_{j|0}-Q^L_{0|0}),\\
R^{L\to V}_{ij}
&=(Q^V_{i|j}-Q^V_{0|j})-(Q^V_{i|0}-Q^V_{0|0}).
\end{aligned}
\tag{11}
$$

Dòng đầu hỏi liệu việc đổi Vision có làm cán cân giữa hai lựa chọn Text nghiêng về $l_j$ hay không. Việc trừ lần thứ hai loại ảnh hưởng cộng chung của một nhóm vốn đã mạnh với cả hai đối tác. Nếu từng điểm $Q$ ước lượng sai khác với lợi ích mở trễ thật nhiều nhất $\epsilon$, sai số của mỗi hiệu số so với tương tác **mở trễ** tương ứng không quá $4\epsilon$ theo bất đẳng thức tam giác. $\epsilon$ bao gồm sai số lấy mẫu và phần dư (9). Cùng cận $4\epsilon$ áp dụng cho giá trị lớn hơn giữa hai chiều nếu cận ban đầu đúng đồng thời cho mọi ô. Do đó nếu cặp dẫn đầu về tương tác mở trễ thật cách cặp thứ hai hơn $8\epsilon$, phép sàng lọc sẽ giữ được nó. Đây là điều kiện đủ về độ phân giải của phép đo. Liên hệ giữa điểm một chiều và $I_H$ khi mở cả cặp từ đầu đòi hỏi thêm giả thiết, được xét ở §5.5.

Hiệu chuẩn lại trên mask gốc chỉ quan sát được cách đọc do những nhóm đã mở tạo ra. Thử cả nhóm Text ngoài mask giúp đánh giá cùng ứng viên Vision với cách đọc khác. Chiều ngược lại kiểm tra xem Vision có làm lộ nhóm Text hữu ích hay không. Chia $D_2$ thành hai phần bằng nhau theo cụm ảnh. Lấy trung bình hai điểm ước lượng và ghi riêng dấu của từng phần. Đề cử cặp có $\max\{\widehat R^{V\to L}_{ij},\widehat R^{L\to V}_{ij}\}$ lớn nhất. Một chiều có thể đủ để khởi động cả quá trình. Giữ nguyên chỉ số $(i,j)$, giải hòa theo thứ tự đã bốc trước. Kể cả khi điểm lớn nhất âm, thử cặp đứng đầu trong thí nghiệm với số lần thử cố định. Ghi riêng trường hợp toàn bộ tín hiệu bằng 0. So với xếp theo giá trị $Q$ chưa lấy hiệu và xếp từng nhánh độc lập để lượng hóa chi phí của việc ưu tiên tương tác.

Có $P=n_V+n_L+2$ lượt thử, tính cả hai lựa chọn gốc. Một lượt tạo bước cho mọi ứng viên ở nhánh nhận bằng một lần backward tại bước hai, rồi chấm tất cả bằng một lần backward trên $D_2$ nếu đủ bộ nhớ. Số lượt tăng tuyến tính theo tổng số bó được thử ở hai nhánh. Bảng điểm và chi phí ghép cặp vẫn có $n_V n_L$ phần tử. Việc lấy gradient cho nhóm ngoài mask có thể tốn gần bằng lan truyền ngược toàn mô hình.

**Biến thể khi có nhiều vị trí.** Có thể thử đồng thời nhiều phép thay cùng nhánh với các dấu $a_s$ độc lập, đều trên $\{-1,+1\}$, dấu dương dùng nhóm mới và dấu âm giữ nhóm gốc. Gọi $Y_j(a)$ là chênh lệch điểm giữa nhóm nhận mới và cũ. Với hai mask bù nhau trên các vị trí thử, đổi biến $a\mapsto-a$ cho

$$
\mathbb E[a_s(Y_j(a)-Y_j(-a))]
=\mathbb E[Y_j\mid a_s=1]-\mathbb E[Y_j\mid a_s=-1].
$$

Đây là tác động trung bình trên các lựa chọn còn lại. Một cặp chỉ tốt trong cấu hình hiếm có thể bị trung bình che lấp. Nếu dùng biến thể này, phải chấm lại các ứng viên tốt nhất trong cùng lõi $B$ trước khi học chung. Cấu hình chính chỉ đổi một vị trí mỗi nhánh.

### 5.5. Khi nào mở trễ dự báo được tương tác của bốn phương án học chung?

Vì sao phản ứng Vision sau khi đổi Text có thể dự báo kết quả nếu cho cả hai học từ đầu? Nếu bước Vision đầu tiên thực sự bằng 0, giữ nhóm đó đóng băng một bước không làm thay đổi trọng số. Hai quỹ đạo trùng nhau qua bước hai nếu trạng thái optimizer và bước của các nhóm còn lại cũng trùng nhau. Khi tín hiệu ban đầu nhỏ nhưng có hướng, Vision đã có thể thay đổi cách Text học ngay từ bước kế tiếp. Cần tính cả tác động này.

#### Mệnh đề 2. Quan hệ cho từng chiều

Xét chiều Text → Vision trong (11). Với một đề cử cụ thể, đánh lại chỉ số 0 cho bó gốc và 1 cho bó mới ở mỗi nhánh. Đặt $S_b=B\cup\{l_b\}$ với $b\in\{0,1\}$. Bó Vision $v_a$ là bên nhận tín hiệu. Giữ các giả thiết của (6) và (7), gồm gradient ascent xác định trên cùng $J$, bước nhỏ, $H$ cố định, tiền điều kiện dương tách khối cố định giữa các mask và các cận trơn đồng đều. Giả sử **cả bó Vision gốc lẫn bó thay thế** có gradient ban đầu $p_a=\eta b_a$ với $b_a$ bị chặn. Đây là giả thiết về một họ bài toán khi $\eta\to0$.

Gọi $c_{a|b}=K_{v_a S_b}P_{S_b}p_{S_b}$ là hệ số bậc nhất của thay đổi gradient Vision do phần được mở trước. Dùng $\langle u,w\rangle_a=u^\top P_{v_a}w$, $\|u\|_a^2=\langle u,u\rangle_a$ và phép lấy hiệu bốn ô $\Delta f=f_{1|1}-f_{0|1}-f_{1|0}+f_{0|0}$. Đặt

$$
A=\Delta\langle b_a,c_{a|b}\rangle_a,\qquad
D=\Delta\|c_{a|b}\|_a^2,\qquad
\alpha_H=\frac{H(2H-1)}3 .
\tag{11a}
$$

$A$ phản ánh việc thay đối tác làm tín hiệu mới thuận hay nghịch với hướng Vision đã có. $D$ phản ánh sự thay đổi về cường độ bình phương của tín hiệu mới. Cả hai đều là hiệu bốn ô và có thể âm. Với điểm chính xác $R=R^{L\to V}$ và tương tác học chung $I_H$ ở (4),

$$
\boxed{
\begin{aligned}
R &=\eta^3(3A+2D)+O(\eta^4),\\
I_H &=\alpha_H\eta^3\big[3A+(H-1)D\big]+O_H(\eta^4).
\end{aligned}}
\tag{11b}
$$

*Chứng minh.* Trong phép thử mở trễ, sau bước đầu ở $S_b$, bước đề xuất cho Vision là $u_{a|b}=\eta^2P_{v_a}(b_a+c_{a|b})+O(\eta^3)$. Sau hai bước ở $S_b$ và trước khi ghi bước Vision, gradient dùng để chấm là $\eta(b_a+2c_{a|b})+O(\eta^2)$. Nhân hai biểu thức theo (8) cho

$$
Q^V_{a|b}=\eta^3\big[\|b_a\|_a^2+
3\langle b_a,c_{a|b}\rangle_a+2\|c_{a|b}\|_a^2\big]+O(\eta^4).
$$

Lấy $\Delta$ triệt tiêu hạng chỉ phụ thuộc $a$ và cho dòng đầu của (11b). Khi mở cả hai từ đầu, áp dụng (7) cho lợi ích thêm $v_a$ vào từng $S_b$. Trong $\Delta$, giá trị khi chỉ học $S_b$ triệt tiêu theo $a$, còn $H\|b_a\|_a^2$ triệt tiêu theo $b$. Hai hạng còn lại cho dòng thứ hai. Đổi vai hai nhánh cho kết quả tương ứng với $R^{V\to L}$ nếu hai lựa chọn Text thỏa điều kiện về gradient.

#### Ba dự đoán có thể kiểm tra

**1. Khi nhánh nhận hoàn toàn chưa có tín hiệu**, $p_0=p_1=0$ nên $A=0$ và

$$
I_H=\frac{H(H-1)(2H-1)}6\,R+O_H(\eta^4).
\tag{11c}
$$

Hệ số dương với $H\ge2$. Trên một tập cặp hữu hạn cùng thỏa giả thiết, thứ tự tương tác được giữ nếu khoảng cách giữa các điểm sau nhân hệ số lớn hơn tổng độ lớn hai phần dư. Khi chỉ ứng viên mới có gradient 0 còn nhóm gốc có gradient mạnh, không thể viện dẫn (11c) cho cả bốn ô.

**2. Khi tín hiệu chỉ gần 0**, sai khác sau khi đưa về cùng thang là

$$
\frac{I_H}{\alpha_H}-R=(H-3)\eta^3D+O_H(\eta^4).
\tag{11d}
$$

| Số bước cùng học | Tương tác ở bậc dẫn đầu sau khi chia cho $\alpha_H\eta^3$ | Dự đoán cho phần sai khác trong (11d) |
|---|---|---|
| 2 | $3A+D$ | $-\eta^3D$ |
| 3 | $3A+2D$ | Triệt tiêu ở bậc ba |
| 4 | $3A+3D$ | $+\eta^3D$ |

Đặc biệt, **$I_3=5R+O(\eta^4)$**. Mốc ba bước cho phép kiểm tra quy luật về độ lớn. Nó không mặc định là chân trời có reward tốt nhất. Nếu $D$ thay đổi nhiều giữa các cặp, thứ hạng tại bước hai và bước bốn có thể đảo ngay cả với điểm đo chính xác.

**3. Xếp đúng tương tác vẫn có thể chọn sai ticket.** Theo §3.2, lợi ích ròng là $G_H=U_{11}-U_{00}=I_H-C_H$. Một cặp có thể phối hợp tốt nhưng phải bỏ hai nhóm gốc quá hữu ích. Vì vậy pilot đo riêng quan hệ giữa $R$ và $I_H$, giữa điểm đề cử và $G_H$, rồi đo mức lợi ích mất do bỏ sót ứng viên trước khi xác nhận.

Mệnh đề 2 áp dụng cho **từng chiều đủ điều kiện**. Quy tắc lấy cực đại hai chiều ở §5.4 vẫn là giả thuyết thực nghiệm. Gradient kỳ vọng bằng 0 cũng không đảm bảo bước Adam bằng 0 dưới nhiễu rollout, momentum hay weight decay. Mục 7.5 tách phép kiểm tra lý thuyết khỏi phép đo trên optimizer thật. Thuật toán giữ nguyên điểm (11), không cần ước lượng Hessian hoặc tính $A,D$ để chọn mask.

### 5.6. Xác nhận bằng quỹ đạo học chung

Khóa danh sách bốn phương án ở §3.2 với $(v_1,l_1)$ là cặp vừa đề cử. Khôi phục $\theta_0$ và trạng thái optimizer riêng cho từng phương án. Huấn luyện cả hai nhánh ngay từ bước đầu trong $H$ bước trên $D_3$. Chấm mỗi checkpoint bằng reward trung bình trên $D_4$ với cùng số rollout mỗi prompt. Quy tắc gốc chọn giá trị cao nhất, ưu tiên ít thay thế hơn khi hòa rồi dùng thứ tự đã định. Khóa cả lựa chọn gốc và biến thể §5.8 trước đánh giá. Mỗi lần chạy triển khai chỉ giữ trọng số và trạng thái optimizer của phương án thắng theo quy tắc đã định, tiếp tục số bước còn lại với mask đã khóa. Một phương án đóng băng thêm chỉ được đưa vào biến thể mà tất cả đối chứng có cùng số lựa chọn.

| Thứ tự | Trạng thái được giữ | Quyết định |
|---|---|---|
| Chọn sớm | Checkpoint đầu task, mask gốc và các bó thay thế | Ấn định ngân sách, phần chung và không gian tìm kiếm |
| Thử Vision → Text rồi Text → Vision | Bảng điểm (8), bỏ trọng số học thử | Đề cử một cặp dựa vào (11) |
| Xác nhận | Bốn checkpoint sau $H$ bước, có thể lưu tuần tự | Dùng $D_4$ chọn giữa giữ, đổi riêng và đổi cả cặp |
| Học tiếp | Một checkpoint và mask thắng | Hoàn tất task, lưu thống kê bảo vệ rồi bỏ các bản thử |

Ngoài tạo mask gốc, chi phí gồm $2P$ bước thử, $P$ lần chấm có gradient, $4H$ bước xác nhận và bốn lần đánh giá trên $D_4$. Có $H$ bước xác nhận được dùng tiếp. So với một lần học duy nhất, phần dư huấn luyện là $2P+3H$ bước nếu cùng kích thước batch, chưa kể các lần chấm. Thực tế phải cộng token sinh, forward, backward, bộ nhớ, sao chép trạng thái và chi phí thống kê. Không suy ra tăng tốc từ tỷ lệ tham số được mở.

### 5.7. Bảo đảm nào đến từ vòng xác nhận?

Xét riêng quy tắc lấy reward mẫu cao nhất ở §5.6. Điều kiện theo các checkpoint đã học xong trước khi mở $D_4$. Gọi $\mu_m$ là reward kỳ vọng của checkpoint $m$ và $\hat m$ là lựa chọn từ $M$ checkpoint. Với reward trong $[0,1]$ và $n$ cụm đánh giá độc lập cùng phân phối, mỗi cụm đóng góp một trung bình có trọng số bằng nhau, bất đẳng thức Hoeffding và chặn hợp cho xác suất ít nhất $1-\delta$,

$$
\max_{m\le M}\mu_m-\mu_{\hat m}
\le 2\sqrt{\frac{\log(2M/\delta)}{2n}}.
\tag{12}
$$

Thật vậy, trên biến cố mọi trung bình mẫu lệch kỳ vọng không quá một nửa vế phải, so hai trung bình thật qua hai trung bình mẫu và dùng tính cực đại của lựa chọn. Có thể dùng chung prompt giữa các checkpoint. Nhiều lời giải của cùng ảnh không làm tăng số cụm độc lập. Nếu reward có miền khác, dùng cận xác định trước từ verifier để đổi thang.

Để thấy giới hạn của kết quả, gọi $\mathcal F$ là thư viện mask khả thi, $\mathcal M$ là danh sách được thử. Với giá trị trung bình qua cả ngẫu nhiên huấn luyện ở (3),

$$
\max_{\mathcal F}U_H-U_H(\hat m)=
\underbrace{\max_{\mathcal F}U_H-\max_{\mathcal M}U_H}_{\Delta_{\rm miss}}
+\underbrace{\max_{\mathcal M}U_H-U_H(\hat m)}_{\Delta_{\rm select}}.
\tag{13}
$$

$\Delta_{\rm miss}$ là phần mất do bỏ sót ứng viên, $\Delta_{\rm select}$ là phần mất do chọn sai trong danh sách. Cận (12) kiểm soát phần chọn sai **cho các checkpoint thực tế**. Muốn áp dụng trực tiếp cho $U_H$ cần lặp độc lập cả huấn luyện và đánh giá, lấy mỗi lần lặp làm một quan sát. Chấm nhiều ảnh cho một seed không xử lý được phương sai huấn luyện. Phần bỏ sót ở (13) đo chất lượng đề cử cho học mới. Cả (12) và (13) đều không chặn mức quên. E3 đo trực tiếp hai kết quả của mask thắng bằng (4a).

### 5.8. Giới hạn thay đổi ở nhóm từng nhạy với hành vi hoặc biểu diễn ảnh

Reward mới có thể không phản ánh việc mất một chi tiết ảnh mà câu hỏi cũ cần. Vì vậy, ta lưu độ nhạy của hành vi cho cả hai nhánh và bổ sung độ nhạy của biểu diễn ảnh riêng cho Vision. Trước khi rời task $k$, đo trên mọi nhóm, kể cả nhóm đóng băng,

$$
\begin{aligned}
w^\pi_{k,g}&=c_g^{-1}\mathbb E
\|\nabla_{x_g}\log\pi_k(y_t\mid I,Q,y_{<t})\|^2,\\
w^Z_{k,g}&=c_g^{-1}\mathbb E
\|\nabla_{x_g}\langle u,Z^*(I)\rangle\|^2 \quad (g\in\mathrm{Vision}).
\end{aligned}
\tag{14}
$$

Lấy đều một token hợp lệ $t$ trên mỗi chuỗi sinh. Chuẩn hóa các token đầu ra ViT về chuẩn đơn vị, chia mỗi tầng cho căn số token rồi ghép các tầng đưa vào LLM thành $Z^*$. Các phần tử $u$ độc lập nhận $\pm1$ đồng xác suất. Vì $\mathbb E[uu^\top]=I$, dòng hai đo bình phương chuẩn Frobenius của Jacobian biểu diễn trên mỗi tham số, kể cả hướng LLM hiện ít đọc.

Chia từng loại độ nhạy cho trung bình có trọng số $c_g$ trong nhánh tương ứng, với sàn dương. Lưu trung bình qua task thành $\Omega_g^\pi,\Omega_g^Z$, dùng 0 khi chưa có lịch sử hoặc khi không áp dụng. Sau mỗi bước thử và bước thật, chiếu dịch chuyển tính từ đầu task về miền

$$
\|x_g\|_2\le\frac{\rho\sqrt{c_g}}{\sqrt{1+\Omega_g^\pi+\Omega_g^Z}}.
\tag{15}
$$

Dùng bước **sau khi chiếu** trong (8). Qua các task chỉ cần lưu tối đa hai số trung bình mỗi nhóm và bộ đếm task. Phép chiếu tác động ngay vào bước dự kiến và quỹ đạo thực. So ba cấu hình lồng nhau gồm bán kính chung, chỉ dùng độ nhạy hành vi và thêm độ nhạy ảnh. Nhóm có độ nhạy cao cũng có thể chứa hướng thay đổi vô hại, còn tương tác giữa nhiều nhóm có thể bị bỏ qua.

**Giả thuyết về dự báo rủi ro.** Cùng một thay đổi hành vi nhỏ trên task mới có thể đi kèm những dịch chuyển ảnh rất khác nhau. Để thử xem thông tin lịch sử có bổ sung giá trị, tại checkpoint của mask $m$ ghi ba đại lượng có thể tính mà không xem task cũ.

$$
T_0(m)=\frac1K\sum_{g\in V\cup L}\|x_g\|^2,\quad
T_\pi(m)=\frac1K\sum_{g\in V\cup L}\Omega^\pi_g\|x_g\|^2,\quad
T_Z(m)=\frac1K\sum_{g\in V}\Omega^Z_g\|x_g\|^2.
\tag{15a}
$$

$T_0$ đo độ lớn bước tích lũy từ đầu task. $T_\pi$ và $T_Z$ nhấn mạnh các nhóm từng nhạy về hành vi và biểu diễn. $T_Z$ dùng độ nhạy trung bình của nhóm, không phải dịch chuyển thực trên ảnh cũ. Ở bước cố định và cùng phân bổ nhánh, E3 so khả năng xếp hạng mức quên của từng đại lượng, của $T_\pi+T_Z$ và của điểm rollout. Tổng hai chỉ số dùng đúng chuẩn hóa của (15), là một giả thuyết có thể bị bác bỏ.

**Hai quy tắc chọn trên cùng bốn checkpoint.** Giữ nguyên quyết định theo reward của §5.6 để đo riêng tác dụng của thăm dò. Khóa trước một biến thể sử dụng lịch sử để kiểm tra liệu có thể giữ kiến thức cũ tốt hơn trong cùng ngân sách. Gọi $\widehat U_4^{D_4}(m)$ là reward xác nhận tại bước 4. Với biến thể này, lập tập

$$
\mathcal M_{\rm close}=\left\{m\in\mathcal M:
\widehat U_4^{D_4}(m)\ge
\max_{a\in\mathcal M}\widehat U_4^{D_4}(a)-\delta_L\right\}.
\tag{15b}
$$

Chọn trong tập này mask có $T_\pi+T_Z$ thấp nhất, hòa thì ưu tiên reward cao hơn rồi áp dụng quy tắc §5.6. Nếu không có lịch sử thì dùng quy tắc gốc. Báo kích thước $\mathcal M_{\rm close}$ và tỷ lệ biến thể thực sự đổi lựa chọn. Nếu tập này hầu hết chỉ có một mask, phép so hai quy tắc chưa đánh giá được chất lượng của chỉ dấu rủi ro. Áp dụng cùng hai quy tắc cho cả V6 và đối chứng hiệu chuẩn lại. Không cần thêm quỹ đạo để ra quyết định ở bước 4. Dùng cùng cách tại chân trời $H$ khác nếu đã khóa trước.

Dung sai trên $D_4$ chỉ giới hạn chênh lệch **reward mẫu**. Nếu dùng biến thể này, vế phải (12) tăng thêm $\delta_L$ do không nhất thiết lấy cực đại mẫu. Không quy sự gần nhau trên $D_4$ thành tương đương về Learn thật. Chỉ công nhận lợi ích của biến thể khi nó giảm Forget mà vẫn đạt điều kiện về Learn trên đánh giá độc lập. Nếu thành phần $T_Z$ không thêm thông tin so với $T_\pi$ và $T_0$, không kết luận rằng đã nhận diện được rủi ro riêng của Vision.

## 6. Kiểm tra trên mô hình nhỏ — Khi nào thăm dò phát hiện hoặc bỏ sót nhóm hữu ích?

### 6.1. Xây dựng bài toán

Xét ảnh mang dấu $X\in\{-1,+1\}$, đáp án đúng là $X$. Vision trả về $Z_v(X)=X(1,v_0,\ldots,v_m)$. Text dự đoán $+1$ với xác suất $1/2+X(J-1/2)$, trong đó

$$
J=\tfrac12+0{,}05v_0+0{,}04l_0+
0{,}03\sum_{j=1}^{m}l_j+\kappa v_{i^*}l_{j^*}.
\tag{16}
$$

Biểu thức này thực hiện được từ $Z_v$ vì tọa độ đầu bằng $X$ và mỗi tọa độ còn lại bằng $Xv_i$. Trong miền đang xét các xác suất hợp lệ và reward đúng sai có kỳ vọng $J$. Cặp chỉ số $(i^*,j^*)$ nằm trong $\{1,\ldots,m\}^2$. Khởi tạo tất cả tham số bằng 0. Mỗi mask được mở đúng một tọa độ Vision và một tọa độ Text. Cập nhật đồng thời hai bước, mỗi bước cộng $0{,}1$ lần dấu gradient kỳ vọng, quy ước dấu của 0 bằng 0. Chọn cập nhật theo dấu để dễ tính tay và kiểm tra ngoài giả thiết optimizer của (6).

Điểm ban đầu xếp $v_0,l_0$ cao nhất ở hai nhánh. Khi học trên cặp đó, mọi $v_i,l_j$ ngoài mask đều giữ nguyên ở 0. Trên **toàn bộ đường học này**, reward và mọi đạo hàm bậc nhất đều giống nhau với mọi cặp ẩn. Từng nhóm Vision ngoài mask có gradient 0. Từng nhóm Text ngoài mask có gradient $0{,}03$.

**Mệnh đề 3.** Giả sử cặp ẩn phân phối đều và bộ chọn chỉ quan sát reward kỳ vọng cùng gradient kỳ vọng bậc nhất trên đường học gốc, không có thông tin phụ về chỉ số ẩn. Với $\kappa=0{,}9$, một danh sách chứa tối đa $k$ cặp ngoài mask có xác suất chứa cặp tốt nhất sau hai bước không quá $\min(1,k/m^2)$.

*Chứng minh.* Quan sát không phụ thuộc cặp ẩn nên danh sách, kể cả khi dùng thêm ngẫu nhiên độc lập, cũng không phụ thuộc cặp ẩn. Điều kiện theo danh sách, xác suất chứa cặp ẩn bằng kích thước danh sách chia cho $m^2$. Bảng dưới cho thấy cặp ẩn là nghiệm tốt nhất duy nhất. Mệnh đề áp dụng cả khi hiệu chuẩn nhiều lần trên cùng quỹ đạo. Nó không áp dụng cho bộ chọn có quyền đo Hessian, thử hướng ngoài mask hoặc khai thác thêm cấu trúc trọng số biết trước.

### 6.2. Một thay đổi có kiểm soát phá được sự nhập nhằng

Cho $l_{j^*}$ học trước, lúc đó $l_{j^*}=0{,}1$. Gradient của $v_{i^*}$ chuyển thành $0{,}1\kappa$ và bước dự kiến của nó bằng $0{,}1$. Sau bước Text thứ hai, gradient để chấm ứng viên này bằng $0{,}2\kappa$. Do đó $Q^V_{i^*|j^*}=0{,}02\kappa$. Lựa chọn gốc $v_0$ có điểm như nhau với mọi Text. Khi mở $l_0$ trước, tất cả ứng viên Vision ngoài mask vẫn có điểm 0. (11) bằng $0{,}02\kappa$ ở đúng cặp ẩn theo chiều Text → Vision và bằng 0 cho mọi cặp khác. Thử theo chiều ngược lại đơn độc sẽ không phát hiện cặp này.

Để đảo chiều, thay duy nhất số hạng $0{,}03\sum_j l_j$ bằng $0{,}03\sum_i v_i$. Bây giờ cần để Vision phát tín hiệu trước. Bảng báo **mức tăng reward so với checkpoint ban đầu** sau khi huấn luyện lại từng ô. Khi đổi một nhánh, ta dùng thành viên của cặp ẩn ở nhánh đó.

| Chiều phát tín hiệu | $\kappa$ | Giữ cả hai | Chỉ đổi Vision | Chỉ đổi Text | Đổi cả hai | Điểm sàng lọc lớn nhất |
|---|---:|---:|---:|---:|---:|---:|
| Text → Vision | 0,1 | **0,018** | 0,008 | 0,016 | 0,008 | 0,002 |
| Text → Vision | 0,9 | 0,018 | 0,008 | 0,016 | **0,024** | 0,018 |
| Vision → Text | 0,1 | **0,018** | 0,014 | 0,010 | 0,008 | 0,002 |
| Vision → Text | 0,9 | 0,018 | 0,014 | 0,010 | **0,024** | 0,018 |

Ở hàng thứ hai, giữ cặp gốc được $0{,}2(0{,}05+0{,}04)=0{,}018$. Thay đúng cặp được $0{,}2(0{,}03)+0{,}1(0{,}2)(0{,}9)=0{,}024$. Các cặp ngoài mask khác chỉ nhận $0{,}006$. Cả hai thay thế riêng đều thua cặp gốc. Trong cả hai hàng đầu, $C_2=(0{,}018-0{,}008)+(0{,}018-0{,}016)=0{,}012$. Ở hàng thứ nhất, $I_2=0{,}002$ nên đổi cặp mất $0{,}010$. Ở hàng thứ hai, $I_2=0{,}018$ nên đổi cặp được thêm $0{,}006$. Việc $I_2$ trùng với điểm sàng lọc trong ví dụ này đến từ dạng song tuyến tính và cập nhật theo dấu đã chọn. Hai hàng này giải thích vì sao cần giữ cặp từ lúc phát hiện đến lúc thử, đồng thời luôn để phương án gốc cạnh tranh.

### 6.3. Khi nhiều cặp cùng làm phát sinh tín hiệu

Ví dụ trên đo khả năng nhận ra một cặp ẩn duy nhất. Để kiểm tra việc xếp hạng, xét ba lựa chọn Vision A, B, C có cùng gradient ban đầu và cùng chi phí thay thế, đi cùng một lựa chọn Text mới. Trong [phản ví dụ đầy đủ](/Users/nnminh322/Desktop/personal/Continual/vlm/review_proposal_v6.md#L61), reward là hàm affine theo từng nhánh khi nhánh kia cố định. Vì vậy (8) đo chính xác lợi ích mở trễ. Dùng gradient kỳ vọng chính xác với $\eta=0{,}05$. Mọi giá trị trong bảng đều chia cho $\eta^3$ và làm tròn.

| Cặp | Điểm lớn nhất giữa hai chiều | $I_2$ | $I_3$ | $I_4$ | $G_2$ | $G_4$ |
|---|---:|---:|---:|---:|---:|---:|
| A | 5,00 | **8,01** | 25,07 | 56,32 | **+1,01** | +42,31 |
| B | **6,48** | 6,48 | **32,48** | 91,46 | −0,52 | +77,46 |
| C | 5,92 | −0,09 | 29,52 | **111,56** | −7,09 | **+97,56** |

Ở bước hai, B được đề cử nhưng thua phương án gốc. Vòng xác nhận giữ phương án gốc và mất cơ hội dùng A. Ở bước ba, B dẫn đầu. Ở bước bốn, B giúp ích nhưng C tốt hơn. Cả hai thay thế riêng đều thua phương án gốc. Ba cặp có cùng $C_H$ ở mỗi mốc, nên đảo hạng đến từ động lực học. Điều này giải thích vì sao phải quan sát cả các cặp **không được đề cử** trong pilot.

### 6.4. Kiểm tra lại

[Mã kiểm tra V6](/Users/nnminh322/Desktop/personal/Continual/vlm/check_proposal_v6.py) dùng số hữu tỉ, $m=4$, duyệt 16 vị trí cặp ẩn, hai chiều và hai mức $\kappa$. Trong cả 64 cấu hình, cặp đề cử đúng vị trí ẩn và phương án thắng trong bốn ô trùng với nghiệm duyệt hết 25 mask. Với $m=4$, sàng lọc hai chiều đã cần 10 lượt. Lợi ích chi phí so với các cách tìm khác vẫn phải đo.

[Kiểm tra khai triển và phản ví dụ gần 0](/Users/nnminh322/Desktop/personal/Continual/vlm/check_bidirectional_tickets.py) đối chiếu hệ số (6) trong mô hình song tuyến tính. [Kiểm tra phản biện V5](/Users/nnminh322/Desktop/personal/Continual/vlm/check_review_v5.py) minh họa trường hợp ngoại suy từ Text làm mất ứng viên trước khi xác nhận.

[Mã kiểm tra cầu nối](/Users/nnminh322/Desktop/personal/Continual/vlm/check_bridge_v6.py) dùng một hàm bậc hai với lõi chung, hai lựa chọn mỗi nhánh và ma trận tiền điều kiện đường chéo dương. Mã dùng số hữu tỉ để kiểm tra các hệ số đến hết bậc ba trong (11b)–(11d) ở cả hai chiều, với gradient của nhánh nhận bằng 0 hoặc bằng $\eta b_a$ và $H=2,3,4$. [Mã kiểm tra đảo hạng](/Users/nnminh322/Desktop/personal/Continual/vlm/check_review_v6.py) duyệt tám mask của §6.3. Các kiểm tra đều đạt trên mô hình nhỏ. Có thể chạy lại tại thư mục chứa proposal.

~~~sh
python3 -B -W error check_proposal_v6.py
python3 -B -W error check_bridge_v6.py
python3 -B -W error check_review_v6.py
python3 -B -W error check_bidirectional_tickets.py
python3 -B -W error check_review_v5.py
~~~

Các phép tính trên dùng ví dụ có cấu trúc đã biết. Trên VLM, một đối tác có thể làm tăng nhiều điểm cùng lúc, tác động có thể xuất hiện muộn hơn hai bước và ước lượng gradient có phương sai lớn. Khi ấy truy vấn ngoài mask chỉ có giá trị nếu cải thiện độ phủ đủ để bù chi phí.

## 7. Pilot — Vision có dễ gây quên hơn và khó chọn đúng ticket hơn Text không?

**E1–E3 kiểm tra hai gap trước khi đánh giá giải pháp.** E1 so hậu quả của cập nhật từng nhánh. E2 đo độ tin cậy của tín hiệu dùng để chọn nhóm trong từng nhánh. E3 nối hai phép đo trên cùng ticket để xác định chọn sai ở Vision có gây tổn thất lớn hơn chọn sai ở Text hay không.

| Chẩn đoán | Câu hỏi phải trả lời | Đối chiếu quyết định |
|---|---|---|
| [E1 — Nguy cơ quên](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L552) | Ở cùng mức học mới, Vision có gây quên nhiều hơn Text? Khi nào mở ViT có ích? | So chỉ Vision, chỉ Text, cả hai và chỉ giao diện. Đo drift và điểm cũ riêng. |
| [E2 — Độ tin cậy của rollout](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L571) | Rollout có xếp sai Vision nhiều hơn Text? Sai do thang đo, nhiễu, token hay cách đọc ảnh? | So thứ hạng dự báo với lợi ích học thật khi giữ cố định nhánh kia. |
| [E3 — Hậu quả của chọn sai](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L602) | Nếu thay đúng nhóm, có thể học thêm bao nhiêu ở cùng mức quên, hoặc giảm quên bao nhiêu ở cùng mức học? | So riêng từng nhánh trong 25 mask, rồi kiểm tra danh sách đề cử và lựa chọn cuối. |

**H1–H3 kiểm tra giải pháp.** H1 đo sai số của phép thăm dò, H2 so với hiệu chuẩn lại sau hai bước học chung, H3 kiểm tra vai trò của đúng đối tác và đúng ảnh. Tại bước 4 và cuối task, báo Learn và Forget trên cùng checkpoint được chọn, có và không dùng lịch sử ở vòng xác nhận. Bước 2 và 3 dùng để phân tích cơ chế. Giữ dữ liệu cũ ngoài mọi quyết định huấn luyện.

### 7.1. Giao thức chung và ranh giới không replay

**Bối cảnh.** Dùng [Qwen3-VL-4B-Instruct](https://arxiv.org/abs/2511.21631) và [MRCL đã hiệu chỉnh](https://huggingface.co/datasets/MaolinLuo/MRCL/blob/main/README.md). Tạo một checkpoint tham chiếu bằng cách học MedBookVQA với mask gốc ở §5.1 và lưu thống kê (14). Từ checkpoint này, chạy hai nhánh thí nghiệm riêng, một chuyển sang Navigation và một sang We-Math2.0. Dùng cùng điểm đầu để tránh gộp ảnh hưởng thứ tự học với loại bài toán. Không đưa kết quả học Navigation vào lần thử We-Math2.0. Mỗi thí nghiệm chỉ cho phép thuật toán truy cập train của task mới, verifier, checkpoint và thống kê được phép. Cả hai dùng một thuật toán chung. Không suy ra nhãn phụ từ luật di chuyển, kiểu câu hỏi hay nội dung đáp án.

**Một thư viện cho mỗi task.** Dùng $D_0$ tạo mask gốc, cố định lõi và bốn bó thay thế mỗi nhánh theo §5.4 trước khi chạy so sánh. Thư viện $5\times5$ gồm một mask gốc, tám thay thế đơn và 16 thay thế đôi. Mỗi bộ chọn được tiếp cận cùng các nhóm. Pilot đo khả năng tìm cặp **bên trong thư viện**. Lặp với lõi và thư viện mới khi xác nhận để đánh giá độ phủ ngoài thư viện này.

| Thành phần | Cấu hình pilot đề xuất |
|---|---|
| Ngân sách | $K$ bằng 1% số trọng số MLP đủ điều kiện, $K_V=K/4$. Mỗi nhóm gần 32.768 trọng số. Mỗi bó thay khoảng 1/8 ngân sách nhánh, làm tròn để chi phí các lựa chọn trong cùng nhánh bằng nhau. Dùng $\rho=0{,}02$ và cùng thống kê bảo vệ |
| Chia dữ liệu | Dự kiến 480 cụm train khác nhau mỗi task. Dành lần lượt 64, 32, 64, 64, 64 cụm cho $D_0,\ldots,D_4$, thêm 64 cụm đo gradient $D_{\rm diag}$ và hai tập đánh giá $E_A,E_B$ mỗi tập 64 cụm. Mỗi lượt dùng một prompt đã khóa cho mỗi cụm |
| Đánh giá task cũ | Trước khi học MedBookVQA, bộ đánh giá tách 128 cụm ảnh độc lập thành $O_A,O_B$ mỗi phần 64 cụm. Không dùng chúng để huấn luyện, chọn ticket hay tính (14). Chấm bốn chuỗi mỗi prompt, giữ riêng test xác nhận cuối cùng |
| Học thử và học chung | 16 prompt mỗi bước optimizer, 8 rollout mới mỗi prompt. Nhiệt độ 0,8, top-p bằng 1, tối đa 2.048 token. Dùng hai batch $D_1$ cho thăm dò và bốn batch $D_3$ cho học chung. Đánh giá reward lấy mẫu trên $D_4,E_A,E_B$ với 4 chuỗi độc lập mỗi prompt |
| Trạng thái optimizer | Cùng khởi tạo AdamW đầu task và learning rate cố định $5\times10^{-6}$ trong bốn bước pilot, cùng quy tắc bảo vệ, clipping theo nhóm và weight decay giữa các mask. Khóa mọi trọng số ngoài mask kể cả tác động weight decay. Ghi chuẩn bước thực, tỷ lệ bị cắt và số prompt có reward khác nhau trong nhóm |
| Lặp lại | Ba seed ghép cặp cho mỗi task. Giữ cùng thư viện, chia cụm, thứ tự prompt và lịch seed giữa các phương pháp. Sau khi các policy khác nhau, sinh lại chuỗi theo từng policy. Mỗi seed lặp cả sàng lọc lẫn huấn luyện |

Đây là cấu hình thử nghiệm đề xuất, chưa phải kết quả chạy. [Script GSPO cục bộ](/Users/nnminh322/Desktop/personal/Continual/vlm/CPO/scripts/GSPO-CL-4B/gspo.sh) là điểm tham chiếu. Để đo đúng bốn bước, cần điều chỉnh lịch warmup, tần suất sinh rollout, khóa merger, giới hạn cập nhật theo mask và lưu đúng các mốc. Kiểm tra trên một batch rằng nhóm ngoài mask không dịch chuyển, đường gradient tới ViT còn hoạt động và khôi phục checkpoint tái tạo được bước đầu. Nếu số cụm độc lập thấp hơn dự kiến, báo quy mô thực và giữ các phần tách biệt.

**Bắt đầu nhỏ.** Đo bộ nhớ, thời gian, số prompt có phương sai reward và độ lặp lại gradient ở một lần chạy kỹ thuật trước khi khóa cấu hình. Nếu rollout đồng nhất hoặc bước thực bằng 0, kiểm tra verifier, mask, lịch học và số lần sinh lại. Báo tỷ lệ thiếu tín hiệu, giữ cả các prompt khó trong báo cáo.

**Khóa các quyết định trước khi mở kết quả.**

1. Chốt các nhánh E1, thư viện, seed, mốc đánh giá và các cấu hình được học dài. Từ $D_0,D_1,D_2$, lưu hai bảng điểm có hướng, các đề cử, cách ghép của H3 và danh sách bốn mask từng phương pháp. Giữ các bản sao phục vụ chẩn đoán ngoài luồng học.
2. Khôi phục cùng $\theta_0$ và trạng thái optimizer. Huấn luyện 25 mask trên $D_3$, ghi checkpoint ở bước 2, 3, 4. Trên $D_4$, mỗi bộ chọn chỉ thấy bốn phương án được phép. Khóa cả hai quyết định ở §5.8 và lưu dự báo rủi ro cho đủ 25 mask trước khi xem điểm đánh giá. Các dự báo ngoài danh sách bốn ô chỉ dùng cho E3. Dùng luồng ngẫu nhiên riêng cho sàng lọc, huấn luyện và chấm điểm.
3. Chốt danh sách E3 theo quy tắc định trước và học tiếp các nhánh này đến cuối task. Bộ đánh giá riêng chấm $\theta_0$ và các checkpoint bằng cùng prompt, thiết lập lấy mẫu và verifier của mỗi tập. Trên task mới chấm 25 mask ở bước 2, 3, 4. Trên task cũ chấm đủ 25 mask ở bước 4. Ở cuối task chấm lại cả hai tập cho mọi nhánh học dài. Không gửi bảng điểm, ảnh, đặc trưng hay gradient của task cũ về optimizer hoặc bộ chọn.
4. Chỉ sau khi khóa các quyết định huấn luyện mới phân tích $D_{\rm diag}$, các tập ảnh độc lập và các can thiệp E2, H3. Có thể dùng lại các cụm train hiện tại của bộ chọn sau khi đã khóa lựa chọn cho giai đoạn học dài, giữ $D_{\rm diag},E_A,E_B$ ngoài huấn luyện đến hết pilot. Kết quả thăm dò phục vụ thiết kế thí nghiệm xác nhận trên các tập khác.

**Chi phí của bảng tham chiếu.** Mỗi chuyển tiếp và seed cần $25\times4=100$ bước học chung và 75 lượt chấm task mới. Đo quên ở bước 4 thêm 25 lượt chấm task cũ, dùng lại các checkpoint. Với hai chuyển tiếp, ba seed, mỗi tập đánh giá có 128 cụm và bốn chuỗi mỗi cụm, riêng bảng này cần 600 bước học, 230.400 chuỗi chấm mới và 76.800 chuỗi chấm cũ. Ghi riêng chi phí chấm $\theta_0$, E1, E2, H1, H3, trích đặc trưng, ablation và các lần học dài. Khi triển khai V6, không cần duyệt cả bảng. Với $P=10,H=4$, phần dư là 32 bước học theo §5.6, cộng các lần chấm và tạo mask.

### 7.2. E1 — Ở cùng mức học mới, cập nhật Vision có gây quên nhiều hơn Text?

**So sánh chính cho Gap 1.** Đo $\mathrm{Forget}_{V\text{-only}}-\mathrm{Forget}_{T\text{-only}}$ ở cùng ngân sách và mức Learn tương đương. Hiệu dương đủ lớn và lặp lại ủng hộ bất đối xứng. So Vision + Text với chỉ Text để trả lời câu hỏi riêng về lợi ích mở ViT.

| Nhánh thử | Tham số được học | Câu hỏi được tách ra |
|---|---|---|
| Chỉ Text | Cấp $K$ cho LLM, ViT và giao diện cố định | Đóng băng ViT có đủ không? |
| Chỉ Vision | Cấp $K$ cho ViT, LLM và giao diện cố định | Sửa biểu diễn ảnh tự nó có giúp và gây quên bao nhiêu? |
| Vision + Text | Dùng mask gốc $K_V+K_L=K$ | Cùng một ngân sách, phân một phần cho Vision có lợi không? |
| Chỉ giao diện | Chỉ mở projector hoặc merger | Nút thắt có nằm giữa ViT và LLM không? |

Dùng cùng quy tắc chọn sớm ở §5.1 cho ba nhánh MLP để tránh nhầm lợi ích phân bổ với lợi ích bộ chọn. So thêm mask chung với bản sao chỉ khóa đúng phần Vision, giữ nguyên toàn bộ nhóm Text để đo lợi ích biên của mở ViT. Phép so này có ngân sách thực khác nhau nên báo tách khỏi đối chứng chỉ Text dùng đủ $K$. So thêm cặp V6 thực sự chọn với chỉ Text. Giữ chung checkpoint, số bước, lịch prompt, seed và quy tắc bảo vệ khi áp dụng được. Nếu giao diện có ít hơn $K$ trọng số hoặc thiếu thống kê lịch sử, ghi ngân sách thực và coi đây là đối chứng chẩn đoán. Chạy thêm cả bốn với cùng giới hạn dịch chuyển không dùng lịch sử để tách ảnh hưởng của (15).

**Hai phép so.** Đầu tiên, so cùng số bước tại $H=4$ và cuối task. Sau đó, ghi thêm các mốc 10%, 25%, 50% và 75% của lịch dài. Trên $E_A$ ghép các mốc gần nhau về Learn trong dung sai $\delta_L$, giải hòa theo số bước gần nhất, rồi kiểm tra lại Learn trên $E_B$ và đo chênh lệch Forget trên ảnh cũ. Đổi vai $E_A,E_B$. Báo cả độ phủ ghép, số bước và GPU-giờ. Không ngoại suy nếu hai miền Learn không giao nhau. Không chia Forget cho Learn khi Learn gần 0.

**Kiểm tra cơ chế.** Đo $d_Z=\mathbb E_I\|Z^*_{v_H}(I)-Z^*_{v_0}(I)\|^2$ trên ảnh cũ và mới ở từng mốc. Nếu có nhiều câu hỏi cho cùng ảnh, so mức giảm điểm giữa câu hỏi phụ cần chi tiết khác và câu hỏi phụ dùng cùng chi tiết với câu đã học. Giữ câu hỏi phụ ngoài huấn luyện, so hai nhánh ở cùng Learn và báo độ phủ. Phép đo này kiểm tra ảnh hưởng lan sang câu hỏi khác, còn Forget vẫn đo trên task cũ.

**Tránh loại Vision do chọn sai ticket.** Nếu chỉ Text thắng mask gốc, kiểm tra cả cặp V6 chọn và các lựa chọn hỗn hợp trong E3 trước khi kết luận. Trên đường học chung, chấm điểm cũ tại $(v_0,l_0),(v_H,l_0),(v_0,l_H),(v_H,l_H)$ với giao diện cố định. Khôi phục ViT cũ giúp tách đóng góp của trạng thái Vision. Đổi chéo trọng số không tái tạo đường học. Drift lớn tự nó chưa chứng minh quên.

### 7.3. E2 — Rollout có xếp sai ticket Vision nhiều hơn ticket Text?

**So sánh chính cho Gap 2.** Tại điểm đầu, chấm lại từng bó trên $D_{\rm diag}$ độc lập bằng tổng điểm nhóm ở §5.1 chia cho tổng chi phí. Giữ Text $j$ cố định, tính tương quan hạng Spearman giữa điểm Vision $S^V_i$ và $\mathrm{Learn}_4(i,j)$ ngoài mẫu của năm lựa chọn Vision. Đảo vai cho Text rồi lấy trung bình theo đối tác trong từng nhánh. Nếu $\rho_V-\rho_T$ âm và lặp lại ở cùng chi phí, rollout xếp Vision kém chính xác hơn. Nếu mọi điểm bằng nhau hoặc thứ hạng thực không lặp lại, báo chưa phân định được.

| Giải thích | Can thiệp có kiểm soát | Quan sát phân biệt |
|---|---|---|
| Lệch thang | So xếp hạng chung theo chuẩn gradient, chuẩn hóa theo tầng và phân bổ riêng theo nhánh. Ghi tỷ lệ trọng số Vision được chọn | Khôi phục phân bổ và lợi ích sau chuẩn hóa cho thấy thang đo giải thích được một phần sai lệch |
| Nhiễu lấy mẫu | Giữ nguyên policy và prompt, dùng 4, 8 rồi 16 rollout lồng nhau, lặp hai luồng ngẫu nhiên độc lập | Độ cùng hướng, độ lặp lại thứ hạng và reward ngoài mẫu cùng tăng khi lấy thêm mẫu |
| Tín hiệu bị pha bởi token ít phụ thuộc ảnh | Trên cùng chuỗi đã sinh, so gradient toàn chuỗi với một đối chứng chỉ giữ token nhạy ảnh | Giảm nhiễu chỉ có ý nghĩa khi bước được đề xuất giúp tăng reward trên ảnh đúng |
| Điểm mù do cách đọc | Thay nhóm Text được học trước, giữ nguyên phần chung và mọi lựa chọn Vision. Đảo chiều để kiểm tra phản hồi | Phản ứng lặp lại với đúng đối tác, không được tái tạo chỉ bằng tăng rollout ở điểm đầu, đồng thời dự báo lợi ích khi cùng học |

**Đo hướng và bước thật.** Trên $D_{\rm diag}$, tách nhiễu sinh chuỗi trên cùng prompt khỏi biến thiên giữa hai nửa ảnh. Báo chuẩn gradient theo căn số trọng số, cosine giữa hai ước lượng độc lập, cosine giữa bước sau optimizer và gradient reward độc lập, cùng độ trùng nhóm dẫn đầu. Vector có chuẩn 0 được ghi riêng. Lặp phép đo với một bước gradient có tiền điều kiện cố định và một bước AdamW, ghi cả độ dài bước. So hướng ở cùng chuẩn dịch chuyển khi khả thi. Trên một bó gốc và một bó ngoài mask đã bốc trước mỗi nhánh, áp dụng riêng từng bước trên bản sao, đo reward mới và mức quên trên dữ liệu đánh giá. Đổi hướng chưa đủ chứng minh hướng mới tốt hơn.

**Đối chứng token.** Giữ nguyên tiền tố đã sinh, đo độ thay đổi log xác suất từng token khi thay ảnh bằng một ảnh khác tương thích về số token. Thử giữ một phần tư token nhạy nhất và so với cùng số token chọn ngẫu nhiên khớp vị trí trong chuỗi. Giữ cùng advantage và so ở cùng chuẩn bước. Phép lọc này có thể tạo gradient chệch và bỏ sót chính bằng chứng chưa được đọc. Nó chỉ dùng để kiểm tra giả thuyết pha loãng, không dùng để tạo nhãn hoặc chọn ticket chính.

**Đo độc lập mức tín hiệu ban đầu.** Với mỗi chiều, chia $D_{\rm diag}$ thành hai nửa theo cụm. Trên từng nửa $r=1,2$, dùng (10) tại checkpoint đầu và tại các trạng thái sau bước thứ nhất của $S_b$. Trên tọa độ chuẩn hóa ở §5.1, đặt

$$
d^{(r)}_{a|b}=\hat p^{(r)}_a(\theta_1^b)-\hat p^{(r)}_a(\theta_0),\quad
s_a=\langle\hat p^{(1)}_a(\theta_0),\hat p^{(2)}_a(\theta_0)\rangle,\quad
t_{a|b}=\langle d^{(1)}_{a|b},d^{(2)}_{a|b}\rangle .
$$

Tích giữa hai nửa độc lập tránh cộng phương sai vào bình phương chuẩn như khi dùng cùng một ước lượng hai lần. Các tích có thể âm do nhiễu. Dùng $\bar t_a=(t_{a|0}+t_{a|1})/2$ cho mỗi cặp. Quy ước thăm dò gọi tín hiệu ban đầu là yếu tương đối khi $\bar t_a>0$ và $0\le s_a\le\bar t_a$. Báo riêng nhóm cả hai lựa chọn nhận đều yếu, chỉ ứng viên mới yếu và các trường hợp khác. Khi $\bar t_a\le0$ hoặc $s_a<0$, ghi chưa đủ độ phân giải cho lựa chọn đó. Báo kết quả trên toàn bộ 16 cặp trước khi phân nhóm, kể cả các cặp chưa xác định. Nếu nhóm cả hai yếu vắng mặt, pilot chưa kiểm tra được giả thiết mạnh nhất của §5.5 trên VLM.

Đây là phân tầng quan sát được, không xác nhận $p_a=0$ hay chứng minh $p_a=\eta b_a$. Đo thêm độ lặp lại của phản ứng khi **đổi đối tác** bằng tích giữa hai nửa của $d_{a|1}-d_{a|0}$. Nếu cùng lõi $B$ đã tạo ra mọi thay đổi, phản ứng với hai đối tác sẽ gần nhau. Dùng các phép đo này để phân tích sau khi khóa lựa chọn, không thêm tín hiệu đầu vào cho V6.

**Theo dõi cùng một ticket.** Với mỗi cặp được kiểm tra ở H3, nối điểm ban đầu, phản ứng sau đổi đối tác, lợi ích khi học chung từ đầu, hiệu ứng tráo ảnh và Forget. Chỉ diễn giải điểm mù do cách đọc ảnh khi các bằng chứng này phù hợp trên cùng cặp. Nhóm có tín hiệu yếu nhưng làm giảm điểm cũ thuộc phân tích bảo vệ của E3. Hai hiện tượng có thể cùng xuất hiện.

Trên ảnh mới, phân tích thêm dịch chuyển $h=Z_{v_H}(I)-Z_{v_0}(I)$ theo hướng gradient đầu vào $e_l(I,Q)$ trong (2). Khi hướng này lặp lại được trên rollout độc lập và có chuẩn khác 0, tính $h_\parallel=e_l(e_l^\top h)/\|e_l\|^2$ và $h_\perp=h-h_\parallel$. Ghi bình phương chuẩn của hai phần theo từng câu hỏi và kiểm tra xem chúng có dự báo được Forget ngoài mẫu tốt hơn tổng drift hay không. Phép chiếu chỉ mô tả độ nhạy bậc nhất tại một trạng thái và một câu hỏi. Không gán mọi $h_\perp$ cho tri thức cũ.

### 7.4. E3 — Chọn sai ở Vision có gây tổn thất lớn hơn chọn sai ở Text?

**Đơn vị so sánh.** Gắn mỗi ô $(i,j)$ của bảng $5\times5$ với $(L_{ij},F_{ij})=(\mathrm{Learn}_4,\mathrm{Forget}_4)$ và dự báo đã khóa. Giữ Text cố định khi đổi Vision và ngược lại. Với mỗi nhánh, lấy bó rollout xếp đầu làm mốc. Tìm mức Learn cao nhất khi Forget không tăng quá $\delta_F$ so với mốc, rồi tìm mức Forget thấp nhất khi Learn không giảm quá $\delta_L$. Chênh lệch với mốc đo cơ hội bị bỏ lỡ trên từng trục. So Vision với Text, tách theo task và seed.

**Đo biến thiên thật.** Với $Y$ lần lượt là Learn và Forget, báo khoảng tứ phân vị, các hiệu số ghép cặp và điểm của từng seed. Để tách khác biệt ổn định giữa mask khỏi nhiễu, với hai lựa chọn $i,i'$ ở cùng $j$, tính $d^Y_{ii'|j}=Y_{ij}-Y_{i'j}$. Đo lại cùng hiệu số trên hai seed khác nhau và hai nửa ảnh tách biệt, dùng $E_A,E_B$ cho Learn và $O_A,O_B$ cho Forget. Trung bình tích hai hiệu số độc lập ước lượng bình phương chênh lệch kỳ vọng khi giữ nguyên thư viện và checkpoint. Làm tương tự cho Text. Báo cả giá trị âm do nhiễu, độ lặp lại dấu và số cặp có đủ độ phân giải. Không coi mọi hiệu số dùng chung hàng, cột hoặc checkpoint là độc lập.

**Chỉ đánh giá sau khi khóa quyết định.** Với cả hai phép tìm trên, dùng hai seed và $E_A,O_A$ chọn phương án tham chiếu, kiểm lại cả điều kiện lẫn lợi ích trên seed còn lại và $E_B,O_B$. Đổi vai hai nửa và luân phiên seed. Báo cả ước lượng âm do nhiễu. Khi so rủi ro ở cùng Learn, yêu cầu tương đương theo §3.3. Vẽ mặt phẳng Learn–Forget và báo số cặp chưa đủ độ phân giải. Bộ chọn không được xem điểm cũ.

**Có thể dự báo quên khi không replay không?** Trên các cặp ở cùng mức học, kiểm tra thứ tự rủi ro của $T_0,T_\pi,T_Z,T_\pi+T_Z$, điểm rollout và các thành phần drift đo trên **ảnh mới**. Báo mức phù hợp của thứ hạng, tỷ lệ dự báo đúng dấu chênh lệch Forget và kết quả thật của hai quy tắc §5.8. Với Vision, đối chiếu $T_\pi+T_Z$ với $T_\pi$ để tách giá trị của tín hiệu ảnh. Drift trên ảnh cũ chỉ để diễn giải cơ chế. Không dùng nó làm đặc trưng dự báo. Khóa công thức và ngưỡng trước khi mở điểm cũ, rồi thử lại trên thư viện và chuyển tiếp chưa dùng để xây giả thuyết.

**Theo dõi đến cuối task.** Khóa trước một bảng con $2\times2$ gồm cặp gốc, một cặp bốc thăm ngoài mask và hai thay thế đơn tương ứng. Học dài cả bốn ô, các nhánh E1, phương án thắng theo hai quy tắc của V6 và của đối chứng hiệu chuẩn lại. Dùng thêm một cặp ngẫu nhiên đã khóa nếu chưa có trong các nhánh trên. Gộp các quỹ đạo trùng hệt, giữ cùng lịch và tổng số bước theo cấu hình tham chiếu của task. Không chọn tập học dài theo điểm cũ hoặc bảng đánh giá mới. Dùng các ô bốc trước để kiểm tra độ bền của khác biệt giữa mask, còn các ô do bộ chọn chọn để so kết quả triển khai. Không suy rộng số đo cuối task của tập con cho cả 25 mask.

**Tách chi phí theo dõi dài.** Với $M_{k,s}$ đường học phân biệt được giữ lại ở chuyển tiếp $k$, seed $s$, số bước học thêm là $\sum_{k,s} M_{k,s}(H_{\rm end,k}-4)$. Chẳng hạn, nếu dùng mốc 600 bước của script tham chiếu, riêng bốn ô bốc trước ở hai chuyển tiếp và ba seed đã cần thêm 14.304 bước. Có thể thực hiện phần này thành lượt riêng với danh sách đã khóa. Nếu chỉ hoàn thành lượt ngắn, giới hạn kết luận ở phản ứng ban đầu và chưa kết luận về giữ kiến thức cuối task.

**Xác định cơ hội bị mất ở đâu.** Lặp hai phép so trên với mốc chỉ Text, rồi với mốc hiệu chuẩn lại. Đối chiếu toàn bộ 25 mask, bốn mask từng bộ chọn đề cử và checkpoint cuối cùng được chọn ở bước 4. Nếu lợi ích biến mất từ 25 xuống 4, xem lại sàng lọc. Nếu mất từ 4 xuống 1, xem lại xác nhận và chỉ dấu rủi ro. Nếu không tìm thấy cơ hội trong 25 mask, kết luận chỉ áp dụng cho thư viện và chân trời đã thử.

### 7.5. H1 — Từ phản ứng mở trễ đến quỹ đạo học chung

**Phân biệt hai phép kiểm tra.** Với mô hình xác định ở §6.4, dùng cùng tiền điều kiện cố định trong cả hai lịch và kiểm tra phần dư (11b)–(11d). Trên VLM, kiểm tra chính là độ lặp lại và thứ hạng dưới GSPO với AdamW. Ở bước đầu với trạng thái mới, phần thích nghi của [AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html) có độ lớn theo từng tọa độ tỷ lệ với $|g|/(|g|+\epsilon)$ ngoài phần weight decay. Vì thế hệ số 5 là mốc đối chiếu cho mô hình lý tưởng. Không dùng sai lệch khỏi 5 để tự bác bỏ điểm mù trên VLM.

**Tách hai nguồn sai số tại bước 2.** Chỉ với cặp V6 đã đề cử, chạy lại phép thử ở §5.2 theo từng chiều trên hai batch đầu của $D_3$, với cùng lịch seed và cùng quy tắc clipping theo nhóm như đường học chung. Chấm lại $Q$ bằng rollout mới trên $D_{\rm diag}$ để có $\widehat R_{\rm diag}$. Lần này áp dụng từng bước $u_{a|b}$ vào bản sao sau bước chung thứ hai. Dùng $E_A,E_B$ chấm bốn trạng thái mở trễ cho từng chiều và lấy hiệu bốn ô $\widehat I^{\rm delay}_2$. Báo cả hai thành phần của đẳng thức

$$
\widehat I_2-\widehat R_{\rm diag}
=\underbrace{(\widehat I_2-\widehat I^{\rm delay}_2)}_{\delta_{\rm schedule}}
+\underbrace{(\widehat I^{\rm delay}_2-\widehat R_{\rm diag})}_{\delta_{\rm score}}.
$$

$\delta_{\rm schedule}$ cho thấy thay đổi do cập nhật ngay từ bước một, gồm cả tác động lên các rollout tiếp theo. $\delta_{\rm score}$ phản ánh sai số khi dùng tích vô hướng để chấm bước mở trễ. Cả hai đều chịu nhiễu lấy mẫu. Đây là so sánh trực tiếp về reward, khác với phần dư đã chia cho $\alpha_H$ ở (11d). Mỗi chuyển tiếp và seed cần thêm 8 bước học thử (hai chiều, mỗi chiều hai đối tác, mỗi đối tác hai bước) và 8 trạng thái mở trễ cần chấm. Các lượt này chỉ phục vụ phân tích sau khi khóa quyết định.

**Đối chiếu dự đoán.** Từ mỗi bảng 25 mask tạo 16 giá trị $\widehat I_H$ bằng hiệu bốn ô và 16 giá trị $\widehat G_H$ bằng chênh lệch với mask gốc. Báo cho từng task, seed và chiều.

- **Thứ hạng.** Đo tương quan Spearman của $\widehat R$ với $\widehat I_H$ rồi với $\widehat G_H$ ở từng mốc. Lặp riêng cho điểm cực đại hai chiều khi đánh giá quy tắc đề cử. Nếu điểm đồng nhất hoặc phân nhóm có dưới bốn cặp, báo các giá trị gốc và không diễn giải tương quan.
- **Độ lớn.** Tính $e_H=\widehat I_H/\alpha_H-\widehat R$ theo từng chiều. Báo trung vị $|e_H|$, đồ thị $\widehat I_3$ theo $\widehat R$ với đường dự đoán hệ số 5 cố định và sai số so với dự đoán tương tác bằng 0. Không fit lại hệ số trên bảng đang kiểm tra. Tương quan cao một mình chưa kiểm chứng được hệ số 5.
- **Dấu sai lệch.** Trong mô hình lý tưởng, $e_2$ và $e_4$ có dấu ngược nhau khi $D$ đủ lớn, còn $e_3$ mất hạng bậc ba. Dùng $\Delta t$ làm chỉ dấu của thay đổi cường độ trên tọa độ chuẩn hóa. Với $P=I$ và bước gradient lý tưởng, kỳ vọng có điều kiện của $\Delta t$ xấp xỉ $\eta^2D$. Với AdamW, kiểm tra mức phù hợp về dấu như một chẩn đoán. Không coi $\Delta t$ là đo chính xác $D$.
- **Nhiễu.** So độ lặp lại của điểm giữa hai nửa $D_2$ và của $\widehat I_H$ giữa $E_A,E_B$. Nếu hai ước lượng độc lập của chính $I_H$ đã không ổn định, cần tăng độ chính xác trước khi quy thất bại cho khoảng cách giữa hai lịch học.

Nếu điểm dự báo được thứ hạng nhưng hệ số 5 sai trên GSPO, kết luận giới hạn ở năng lực sàng lọc. Nếu cả hai cùng đúng trong nhóm tín hiệu yếu nhưng nhóm đó rất hiếm, báo tỷ lệ thực tế thay vì ngoại suy cho toàn mô hình.

### 7.6. H2 — Có giảm bỏ sót cặp hữu ích ở cùng ngân sách?

**Phép đo riêng cho plasticity.** Tất cả bộ chọn đề cử một cặp ngoài mask. Danh sách $\mathcal M$ gồm cặp đó, hai thay thế đơn tương ứng và cặp gốc. Đo $\Delta_{\rm miss}$ của (13) tại $H=4$. Với từng đối chứng $b$, đặt

$$
B_4(b)=\Delta_{\rm miss}(b)-\Delta_{\rm miss}(\mathrm{V6})
=\max_{m\in\mathcal M_{\mathrm{V6}}}U_4(m)
-\max_{m\in\mathcal M_b}U_4(m).
$$

Giá trị dương nghĩa là V6 đưa được phương án tốt hơn vào danh sách trước khi chấm $D_4$. Tính chênh lệch trên từng seed ghép cặp, lấy trung bình trong mỗi task rồi cho hai task trọng số bằng nhau. Đối chứng chính là **hiệu chuẩn lại sau hai bước học chung**. So với ngẫu nhiên để kiểm tra liệu chỉ cần cho nhóm ngoài mask một cơ hội là đã đủ.

Bên cạnh $B_4$, báo $(\Delta L,\Delta F)$ của **checkpoint thực sự được chọn** theo mỗi quy tắc §5.8. Đối chứng chính dùng cùng quy tắc xác nhận, cùng bán kính và cùng tỷ lệ ngân sách. Việc thư viện chứa một cặp giỏi hơn không nói lên mức quên của cặp được triển khai.

| Bộ chọn | Quy tắc đề cử trước khi chạy bảng tham chiếu |
|---|---|
| Rollout ban đầu | Chọn bó ngoài mask tốt nhất mỗi nhánh theo điểm đã chuẩn hóa của §5.1. Lặp với thêm rollout để đo ảnh hưởng của nhiễu |
| Hiệu chuẩn lại sau học chung | Học hai bước trên mask gốc bằng $D_1$. Ở điểm cuối, tạo bước dự kiến và chấm chéo trên hai nửa $D_2$ như §5.1 cho **mọi nhóm**, kể cả nhóm đóng băng. Chọn ứng viên tốt nhất từng nhánh |
| Text học trước | Cùng quy trình trên nhưng chỉ mở Text trong hai bước đầu. Đối chiếu riêng với điểm dùng lịch sử của [V5](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v5.md) |
| Ngẫu nhiên | Chọn đều một trong 16 cặp. Với bảng đã khóa, tính trung bình kết quả của 16 danh sách khả dĩ để ước lượng chính xác kỳ vọng theo phép bốc thăm, không cấp cho bộ chọn quyền xem bảng |
| Một chiều và hai chiều | So từng bảng $R^{L\to V}$, $R^{V\to L}$ với V6 lấy cực đại. Giữ nguyên các chỉ số đối tác. Thử thêm xếp theo $Q$ chưa lấy hiệu để kiểm tra giá trị của (11) |

Khôi phục cùng checkpoint trước khi xác nhận để mọi đề cử nhắm tới cùng $U_H$. So trước ở cùng bốn ô và cùng số bước mỗi ô. Trong phép so GPU-giờ, cho đối chứng dùng phần chi phí sàng lọc tiết kiệm được để tăng rollout hoặc thử thêm cặp theo lịch chốt từ lần đo thời gian độc lập. Báo riêng điều kiện này vì số ứng viên có thể khác. Thêm đối chứng mở nhiều mask ngẫu nhiên rồi hiệu chuẩn lại để tách lợi ích của thăm dò khỏi lợi ích của ghép đúng đối tác.

**Cặp nào thật sự được tìm lại?** Chuẩn hóa reward về $[0,1]$ theo miền đã biết của verifier. Dùng $\tau=\tau_L$ và dung sai cho thay thế đơn là $\epsilon_s=0{,}002$. Gọi một cặp là trường hợp cần phối hợp nếu

$$
U_{i0}-U_{00}\le\epsilon_s,\qquad
U_{0j}-U_{00}\le\epsilon_s,\qquad
U_{ij}-U_{00}\ge\tau .
$$

Báo tỷ lệ thư viện có ít nhất một cặp như vậy, tỷ lệ đề cử trúng trong các thư viện có cặp và số lần V6 tìm được cặp mà cả xếp hạng sớm lẫn hiệu chuẩn lại bỏ qua. Khi thư viện không chứa cặp phù hợp, tỷ lệ tìm trúng có điều kiện không xác định. Công bố thêm khoảng cách tới cặp tốt nhất, tỷ lệ giữ được một phương án trong $\tau$ của tốt nhất và $\Delta_{\rm select}$ sau khi dùng $D_4$. Với các cặp tìm lại, báo thêm chênh lệch Forget trước khi kết luận về học liên tục. Phân theo nhóm ở §7.3 để phân biệt bị loại vì ngân sách với bị bỏ qua do tín hiệu ban đầu yếu.

**Giảm thiên lệch do chọn cực đại.** Với mỗi seed $s$, giữ nguyên các danh sách đã đề cử ở seed đó. Dùng hai seed huấn luyện còn lại trên $E_A$ để chọn cặp tham chiếu tốt nhất trong toàn thư viện và trong từng danh sách. Đánh giá những cặp đã chọn trên seed $s$ với $E_B$, sau đó đổi vai hai tập ảnh và lặp cho từng seed. Dùng cùng cách tách để phát hiện và kiểm tra lại các cặp cần phối hợp. So dấu và độ lớn trên dữ liệu độc lập. Nếu các khoảng bất định vẫn cắt ngưỡng, ghi chưa phân loại được. Ước lượng hữu hạn của $\Delta_{\rm miss}$ có thể âm khi cặp tham chiếu được xác định sai.

### 7.7. H3 — Lợi ích có phụ thuộc vào đúng đối tác và đúng ảnh?

**Kiểm tra danh tính đối tác.** Trong bảng $4\times4$ ngoài mask, xét 24 cách ghép một đối một giữa bốn bó Vision với bốn bó Text. Khóa cách ghép có tổng điểm sàng lọc lớn nhất trước khi mở bảng đánh giá. So reward học chung trung bình của cách ghép đó với trung bình của các cách ghép còn lại. Mỗi nhóm xuất hiện đúng một lần trong mỗi cách ghép, nên ảnh hưởng cộng riêng của từng nhóm bị triệt tiêu. Đây là phép kiểm tra sau sàng lọc. Luật đề cử chính vẫn là một cặp theo §5.4.

**Kiểm tra bằng chứng theo ảnh.** Với cặp được đề cử và đối chứng hiệu chuẩn lại, lấy thay đổi Vision $\Delta v$ và hai trạng thái Text $l^{(0)},l^{(4)}$ của cùng đường học. Với mọi đường cấp đặc trưng ảnh vào decoder, kể cả DeepStack, đặt

$$
h_i=Z_{v+\Delta v}(I_i)-Z_v(I_i).
$$

Giữ nguyên câu hỏi, ảnh nền và verifier của $i$. So đầu vào $Z_v(I_i)+h_i$ với $Z_v(I_i)+h_j$ từ ảnh khác có cùng cấu trúc token, ghép gần theo chuẩn dịch chuyển. Thực hiện ở cả hai trạng thái Text, giữ nguyên $\Delta v$. Gọi $B_{\rm img}(l)$ là chênh lệch reward giữa điều kiện đúng ảnh và tráo ảnh tại $l$. Dự đoán là $B_{\rm img}(l^{(4)})>0$ và $B_{\rm img}(l^{(4)})-B_{\rm img}(l^{(0)})>0$ nếu Text học được cách khai thác phần bằng chứng mới phụ thuộc ảnh. Với biến đổi chung cho mọi ảnh, $B_{\rm img}$ bằng 0.

Báo đủ bốn reward, tỷ lệ ghép được và độ dài câu trả lời. So trực tiếp mức tăng lợi thế đúng ảnh của V6 với đối chứng hiệu chuẩn lại trên cùng tập cặp ảnh. Nếu cả hai tăng như nhau, kết quả này chưa giải thích được lợi thế riêng của V6. Kiểm tra thêm trên các câu hỏi khác của cùng ảnh khi có. Tráo đặc trưng có thể tạo đầu vào ngoài phân phối, nên đọc kết quả cùng reward sinh tự nhiên. Nếu chỉ hoán vị đối tác làm mất lợi thế nhưng tráo ảnh không có tác động, có bằng chứng về tương tác tham số, còn diễn giải bằng modality mismatch vẫn cần kiểm chứng. Không dùng hai phép can thiệp này để tạo nhãn Vision hay chọn mask.

### 7.8. Độ bất định và tiêu chí quyết định

- **Chốt ngưỡng trước khi xem bảng.** Trên thang $[0,1]$, đề xuất khởi điểm $\tau_L=\tau_F=0{,}01$ cho cải thiện có ý nghĩa và $\delta_L=\delta_F=0{,}005$ cho mức suy giảm chấp nhận được. $\epsilon_s=0{,}002$ ở H2 chỉ dùng để nhận diện thay thế đơn. Đây là các lựa chọn thiết kế cần đăng ký trước. Không thay chúng để khớp kết quả.
- **Báo đồng thời hai kết quả.** Với mỗi so sánh và chuyển tiếp, báo $\Delta L,\Delta F$ cùng khoảng bất định, hiệu ứng trên từng seed và số cụm độc lập. So ngưỡng với cận bất lợi của từng trục trong cùng hàng của bảng §3.3. Dùng khoảng đồng thời cho hai trục khi xác nhận, chẳng hạn khoảng hai phía 97,5% mỗi trục để kiểm soát sai số chung 5% cho một đối chiếu. Nếu khoảng cắt ngưỡng, ghi chưa xác định. Công bố riêng từng task trước khi lấy trung bình.
- **Lấy mẫu lại theo cụm.** Giữ các mask và mốc của cùng prompt trong một đơn vị ghép cặp. Tách cụm ảnh mới và cũ. Khi hai chuyển tiếp dùng cùng ảnh MedBookVQA, lấy mẫu lại phần cũ đồng bộ giữa hai chuyển tiếp. Khi so quy trình có bước chọn, lặp lại cả bước chọn tham chiếu trong mỗi lần lấy mẫu lại. Với ba seed và một thư viện mỗi task, báo độ bất định theo ảnh có điều kiện trên các lần huấn luyện, độ dao động giữa seed và giới hạn do chỉ có một thư viện.
- **Độ phân giải.** Đo phương sai ghép cặp riêng cho Learn và Forget. Để ước tính sơ bộ số cụm cho một khoảng 95% đơn lẻ với nửa độ rộng $w$, dùng $(1{,}96s/w)^2$ với $s$ là độ lệch chuẩn hiệu số theo cụm từ lần đo độc lập. Nếu $s=0{,}1$ và $w=0{,}005$, cần khoảng 1.537 cụm. Khi đó 128 cụm mỗi phía chỉ phù hợp để ước lượng phương sai và nhận diện hiệu ứng lớn. Tính lại cho khoảng đồng thời, ngưỡng nhỏ hơn, biến thiên seed và thư viện ở lần xác nhận.
- **Phạm vi so sánh hai nhánh.** Với $K_V=K/4$, thay $1/8$ mỗi nhánh tác động đến số trọng số khác nhau. Các chênh lệch E2–E3 chỉ mô tả cấu hình này. Trước khi quy chênh lệch cho modality, lặp phép so với $K_V=K_L=K/2$, ghép chi phí từng bó, số ứng viên, số rollout và kiểm tra độ lớn bước thật. Nếu chưa tách được nhiễu, tăng số cụm hoặc số lần lặp trước khi đổi hướng.

## 8. Xác nhận trên chuỗi continual learning không replay

Pilot đo cả học mới và giữ kiến thức cũ trên hai chuyển tiếp từ cùng một task gốc. Để đánh giá khả năng giữ kiến thức cũ, chạy riêng chuỗi MedBookVQA → Navigation → We-Math2.0 → Puzzle → FinMME, thứ tự đảo và một thứ tự bốc trước. Khóa phương pháp trên dữ liệu phát triển, dùng các cụm xác nhận chưa xem. Giữ nguyên bộ chọn khi chuyển sang Puzzle, FinMME và một VLM có giao diện thị giác khác. Cho phép dùng train hiện tại để hiệu chuẩn theo đúng thiết lập học liên tục. Chỉ bộ đánh giá giữ test cũ.

Đo chất lượng chọn mask với phân bổ cố định trước, rồi thay $K_V$ từ $K/4$ sang $K/8,K/2$ và thử riêng toàn bộ ngân sách ở một nhánh khi khả thi. So với GSPO cập nhật đầy đủ, CPO tham chiếu, chỉ Text, chỉ Vision, chỉ giao diện và các đối chứng tốt nhất ở §7.6. Thử thay hai bó cùng nhánh hoặc chia ngẫu nhiên để đánh giá mức đặc thù đa phương thức. Tách hiệu ứng bảo vệ theo §5.8 bằng cách so ở cùng độ lớn dịch chuyển thực.

Khóa quy tắc chọn trước chuỗi xác nhận. Trong lần chạy hoàn chỉnh, chỉ xác nhận danh sách của bộ chọn và giữ nguyên trạng thái optimizer thắng. Dùng các tập $D_0,\ldots,D_4$ theo tỷ lệ đề xuất 10%, 10%, 10%, 50%, 20% của train hiện tại. Không cần các tập chẩn đoán và bảng 25 mask. Đo (4a) từ từng checkpoint đầu task đến cuối task trên mọi chuyển tiếp, rồi tính (17) để phát hiện quên tích lũy. Đo chi phí trên cùng phần cứng và khớp tổng GPU-giờ. Cho phép đối chứng giữ các bước khởi động và dùng thời gian còn lại để tăng rollout, thử thêm mask hoặc học lâu hơn theo lịch định trước.

Cho $a_{i,j}$ là điểm test của task $j$ sau task $i$, $a_{0,j}$ là điểm gốc. Với $N$ task, quy đổi điểm từng task về cùng thang và tính

$$
\begin{aligned}
\mathrm{Final}&=\frac1N\sum_{j=1}^{N} a_{N,j},\\
\mathrm{Learn}&=\frac1N\sum_{j=1}^{N}(a_{j,j}-a_{j-1,j}),\\
\mathrm{Forget}&=\frac1{N-1}\sum_{j<N}(a_{j,j}-a_{N,j}).
\end{aligned}
\tag{17}
$$

Báo toàn bộ ma trận $a$, mức rơi từ điểm tốt nhất trong quá khứ và cả trường hợp Forget âm. So quên ở cùng mức Learn trong miền kết quả giao nhau. Không dùng test cũ để thay mask, chọn checkpoint hay chỉnh tham số. Lặp trên các thư viện mới, dự kiến ít nhất năm seed và tăng theo phương sai pilot trước khi mở test. Báo khoảng bất định theo seed và cụm ảnh với từng thứ tự học, số token sinh, thời gian thăm dò, bộ nhớ đỉnh và Final theo GPU-giờ. Áp dụng hai tiêu chí ở §3.3 cho cặp Learn và Forget của toàn chuỗi, kèm Final và từng task để kiểm tra đánh đổi bị che bởi trung bình. Nếu kiểm định nhiều giả thuyết xác nhận, tách so sánh chính và hiệu chỉnh các kiểm định còn lại.

## 9. Hai gap có cùng xuất hiện và V6 có khắc phục được không?

| Kết quả được lặp lại trên đánh giá độc lập | Kết luận và quyết định |
|---|---|
| **E1.** Ở cùng Learn, chỉ Vision gây quên nhiều hơn chỉ Text | Ủng hộ Gap 1. Kiểm tra liệu giới hạn theo độ nhạy ảnh có giảm quên ngoài tác dụng của việc thu nhỏ bước nói chung |
| **E1 và E3.** Chỉ Text vẫn đủ sau khi đối chiếu cả thư viện | Hạ ưu tiên mở Vision trong điều kiện đã thử |
| **E1.** Mở Vision giúp học thêm nhưng chưa thấy Vision quên nhiều hơn ở cùng Learn | Tiếp tục kiểm tra cách chọn nhóm để học mới. Thu hẹp giả thuyết bất đối xứng về quên |
| **E2.** Rollout xếp Vision kém hơn Text ở cùng chi phí, nhưng chuẩn hóa hoặc tăng rollout đã thu hẹp chênh lệch và khôi phục lợi ích | Ưu tiên cách đơn giản hơn. Chưa có bằng chứng cần thăm dò hai chiều |
| **E2, H2 và H3.** Sai lệch còn lại giảm khi thay đúng đối tác, lợi ích phụ thuộc đúng ảnh và vượt hiệu chuẩn lại | Ủng hộ điểm mù do cách Text khai thác ảnh. Chỉ giữ chiều thăm dò bổ sung nếu có lợi ở cùng chi phí |
| **E3.** Learn tương đương, Forget khác nhau và dự báo được | Ưu tiên chọn theo rủi ro trong tập đủ học. Chỉ giữ thành phần Vision nếu nó bổ sung giá trị ngoài $T_\pi$ và $T_0$ |
| **E3.** Forget khác nhau nhưng các chỉ dấu không dự báo được | Khoảng trống về bảo toàn có thật trong điều kiện đã thử, nhưng cơ chế hiện tại chưa giải quyết được |
| **E3.** Learn phụ thuộc cặp, Forget tương đương | Giữ hướng đồng thích nghi nếu giảm bỏ sót và thắng đối chứng về kết quả cuối. Không tuyên bố giảm quên |
| **E1–E3.** Vision vừa dễ gây quên hơn, vừa bị xếp sai nhiều hơn và chọn sai làm mất nhiều lợi ích hơn | Có bằng chứng cho mâu thuẫn trung tâm. Kiểm tra riêng V6 có cải thiện Learn hoặc Forget theo §3.3 ở cuối task và cuối chuỗi hay không |
| **E2–E3.** Hai nhánh có độ tin cậy và tổn thất do chọn sai tương đương khi khớp chi phí | Thu hẹp giả thuyết bất đối xứng của calibration, kể cả khi có vài cặp tương tác mạnh |
| **H2–H3.** Ngang thử ngẫu nhiên cùng chi phí hoặc lợi ích không phụ thuộc ảnh | Thu hẹp tuyên bố về giá trị của đúng đối tác hoặc về cơ chế đa phương thức |
| Chênh lệch chìm trong nhiễu, không ghép được mức Learn hoặc lợi thế biến mất cuối task | Chưa đủ căn cứ kết luận tương đương hay cải thiện học liên tục. Báo giới hạn quan sát được |
| Giữ được lợi thế trên hai tiêu chí ở cả cuối task và cuối chuỗi, cùng ngân sách tính toán | Có bằng chứng cho giá trị trong continual RLVR ở các điều kiện đã thử. Ghi rõ tiêu chí nào cải thiện và tiêu chí nào chỉ không kém hơn |

**Phạm vi đóng góp.** V6 kiểm tra liệu nhánh cần chọn tham số thận trọng hơn có đồng thời nhận tín hiệu chọn nhóm kém tin cậy hơn hay không. Lý thuyết về tương tác chỉ giải thích một cách phát hiện cơ hội học mới. Giá trị của bảo vệ Vision phải được xác nhận bằng mức quên thật ở cùng khả năng học. Các kiểm tra đã chạy ở §6 chỉ thuộc mô hình nhỏ. E1–E3, H1–H3 và xác nhận trên chuỗi VLM là kế hoạch thực nghiệm.
