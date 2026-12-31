# Khi hai nhánh học cùng nhau, rollout ban đầu bỏ sót những tham số nào?

**Chọn cặp ticket Vision–Text trong học liên tục bằng RLVR không replay**  
Đề xuất nghiên cứu · Phiên bản 6 · Lý thuyết và thiết kế thí nghiệm thăm dò · 16/12/2026  
[Cầu nối lý thuyết](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L265) · [Phản ví dụ](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L428) · [Thiết kế pilot](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L458) · [Tiêu chí đánh giá](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L601) · [Từ bản gốc tới V6, các phản biện và quyết định sửa đổi](/Users/nnminh322/Desktop/personal/Continual/vlm/research_evolution.md) · [Phản biện V6](/Users/nnminh322/Desktop/personal/Continual/vlm/review_proposal_v6.md)

## Tóm tắt

Một bộ mã hóa ảnh có thể cung cấp bằng chứng cho nhiều câu hỏi. Phần thưởng cho một câu trả lời lại chỉ phản ánh những quyết định mà chính sách hiện tại đã thực hiện. Sự chênh lệch này tạo ra điểm mù khi dùng rollout để chọn tham số được phép học. Một nhóm Vision có thể chưa nhận được tín hiệu vì mô hình ngôn ngữ chưa biết đọc đặc trưng tương ứng. Theo chiều ngược lại, một nhóm Text có thể chưa nhận được tín hiệu vì Vision chưa tạo ra bằng chứng mà nó có thể khai thác. Nếu đóng băng cả hai nhóm dựa vào một lần đo ở đầu task, quá trình học tiếp theo có thể không bao giờ cho thấy giá trị của chúng.

Chúng tôi đề xuất đánh giá giá trị của một nhóm **có điều kiện theo nhóm ở nhánh kia được phép cập nhật**. Trên các bản sao của cùng checkpoint, phương pháp thay có kiểm soát một phần ticket, thực hiện bước học thử và đo phản ứng của các nhóm chưa mở ở nhánh đối diện. Sau khi sàng lọc theo cả hai chiều, thuật toán cho các cặp ứng viên học chung từ cùng checkpoint ban đầu và chọn theo reward trên ảnh độc lập. Bộ chọn sử dụng verifier có sẵn và không cần nhãn thuộc tính, nhãn vùng ảnh hay quy tắc suy ra bằng chứng riêng cho từng task.

Ký hiệu $R$ là điểm tương tác khi một nhánh được mở trễ một bước và $I_H$ là tương tác giữa hai thay thế sau $H$ bước cùng học. Chúng tôi thiết lập mối liên hệ giữa chúng trong mô hình gradient ascent xác định. Khi gradient ban đầu của cả hai lựa chọn ở nhánh nhận bằng 0, hai đại lượng tỷ lệ thuận ở bậc dẫn đầu. Khi hai gradient này có độ lớn $O(\eta)$ với bước học $\eta$, sau ba bước học chung ta có $I_3=5R+O(\eta^4)$ cho từng chiều đủ điều kiện. Ngoài trường hợp này, thứ hạng có thể đảo. Pilot dùng thư viện 25 mask, lưu cùng quỹ đạo ở bước 2, 3 và 4 để kiểm tra dự đoán, đo số cặp tốt mà rollout bỏ sót và kiểm tra lợi ích có phụ thuộc đúng ảnh hay không. Kết quả trên VLM thực, chi phí và khả năng giữ kiến thức cũ còn cần kiểm chứng.

## 1. Động lực nghiên cứu

### 1.1. Modality mismatch là sự khác biệt về độ phủ giám sát

Một ảnh chứa ký hiệu nhỏ, chữ, hình dạng và quan hệ vị trí. Câu hỏi thứ nhất có thể chỉ yêu cầu nhận dạng hình dạng. Câu hỏi thứ hai có thể cần đọc ký hiệu và liên kết nó với một vị trí. Với ViT xử lý ảnh độc lập với câu hỏi, thay đổi trọng số Vision làm biến đổi tập token đầu vào dùng chung cho cả hai câu hỏi. Tác động của thay đổi ấy lên xác suất trả lời phụ thuộc vào câu hỏi, tiền tố đã sinh và cách LLM đang dùng ảnh.

Trong học liên tục bằng reinforcement learning with verifiable rewards (RLVR), phản hồi tới từ những lời giải được policy lấy mẫu và verifier chấm. Trên một batch rollout, phần lớn token có thể liên quan đến diễn giải chung trong khi ít quyết định cần bằng chứng thị giác. Độ dài chuỗi hay đường truyền ngược tự chúng chưa đủ để kết luận gradient về ViT luôn nhỏ. Câu hỏi cần đo là **hướng biến đổi nào của biểu diễn ảnh được phản ánh vào reward ở thời điểm chọn tham số**.

Hệ quả thứ nhất liên quan tới khả năng giữ kiến thức. Một hướng quan trọng cho câu hỏi cũ có thể vắng mặt trong tín hiệu task mới. Hệ quả thứ hai liên quan tới khả năng học mới. Một hướng chưa được dùng có thể trở nên hữu ích khi nhánh kia thích nghi. Đề xuất tập trung vào hệ quả thứ hai và dùng hệ quả thứ nhất để thiết kế giới hạn thay đổi cùng tiêu chí đánh giá. Không giả định ViT luôn gây quên mạnh hơn LLM.

### 1.2. Điểm mù có thể xuất hiện theo cả hai chiều

Ký hiệu $Z_v(I)$ là các đặc trưng ViT của ảnh $I$, gồm mọi đường đưa thông tin thị giác vào decoder. Gộp giao diện cố định vào chính sách $\pi_l$ với tham số Text $l$. Cho $Q$ là câu hỏi và $Y$ là chuỗi được sinh. Định nghĩa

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

- **Text → Vision.** $D_i$ có thể lớn nhưng gần trực giao với $e_l$. Khi Text học cách dùng ảnh khác đi, cùng một thay đổi token ảnh có thể đóng góp vào reward.
- **Vision → Text.** Gradient của một nhóm Text phụ thuộc vào đầu vào $Z_v(I)$ và các chuỗi mà mô hình sinh từ đầu vào đó. Một thay đổi Vision có thể khiến việc sửa nhóm Text này trở nên có ích.

Cần phân biệt điểm mù có điều kiện với lệch thang giữa hai nhánh và nhiễu lấy mẫu. Chuẩn hóa theo tầng, chia ngân sách từng nhánh và tăng số rollout có thể giải quyết hai trường hợp sau. Nếu một nhóm chỉ có giá trị sau khi đối tác cụ thể được phép thay đổi, tăng số rollout ở cùng trạng thái có thể chỉ ước lượng chính xác hơn một gradient bằng 0.

### 1.3. Tại sao cần thử thay đối tác?

Một đầu dò được học lại có thể đọc hướng mà LLM thật không khai thác. Đợi Text thích nghi trước khi chọn Vision bỏ qua phản ứng ngược từ Vision sang Text. Cho cả hai nhánh học vài bước rồi hiệu chuẩn lại là đối chứng mạnh hơn. Tuy nhiên, nếu các bước đó chỉ diễn ra trên một mask gốc, chúng chỉ bộc lộ phản ứng đối với những nhóm **đã có cơ hội học**. Hai đối tác nằm ngoài mask có thể vẫn không để lại tín hiệu.

> **Câu hỏi nghiên cứu.** Trong một ngân sách học thử hữu hạn, việc chủ động đổi nhóm ở từng nhánh rồi đo phản ứng của nhánh kia có giúp tìm được cặp ticket có giá trị học chung cao hơn, đồng thời duy trì kiến thức cũ ở cùng mức tiếp thu hay không?

| Khoảng trống | Quyết định thiết kế | Điều có thể bác bỏ |
|---|---|---|
| Gradient ban đầu có thể thiếu tín hiệu từ đối tác chưa học | Dành vị trí thử cho nhóm ngoài mask, đo phản ứng sau cập nhật | Thêm rollout ở checkpoint gốc đã tìm được các nhóm tương đương |
| Cả hai chiều có thể làm phát sinh tín hiệu | Thử riêng Vision → Text và Text → Vision | Một chiều hoặc thử trong cùng nhánh đã đủ |
| Lợi ích của nhóm phụ thuộc nhóm đi kèm | Giữ danh tính cặp khi lập danh sách | Hoán vị đối tác vẫn cho kết quả tương đương |
| Mở trễ có thể làm đổi thứ hạng khi cả hai nhánh cùng học | So từng chiều với tương tác thật ở bước 2, 3, 4 trên cùng quỹ đạo | Điểm chỉ dự báo được lợi ích mở trễ, không giúp tìm cặp tốt khi cùng học |
| Mở nhóm có chi phí cơ hội và rủi ro quên | So bốn thay thế cùng giá, kèm kiểm tra riêng về bảo toàn | Chỉ thắng khi được thêm tham số, thêm thời gian hoặc học mới ít hơn |

## 2. Vị trí trong nghiên cứu liên quan

**Thông tin và cách sử dụng ảnh.** [Schrodi và cộng sự](https://arxiv.org/abs/2404.07983) nghiên cứu chênh lệch thông tin ảnh–caption trong mô hình tương phản. Trong mô hình sinh, [Zhang và cộng sự](https://arxiv.org/abs/2610.23983) ghi nhận cách LLM sử dụng token ảnh có thể thay đổi dù kết quả probing của vision encoder tương đối ổn định. [VEPO](https://arxiv.org/abs/2606.03937) khai thác độ nhạy thị giác ở cấp token khi học bằng RL. Các công trình này tạo động lực cho câu hỏi về độ phủ tín hiệu. Chúng chưa chứng minh việc thay đối tác ở cấp nhóm tham số sẽ có ích trong thiết lập đang xét.

**Chọn tham số.** [GraSP](https://arxiv.org/abs/2002.07376) nghiên cứu bảo toàn dòng gradient khi pruning, [RigL](https://proceedings.mlr.press/v119/evci20a.html) điều chỉnh cấu trúc thưa dựa vào gradient, còn [Gradient-based Parameter Selection](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhang_Gradient-based_Parameter_Selection_for_Efficient_Fine-Tuning_CVPR_2024_paper.pdf) dùng gradient để chọn trọng số tinh chỉnh. [Multiple Ticket Hypothesis](https://arxiv.org/abs/2602.01599) cho thấy mask ngẫu nhiên có thể rất cạnh tranh trong RLVR. Lợi ích cần chứng minh là dùng **đúng đối tác tạo tín hiệu** để tìm cặp tốt hơn một quy trình cập nhật mask dựa trên gradient sau học chung.

**Học liên tục đa phương thức.** [AIM](https://arxiv.org/abs/2604.14779) phân tích bất đối xứng giữa các thành phần VLM và rủi ro tại projector. [CPO](https://arxiv.org/abs/2607.04364) kiểm soát thay đổi tham số khi học liên tục bằng RLVR không replay. V6 giữ cơ chế bảo vệ chung giữa các bộ chọn trong thí nghiệm cơ chế. Hiệu quả giảm quên được đánh giá riêng. Đẳng thức tương tác trong thiết kế nhân tố và khai triển Taylor là các công cụ đã có. Phần cần thử nghiệm là khả năng của quy trình sàng lọc hai chiều trong bối cảnh này.

## 3. Định nghĩa ticket hữu ích

### 3.1. Thiết lập

Xét chuỗi task có ranh giới đã biết. Tại task hiện tại, thuật toán chỉ dùng dữ liệu train hiện tại, verifier, checkpoint và thống kê tổng hợp theo nhóm được tích lũy từ các task đã kết thúc. Không dùng lại ảnh, câu hỏi, rollout, nhãn hay đặc trưng của task trước. Khi suy luận chỉ dùng một VLM, không cần mã task.

Ticket $(V,L)$ là hai tập nhóm trọng số Vision và Text được phép cập nhật. Những nhóm ngoài ticket vẫn tham gia suy luận. Mỗi nhóm gồm các channel MLP rời nhau trong một tầng. Một channel gồm hàng chiếu vào, cột chiếu ra và các hàng gate, up tương ứng với gated MLP. Ghép theo thứ tự cố định trước khi xem dữ liệu. Giữ attention, embedding, chuẩn hóa, merger và projector cố định trong cấu hình chính. Thử riêng giao diện để xác định khi nào không gian ứng viên này bỏ sót nút thắt.

Cho $c_g$ là số trọng số thực của một nhóm và $c(V)+c(L)\le K$. Gọi $\mathcal A_H$ là $H$ bước học thật từ cùng checkpoint và cùng trạng thái optimizer ban đầu, bao gồm sinh lại rollout, giới hạn cập nhật và ngẫu nhiên huấn luyện $\xi$. Giá trị một cặp là

$$
U_H(V,L)=\mathbb E_{\xi}\left[J\big(\mathcal A_H(\theta_0,V,L;\xi)\big)\right].
\tag{3}
$$

Ở đây $J$ đo reward kỳ vọng trên các prompt độc lập của task hiện tại. Đánh giá riêng điểm giải mã theo giao thức benchmark. Chân trời $H$ đo năng lực thích nghi ngắn hạn. Phải đo thêm ở cuối task và cuối chuỗi trước khi kết luận về lợi ích lâu dài.

### 3.2. Bốn đường học cho một quyết định thay thế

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
U_{11}-U_{00}=I_H-C_H.
$$

**Trong trường hợp này, thay cả cặp thắng khi và chỉ khi $I_H>C_H$.** Ngay cả khi biết chính xác $I_H$, xếp hạng theo tương tác vẫn có thể chọn sai nếu chi phí hy sinh khác nhau giữa các cặp. Trường hợp tổng quát, chọn theo reward tuyệt đối của bốn phương án và báo cả $U_{11}-U_{01}$ lẫn $U_{11}-U_{10}$ để thấy giá trị của mỗi bên.

## 4. Cơ sở lý thuyết của phép thử hai bước

### 4.1. Từ thay đổi gradient tới lợi ích khi cùng học

Xét tập đang được phép học $S$ và nhóm $j$ đang bị đóng băng. Viết tọa độ thay đổi của chúng là $x,y$ với gốc $(0,0)$ tại checkpoint hiện tại. Để cô lập một chiều, có thể lấy $S$ thuộc Vision, $j$ thuộc Text, sau đó đổi vai. Đặt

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

## 5. Phương pháp chọn ticket

### 5.1. Dữ liệu, tọa độ và điểm xuất phát

Chia train hiện tại theo cụm ảnh gốc hoặc bài toán gốc, giữ các biến thể trong cùng cụm.

| Phần | Công dụng |
|---|---|
| $D_0$ | Tạo mask gốc và phân tầng nhóm ứng viên |
| $D_1$ | Sinh các bước thử trên bản sao |
| $D_2$ | Chấm bước đề xuất trên prompt độc lập để sàng lọc |
| $D_3$ | Học lại từng cặp bằng RLVR sau khi khóa danh sách |
| $D_4$ | Chọn checkpoint trên ảnh chưa dùng cho bốn bước trên |

Tập test dành riêng cho bộ đánh giá. Có thể tiếp tục học trên train hiện tại sau khi khóa ticket như nhau giữa các phương pháp. Mọi nhánh bắt đầu từ cùng trọng số, trạng thái optimizer, lịch learning rate và giới hạn thay đổi. Ghép lịch prompt và seed khi phù hợp. Sau khi trọng số phân kỳ, sinh rollout mới theo từng chính sách.

Dùng tọa độ $x_g=(\theta_g-\bar\theta_g)/\sigma_g$ với $\bar\theta$ là điểm đầu task và $\sigma_g$ là căn trung bình bình phương trọng số nhóm của checkpoint gốc, có sàn dương cố định. Cả gradient và bước khi lấy tích vô hướng phải ở cùng hệ tọa độ. Chia ngân sách $K_V+K_L=K$ trước khi so bộ chọn. Ở mỗi nhánh, trên một nửa $D_0$ tạo bước optimizer dự kiến cho từng nhóm, chấm bằng tích vô hướng với gradient reward của nửa còn lại, đổi vai rồi lấy trung bình. Chọn theo điểm trên chi phí, ưu tiên dương, để tạo $(V_0,L_0)$. Khi không đủ nhóm có điểm dương, các vị trí thăm dò còn lại được bốc thăm phân tầng với cùng quy tắc ở các đối chứng. Việc xếp thấp ở bước này không cấm thử nhóm ở giai đoạn sau.

### 5.2. Đo giá trị của nhóm nhận tín hiệu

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

Ở chiều Text → Vision, đặt $S_b=B\cup\{l_b\}$ rồi chấm các lựa chọn Vision theo đúng ba bước trên. Không chuyển trọng số thử từ chiều này sang chiều kia.

### 5.3. Tách gradient dùng để học và gradient dùng để đo

Dùng mục tiêu [GSPO](https://arxiv.org/html/2507.18071v2) cùng optimizer của quá trình huấn luyện để tạo $d$ và $u$. Ước lượng (8) sử dụng [policy gradient](https://proceedings.neurips.cc/paper_files/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html) của reward kỳ vọng. Với $n$ prompt, $m\ge2$ chuỗi lấy mẫu độc lập cho mỗi prompt,

$$
\hat p_j=\frac1n\sum_{i=1}^n\frac1m\sum_{b=1}^m
(r_{ib}-\bar r_{i,-b})\nabla_j\log\pi_\theta(Y_{ib}\mid I_i,Q_i).
\tag{10}
$$

$\bar r_{i,-b}$ là trung bình reward các chuỗi khác của cùng prompt, dừng gradient qua baseline. Dùng tổng log xác suất của chuỗi theo đúng phân phối sinh, gồm nhiệt độ và quy tắc dừng. Với hỗ trợ ổn định, điều kiện đổi đạo hàm và kỳ vọng, cùng dữ liệu chấm độc lập với bước đề xuất, $\langle\hat p_j,u_{j|a}\rangle$ không chệch cho (8). Không coi gradient surrogate đã clipping hoặc chuẩn hóa độ dài là đạo hàm chính xác của (1). Dùng gradient đó làm đối chứng rẻ hơn.

Ước lượng không chệch của từng điểm vẫn có thể cho thứ hạng sai khi so nhiều nhóm. Báo tỷ lệ prompt có phương sai reward khác 0, tương quan giữa hai lần chia ảnh, độ lặp lại nhóm dẫn đầu và độ ổn định của thay thế. Nếu vẫn không có tín hiệu khi đạt trần lấy mẫu, ghi nhận thiếu tín hiệu và giữ phương án gốc trong vòng xác nhận.

### 5.4. Xác định đối tác nào đã làm thay đổi lựa chọn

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

Chia $D_2$ thành hai phần bằng nhau theo cụm ảnh. Lấy trung bình hai điểm ước lượng và ghi riêng dấu của từng phần. Đề cử cặp có $\max\{\widehat R^{V\to L}_{ij},\widehat R^{L\to V}_{ij}\}$ lớn nhất. Một chiều có thể đủ để khởi động cả quá trình. Giữ nguyên chỉ số $(i,j)$, giải hòa theo thứ tự đã bốc trước. Kể cả khi điểm lớn nhất âm, thử cặp đứng đầu trong thí nghiệm với số lần thử cố định. Ghi riêng trường hợp toàn bộ tín hiệu bằng 0. So với xếp theo giá trị $Q$ chưa lấy hiệu và xếp từng nhánh độc lập để lượng hóa chi phí của việc ưu tiên tương tác.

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

Mệnh đề 2 áp dụng cho **từng chiều đủ điều kiện**. Quy tắc lấy cực đại hai chiều ở §5.4 vẫn là giả thuyết thực nghiệm. Gradient kỳ vọng bằng 0 cũng không đảm bảo bước Adam bằng 0 dưới nhiễu rollout, momentum hay weight decay. Mục 7.2 kiểm tra mức độ còn đúng của dự đoán khi dùng optimizer thật. Thuật toán giữ nguyên điểm (11), không cần ước lượng Hessian hoặc tính $A,D$ để chọn mask.

### 5.6. Xác nhận bằng quỹ đạo học chung

Khóa danh sách bốn phương án ở §3.2 với $(v_1,l_1)$ là cặp vừa đề cử. Khôi phục $\theta_0$ và trạng thái optimizer riêng cho từng phương án. Huấn luyện cả hai nhánh ngay từ bước đầu trong $H$ bước trên $D_3$. Chấm mỗi checkpoint bằng reward trung bình trên $D_4$ với cùng số rollout mỗi prompt. Chọn giá trị cao nhất, ưu tiên ít thay thế hơn khi hòa rồi dùng thứ tự đã định. Giữ cả trọng số và trạng thái optimizer của phương án thắng, tiếp tục số bước còn lại với mask đã khóa. Một phương án đóng băng thêm chỉ được đưa vào biến thể mà tất cả đối chứng có cùng số lựa chọn.

| Thứ tự | Trạng thái được giữ | Quyết định |
|---|---|---|
| Chọn sớm | Checkpoint đầu task, mask gốc và các bó thay thế | Ấn định ngân sách, phần chung và không gian tìm kiếm |
| Thử Vision → Text rồi Text → Vision | Bảng điểm (8), bỏ trọng số học thử | Đề cử một cặp dựa vào (11) |
| Xác nhận | Bốn checkpoint sau $H$ bước, có thể lưu tuần tự | Dùng $D_4$ chọn giữa giữ, đổi riêng và đổi cả cặp |
| Học tiếp | Một checkpoint và mask thắng | Hoàn tất task, lưu thống kê bảo vệ rồi bỏ các bản thử |

Ngoài tạo mask gốc, chi phí gồm $2P$ bước thử, $P$ lần chấm có gradient, $4H$ bước xác nhận và bốn lần đánh giá trên $D_4$. Có $H$ bước xác nhận được dùng tiếp. So với một lần học duy nhất, phần dư huấn luyện là $2P+3H$ bước nếu cùng kích thước batch, chưa kể các lần chấm. Thực tế phải cộng token sinh, forward, backward, bộ nhớ, sao chép trạng thái và chi phí thống kê. Không suy ra tăng tốc từ tỷ lệ tham số được mở.

### 5.7. Bảo đảm nào đến từ vòng xác nhận?

Điều kiện theo các checkpoint đã học xong trước khi mở $D_4$. Gọi $\mu_m$ là reward kỳ vọng của checkpoint $m$ và $\hat m$ là lựa chọn từ $M$ checkpoint. Với reward trong $[0,1]$ và $n$ cụm đánh giá độc lập cùng phân phối, mỗi cụm đóng góp một trung bình có trọng số bằng nhau, bất đẳng thức Hoeffding và chặn hợp cho xác suất ít nhất $1-\delta$,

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

$\Delta_{\rm miss}$ là phần mất do bỏ sót ứng viên, $\Delta_{\rm select}$ là phần mất do chọn sai trong danh sách. Cận (12) kiểm soát phần chọn sai **cho các checkpoint thực tế**. Muốn áp dụng trực tiếp cho $U_H$ cần lặp độc lập cả huấn luyện và đánh giá, lấy mỗi lần lặp làm một quan sát. Chấm nhiều ảnh cho một seed không xử lý được phương sai huấn luyện. Phần bỏ sót ở (13) là mục tiêu chính của phương pháp, phải đo riêng trên thư viện có thể duyệt hết.

### 5.8. Bảo vệ kiến thức cũ khi không replay

Độ phủ tín hiệu ở (2) cũng đặt ra vấn đề cho việc bảo vệ. Chỉ dựa vào độ nhạy của đầu ra có thể bỏ qua một hướng biến đổi ảnh mà câu hỏi được lấy mẫu ít sử dụng. Trước khi rời task $k$, đo trên mọi nhóm, kể cả nhóm đóng băng,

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

Dùng bước **sau khi chiếu** trong (8). Qua các task chỉ cần thêm tối đa hai số trung bình mỗi nhóm và bộ đếm task. Thống kê này có thể phạt cả những thay đổi vô hại và bỏ qua các tổ hợp nguy hiểm. Không có bảo đảm giữ accuracy từ (15). Để tách tác động, mọi bộ chọn chính dùng cùng quy tắc và được chạy thêm với bán kính chung, chỉ $\Omega^\pi$ và cả hai thành phần.

## 6. Khi nào tìm được cặp ẩn và khi nào xếp sai cặp?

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

## 7. Pilot trên VLM — Tìm lại được cặp nào mà rollout bỏ sót?

**Quyết định chính.** Trước khi chạy cả chuỗi continual learning, kiểm tra với cùng checkpoint và cùng ngân sách tham số xem V6 có đưa được cặp học tốt hơn vào danh sách bốn phương án so với hiệu chuẩn lại sau học chung hay không. So sánh chính ở $H=4$ dùng phần reward bị bỏ sót trước xác nhận, tính theo (13). Mốc 2 và 3 là chẩn đoán trên cùng quỹ đạo, không dùng để chọn lại chân trời sau khi xem reward.

| Giả thuyết | Phép đo tách biệt | Dấu hiệu bất lợi |
|---|---|---|
| **H1.** Phản ứng của nhánh nhận dự báo tương tác khi học chung | Từng điểm $R^{L\to V},R^{V\to L}$ so với $I_H$ ở bước 2, 3, 4, phân theo độ mạnh gradient ban đầu | Điểm lặp lại tốt nhưng không dự báo được tương tác ở nhóm tín hiệu yếu |
| **H2.** Giữ đúng cặp giúp giảm bỏ sót | So $\Delta_{\rm miss}$ ở bước 4, tỷ lệ tìm lại cặp có lợi và $G_H$ trước xác nhận | Tương quan với $I_H$ cao nhưng danh sách không tốt hơn hiệu chuẩn lại hoặc chọn ngẫu nhiên |
| **H3.** Lợi thế phụ thuộc vào cách Text dùng bằng chứng của từng ảnh | Hoán vị đối tác có kiểm soát và thay phần biến đổi đặc trưng ảnh | Đổi đối tác hoặc tráo biến đổi giữa các ảnh tương thích vẫn giữ nguyên lợi thế |

### 7.1. Khóa dữ liệu, mô hình và các quỹ đạo so sánh

**Bối cảnh.** Dùng [Qwen3-VL-4B-Instruct](https://arxiv.org/abs/2511.21631) và [MRCL đã hiệu chỉnh](https://huggingface.co/datasets/MaolinLuo/MRCL/blob/main/README.md). Tạo một checkpoint tham chiếu bằng cách học MedBookVQA với mask gốc ở §5.1 và lưu thống kê (14). Từ checkpoint này, chạy hai nhánh thí nghiệm riêng, một chuyển sang Navigation và một sang We-Math2.0. Dùng cùng điểm đầu để tránh gộp ảnh hưởng thứ tự học với loại bài toán. Không đưa kết quả học Navigation vào lần thử We-Math2.0. Mỗi thí nghiệm chỉ truy cập train của task mới, verifier, checkpoint và thống kê được phép. Cả hai dùng một thuật toán chung. Không suy ra nhãn phụ từ luật di chuyển, kiểu câu hỏi hay nội dung đáp án.

**Một thư viện cho mỗi task.** Dùng $D_0$ tạo mask gốc, cố định lõi và bốn bó thay thế mỗi nhánh theo §5.4 trước khi chạy so sánh. Thư viện $5\times5$ gồm một mask gốc, tám thay thế đơn và 16 thay thế đôi. Mỗi bộ chọn được tiếp cận cùng các nhóm. Pilot đo khả năng tìm cặp **bên trong thư viện**. Lặp với lõi và thư viện mới khi xác nhận để đánh giá độ phủ ngoài thư viện này.

| Thành phần | Cấu hình pilot đề xuất |
|---|---|
| Ngân sách | $K$ bằng 1% số trọng số MLP đủ điều kiện, $K_V=K/4$. Mỗi nhóm gần 32.768 trọng số. Mỗi bó thay khoảng 1/8 ngân sách nhánh, làm tròn để chi phí các lựa chọn trong cùng nhánh bằng nhau. Dùng $\rho=0{,}02$ và cùng thống kê bảo vệ |
| Chia dữ liệu | Dự kiến 480 cụm train khác nhau mỗi task. Dành lần lượt 64, 32, 64, 64, 64 cụm cho $D_0,\ldots,D_4$, thêm 64 cụm đo gradient $D_{\rm diag}$ và hai tập đánh giá $E_A,E_B$ mỗi tập 64 cụm. Mỗi lượt dùng một prompt đã khóa cho mỗi cụm |
| Học thử và học chung | 16 prompt mỗi bước optimizer, 8 rollout mới mỗi prompt. Nhiệt độ 0,8, top-p bằng 1, tối đa 2.048 token. Dùng hai batch $D_1$ cho thăm dò và bốn batch $D_3$ cho học chung. Đánh giá reward lấy mẫu trên $D_4,E_A,E_B$ với 4 chuỗi độc lập mỗi prompt |
| Trạng thái optimizer | Cùng khởi tạo AdamW đầu task và learning rate cố định $5\times10^{-6}$ trong bốn bước pilot, cùng quy tắc bảo vệ, clipping theo nhóm và weight decay giữa các mask. Khóa mọi trọng số ngoài mask kể cả tác động weight decay. Ghi chuẩn bước thực, tỷ lệ bị cắt và số prompt có reward khác nhau trong nhóm |
| Lặp lại | Ba seed ghép cặp cho mỗi task. Giữ cùng thư viện, chia cụm, thứ tự prompt và lịch seed giữa các phương pháp. Sau khi các policy khác nhau, sinh lại chuỗi theo từng policy. Mỗi seed lặp cả sàng lọc lẫn huấn luyện |

Đây là cấu hình thử nghiệm đề xuất, chưa phải kết quả chạy. [Script GSPO cục bộ](/Users/nnminh322/Desktop/personal/Continual/vlm/CPO/scripts/GSPO-CL-4B/gspo.sh) là điểm tham chiếu. Để đo đúng bốn bước, cần điều chỉnh lịch warmup, tần suất sinh rollout, khóa merger, giới hạn cập nhật theo mask và lưu đúng các mốc. Kiểm tra trên một batch rằng nhóm ngoài mask không dịch chuyển, đường gradient tới ViT còn hoạt động và khôi phục checkpoint tái tạo được bước đầu. Nếu số cụm độc lập thấp hơn dự kiến, báo quy mô thực và giữ các phần tách biệt.

**Thứ tự chạy để tránh rò rỉ.**

1. Mỗi bộ chọn dùng $D_0,D_1,D_2$ theo ngân sách đã khóa. Lưu hai bảng điểm có hướng, các chỉ số nhóm và danh sách bốn mask của từng phương pháp trước khi xem kết quả học thật. Ghi lại trạng thái sau một bước từng đối tác cho phép đo độc lập ở §7.2.
2. Từ cùng checkpoint, học chung tất cả 25 mask trên $D_3$, bốn bước mỗi mask. Lưu trạng thái ở bước 2, 3, 4. Không khởi tạo bằng trọng số của nhánh mở trễ. Mỗi phương pháp chỉ được chấm bốn checkpoint của nó ở bước 4 bằng $D_4$ và khóa quyết định thắng.
3. Bộ đánh giá biệt lập mới mở $D_{\rm diag},E_A,E_B$. Chấm cả 25 mask ở ba mốc, kể cả các cặp chưa từng được đề cử. Dùng chung kết quả của một mask khi nhiều phương pháp đề cử nó. Không đưa bảng đầy đủ vào quá trình chọn hoặc tiếp tục huấn luyện.

**Chi phí riêng của bảng tham chiếu.** Một task và một seed cần 100 bước học chung để lập bảng tham chiếu, 75 lượt đánh giá checkpoint ở ba mốc. Hai task và ba seed cần 600 bước và 450 lượt đánh giá, tương ứng 230.400 chuỗi đánh giá trên $E_A,E_B$ theo cấu hình trên. Chi phí đó dùng để kiểm toán bộ chọn. Khi triển khai V6 ở cấu hình pilot, mỗi quyết định cần 10 lượt thăm dò (20 bước), 16 bước xác nhận với 4 bước được giữ lại, tức 32 bước học dư ngoài các lần chấm và tạo mask. Ghi riêng chi phí thăm dò, gradient chẩn đoán, xác nhận và lập bảng tham chiếu.

### 7.2. H1 — Kiểm tra cầu nối ở đúng nhóm có nguy cơ bị bỏ sót

**Đo độc lập mức tín hiệu ban đầu.** Với mỗi chiều, chia $D_{\rm diag}$ thành hai nửa theo cụm. Trên từng nửa $r=1,2$, dùng (10) tại checkpoint đầu và tại các trạng thái sau bước thứ nhất của $S_b$. Trên tọa độ chuẩn hóa ở §5.1, đặt

$$
d^{(r)}_{a|b}=\hat p^{(r)}_a(\theta_1^b)-\hat p^{(r)}_a(\theta_0),\quad
s_a=\langle\hat p^{(1)}_a(\theta_0),\hat p^{(2)}_a(\theta_0)\rangle,\quad
t_{a|b}=\langle d^{(1)}_{a|b},d^{(2)}_{a|b}\rangle .
$$

Tích giữa hai nửa độc lập tránh cộng phương sai vào bình phương chuẩn như khi dùng cùng một ước lượng hai lần. Các tích có thể âm do nhiễu. Dùng $\bar t_a=(t_{a|0}+t_{a|1})/2$ cho mỗi cặp. Quy ước thăm dò gọi tín hiệu ban đầu là yếu tương đối khi $\bar t_a>0$ và $0\le s_a\le\bar t_a$. Báo riêng nhóm cả hai lựa chọn nhận đều yếu, chỉ ứng viên mới yếu và các trường hợp khác. Khi $\bar t_a\le0$ hoặc $s_a<0$, ghi chưa đủ độ phân giải cho lựa chọn đó. Báo kết quả trên toàn bộ 16 cặp trước khi phân nhóm, kể cả các cặp chưa xác định. Nếu nhóm cả hai yếu vắng mặt, pilot chưa kiểm tra được giả thiết mạnh nhất của §5.5 trên VLM.

Đây là phân tầng quan sát được, không xác nhận $p_a=0$ hay chứng minh $p_a=\eta b_a$. Đo thêm độ lặp lại của phản ứng khi **đổi đối tác** bằng tích giữa hai nửa của $d_{a|1}-d_{a|0}$. Nếu cùng lõi $B$ đã tạo ra mọi thay đổi, phản ứng với hai đối tác sẽ gần nhau. Dùng các phép đo này để phân tích sau khi khóa lựa chọn, không thêm tín hiệu đầu vào cho V6.

**Tách hai nguồn sai số tại bước 2.** Chỉ với cặp V6 đã đề cử, chạy lại phép thử ở §5.2 theo từng chiều trên hai batch đầu của $D_3$, với cùng lịch seed và cùng quy tắc clipping theo nhóm như đường học chung. Chấm lại $Q$ bằng rollout mới trên $D_{\rm diag}$ để có $\widehat R_{\rm diag}$. Lần này áp dụng từng bước $u_{a|b}$ vào bản sao sau bước chung thứ hai. Dùng $E_A,E_B$ chấm bốn trạng thái mở trễ cho từng chiều và lấy hiệu bốn ô $\widehat I^{\rm delay}_2$. Báo cả hai thành phần của đẳng thức

$$
\widehat I_2-\widehat R_{\rm diag}
=\underbrace{(\widehat I_2-\widehat I^{\rm delay}_2)}_{\delta_{\rm schedule}}
+\underbrace{(\widehat I^{\rm delay}_2-\widehat R_{\rm diag})}_{\delta_{\rm score}}.
$$

$\delta_{\rm schedule}$ cho thấy thay đổi do cập nhật ngay từ bước một, gồm cả tác động lên các rollout tiếp theo. $\delta_{\rm score}$ phản ánh sai số khi dùng tích vô hướng để chấm bước mở trễ. Cả hai đều chịu nhiễu lấy mẫu. Đây là so sánh trực tiếp về reward, khác với phần dư đã chia cho $\alpha_H$ ở (11d). Mỗi task và seed cần thêm 8 bước học thử (hai chiều, mỗi chiều hai đối tác, mỗi đối tác hai bước) và 8 trạng thái mở trễ cần chấm. Các lượt này chỉ phục vụ phân tích sau khi khóa quyết định.

**Đối chiếu dự đoán.** Từ mỗi bảng 25 mask tạo 16 giá trị $\widehat I_H$ bằng hiệu bốn ô và 16 giá trị $\widehat G_H$ bằng chênh lệch với mask gốc. Báo cho từng task, seed và chiều.

- **Thứ hạng.** Đo tương quan Spearman của $\widehat R$ với $\widehat I_H$ rồi với $\widehat G_H$ ở từng mốc. Lặp riêng cho điểm cực đại hai chiều khi đánh giá quy tắc đề cử. Nếu điểm đồng nhất hoặc phân nhóm có dưới bốn cặp, báo các giá trị gốc và không diễn giải tương quan.
- **Độ lớn.** Tính $e_H=\widehat I_H/\alpha_H-\widehat R$ theo từng chiều. Báo trung vị $|e_H|$, đồ thị $\widehat I_3$ theo $\widehat R$ với đường dự đoán hệ số 5 cố định và sai số so với dự đoán tương tác bằng 0. Không fit lại hệ số trên bảng đang kiểm tra. Tương quan cao một mình chưa kiểm chứng được hệ số 5.
- **Dấu sai lệch.** Trong mô hình lý tưởng, $e_2$ và $e_4$ có dấu ngược nhau khi $D$ đủ lớn, còn $e_3$ mất hạng bậc ba. Dùng $\Delta t$ làm chỉ dấu của thay đổi cường độ trên tọa độ chuẩn hóa. Với $P=I$ và bước gradient lý tưởng, kỳ vọng có điều kiện của $\Delta t$ xấp xỉ $\eta^2D$. Với AdamW, kiểm tra mức phù hợp về dấu như một chẩn đoán. Không coi $\Delta t$ là đo chính xác $D$.
- **Nhiễu.** So độ lặp lại của điểm giữa hai nửa $D_2$ và của $\widehat I_H$ giữa $E_A,E_B$. Nếu hai ước lượng độc lập của chính $I_H$ đã không ổn định, cần tăng độ chính xác trước khi quy thất bại cho khoảng cách giữa hai lịch học.

Nếu điểm dự báo được thứ hạng nhưng hệ số 5 sai trên GSPO, kết luận giới hạn ở năng lực sàng lọc. Nếu cả hai cùng đúng trong nhóm tín hiệu yếu nhưng nhóm đó rất hiếm, báo tỷ lệ thực tế thay vì ngoại suy cho toàn mô hình.

### 7.3. H2 — Có giảm bỏ sót cặp hữu ích ở cùng ngân sách?

**So sánh chính.** Tất cả bộ chọn đề cử một cặp ngoài mask. Danh sách $\mathcal M$ gồm cặp đó, hai thay thế đơn tương ứng và cặp gốc. Đo $\Delta_{\rm miss}$ của (13) tại $H=4$. Với từng đối chứng $b$, đặt

$$
B_4(b)=\Delta_{\rm miss}(b)-\Delta_{\rm miss}(\mathrm{V6})
=\max_{m\in\mathcal M_{\mathrm{V6}}}U_4(m)
-\max_{m\in\mathcal M_b}U_4(m).
$$

Giá trị dương nghĩa là V6 đưa được phương án tốt hơn vào danh sách trước khi chấm $D_4$. Tính chênh lệch trên từng seed ghép cặp, lấy trung bình trong mỗi task rồi cho hai task trọng số bằng nhau. Đối chứng chính là **hiệu chuẩn lại sau hai bước học chung**. So với ngẫu nhiên để kiểm tra liệu chỉ cần cho nhóm ngoài mask một cơ hội là đã đủ.

| Bộ chọn | Quy tắc đề cử trước khi chạy bảng tham chiếu |
|---|---|
| Rollout ban đầu | Chọn bó ngoài mask tốt nhất mỗi nhánh theo điểm đã chuẩn hóa của §5.1. Lặp với thêm rollout để đo ảnh hưởng của nhiễu |
| Hiệu chuẩn lại sau học chung | Học hai bước trên mask gốc bằng $D_1$. Ở điểm cuối, tạo bước dự kiến và chấm chéo trên hai nửa $D_2$ như §5.1 cho **mọi nhóm**, kể cả nhóm đóng băng. Chọn ứng viên tốt nhất từng nhánh |
| Text học trước | Cùng quy trình trên nhưng chỉ mở Text trong hai bước đầu. Đối chiếu riêng với điểm dùng lịch sử của [V5](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v5.md) |
| Ngẫu nhiên | Chọn đều một trong 16 cặp. Với bảng đã khóa, tính trung bình kết quả của 16 danh sách khả dĩ để ước lượng chính xác kỳ vọng theo phép bốc thăm, không cấp cho bộ chọn quyền xem bảng |
| Một chiều và hai chiều | So từng bảng $R^{L\to V}$, $R^{V\to L}$ với V6 lấy cực đại. Giữ nguyên các chỉ số đối tác. Thử thêm xếp theo $Q$ chưa lấy hiệu để kiểm tra giá trị của (11) |

Khôi phục cùng checkpoint trước khi xác nhận để mọi đề cử nhắm tới cùng $U_H$. So trước ở cùng bốn ô và cùng số bước mỗi ô. Trong phép so GPU-giờ, cho đối chứng dùng phần chi phí sàng lọc tiết kiệm được để tăng rollout hoặc thử thêm cặp theo lịch chốt từ lần đo thời gian độc lập. Báo riêng điều kiện này vì số ứng viên có thể khác. Thêm đối chứng mở nhiều mask ngẫu nhiên rồi hiệu chuẩn lại để tách lợi ích của thăm dò khỏi lợi ích của ghép đúng đối tác.

**Cặp nào thật sự được tìm lại?** Chuẩn hóa reward về $[0,1]$ theo miền đã biết của verifier. Mức cải thiện thực tiễn đề xuất là $\tau=0{,}01$ và dung sai cho thay thế đơn là $\epsilon_s=0{,}002$. Gọi một cặp là trường hợp cần phối hợp nếu

$$
U_{i0}-U_{00}\le\epsilon_s,\qquad
U_{0j}-U_{00}\le\epsilon_s,\qquad
U_{ij}-U_{00}\ge\tau .
$$

Báo tỷ lệ thư viện có ít nhất một cặp như vậy, tỷ lệ đề cử trúng trong các thư viện có cặp và số lần V6 tìm được cặp mà cả xếp hạng sớm lẫn hiệu chuẩn lại bỏ qua. Khi thư viện không chứa cặp phù hợp, tỷ lệ tìm trúng có điều kiện không xác định. Công bố thêm khoảng cách tới cặp tốt nhất, tỷ lệ giữ được một phương án trong $\tau$ của tốt nhất và $\Delta_{\rm select}$ sau khi dùng $D_4$. Phân theo nhóm ở §7.2 để phân biệt bị loại vì ngân sách với bị bỏ qua do tín hiệu ban đầu yếu.

**Giảm thiên lệch do chọn cực đại.** Với mỗi seed $s$, giữ nguyên các danh sách đã đề cử ở seed đó. Dùng hai seed huấn luyện còn lại trên $E_A$ để chọn cặp tham chiếu tốt nhất trong toàn thư viện và trong từng danh sách. Đánh giá những cặp đã chọn trên seed $s$ với $E_B$, sau đó đổi vai hai tập ảnh và lặp cho từng seed. Dùng cùng cách tách để phát hiện và kiểm tra lại các cặp cần phối hợp. So dấu và độ lớn trên dữ liệu độc lập. Nếu các khoảng bất định vẫn cắt ngưỡng, ghi chưa phân loại được. Ước lượng hữu hạn của $\Delta_{\rm miss}$ có thể âm khi cặp tham chiếu được xác định sai.

### 7.4. H3 — Lợi ích có phụ thuộc vào đúng đối tác và đúng ảnh?

**Kiểm tra danh tính đối tác.** Trong bảng $4\times4$ ngoài mask, xét 24 cách ghép một đối một giữa bốn bó Vision với bốn bó Text. Khóa cách ghép có tổng điểm sàng lọc lớn nhất trước khi mở bảng đánh giá. So reward học chung trung bình của cách ghép đó với trung bình của các cách ghép còn lại. Mỗi nhóm xuất hiện đúng một lần trong mỗi cách ghép, nên ảnh hưởng cộng riêng của từng nhóm bị triệt tiêu. Đây là phép kiểm tra sau sàng lọc. Luật đề cử chính vẫn là một cặp theo §5.4.

**Kiểm tra bằng chứng theo ảnh.** Với cặp được đề cử và đối chứng hiệu chuẩn lại, lấy thay đổi Vision $\Delta v$ và hai trạng thái Text $l^{(0)},l^{(4)}$ của cùng đường học. Với mọi đường cấp đặc trưng ảnh vào decoder, kể cả DeepStack, đặt

$$
h_i=Z_{v+\Delta v}(I_i)-Z_v(I_i).
$$

Giữ nguyên câu hỏi, ảnh nền và verifier của $i$. So đầu vào $Z_v(I_i)+h_i$ với $Z_v(I_i)+h_j$ từ ảnh khác có cùng cấu trúc token, ghép gần theo chuẩn dịch chuyển. Thực hiện ở cả hai trạng thái Text, giữ nguyên $\Delta v$. Gọi $F(l)$ là chênh lệch reward giữa điều kiện đúng ảnh và tráo ảnh tại $l$. Dự đoán là $F(l^{(4)})>0$ và $F(l^{(4)})-F(l^{(0)})>0$ nếu Text học được cách khai thác phần bằng chứng mới phụ thuộc ảnh. Với biến đổi chung cho mọi ảnh, $F$ bằng 0.

Báo đủ bốn reward, tỷ lệ ghép được và độ dài câu trả lời. So trực tiếp mức tăng lợi thế đúng ảnh của V6 với đối chứng hiệu chuẩn lại trên cùng tập cặp ảnh. Nếu cả hai tăng như nhau, kết quả này chưa giải thích được lợi thế riêng của V6. Kiểm tra thêm trên các câu hỏi khác của cùng ảnh khi có. Tráo đặc trưng có thể tạo đầu vào ngoài phân phối, nên đọc kết quả cùng reward sinh tự nhiên. Nếu chỉ hoán vị đối tác làm mất lợi thế nhưng tráo ảnh không có tác động, có bằng chứng về tương tác tham số, còn diễn giải bằng modality mismatch vẫn cần kiểm chứng. Không dùng hai phép can thiệp này để tạo nhãn Vision hay chọn mask.

### 7.5. Khi nào pilot đủ sức trả lời?

- **Bắt đầu nhỏ.** Đo bộ nhớ, thời gian, số prompt có phương sai reward và độ lặp lại gradient ở một lần chạy kỹ thuật trước khi khóa cấu hình. Nếu rollout đồng nhất hoặc bước thực bằng 0, kiểm tra verifier, mask, lịch học và số lần sinh lại. Báo tỷ lệ thiếu tín hiệu, giữ cả các prompt khó trong báo cáo.
- **Báo độ bất định.** Mỗi task trình bày riêng từng seed và chênh lệch ghép cặp. Lấy mẫu lại theo cụm ảnh, giữ nguyên mọi ô và mọi mốc của cùng cụm. Khoảng 95% theo ảnh có điều kiện trên các lần huấn luyện đã chạy. Ba seed và một thư viện mỗi task chỉ cho kết quả thăm dò. Không coi 16 hiệu số dùng chung ô gốc, 25 mask hay các rollout của cùng prompt là các mẫu độc lập.
- **Kiểm tra khả năng phân giải.** Dùng độ lệch chuẩn $s$ của chênh lệch reward theo cụm trong một lần đo độc lập để ước tính sơ bộ số cụm cần cho nửa độ rộng $w$ của khoảng 95% bằng $(1{,}96s/w)^2$. Ví dụ, nếu $s=0{,}1$ và $w=\tau/2=0{,}005$, phép tính cho khoảng 1.537 cụm. Khi đó 128 cụm của pilot chỉ phù hợp để ước lượng phương sai và nhận diện các hiệu ứng lớn. Cần tính riêng độ phân giải tại ngưỡng nhỏ hơn $\epsilon_s$ trước khi kết luận một thay thế đơn không có ích. Tính riêng nhu cầu lặp huấn luyện theo phương sai giữa seed. Không hạ ngưỡng sau khi xem bảng.
- **Quyết định mở rộng.** Ưu tiên chạy xác nhận khi $B_4$ dương so với cả hiệu chuẩn lại và ngẫu nhiên trên hai bối cảnh, có trường hợp tìm lại được cặp cần phối hợp, và phép kiểm tra đúng đối tác, đúng ảnh cùng ủng hộ cơ chế. Nếu kết quả khác nhau giữa hai task, báo rõ điều kiện thành công và lặp trên thư viện mới trước khi kết luận. Nếu điểm lặp lại được nhưng không thu hẹp bỏ sót trong mức sai số đủ nhỏ, xem lại phép sàng lọc trước khi chạy toàn chuỗi.

## 8. Xác nhận trên chuỗi continual learning không replay

Pilot đánh giá năng lực phát hiện cặp hữu ích ở đầu một task mới. Để đánh giá khả năng giữ kiến thức cũ, chạy riêng chuỗi MedBookVQA → Navigation → We-Math2.0 → Puzzle → FinMME, thứ tự đảo và một thứ tự bốc trước. Khóa phương pháp trên dữ liệu phát triển, dùng các cụm xác nhận chưa xem. Giữ nguyên bộ chọn khi chuyển sang Puzzle, FinMME và một VLM có giao diện thị giác khác. Cho phép dùng train hiện tại để hiệu chuẩn theo đúng thiết lập học liên tục. Chỉ bộ đánh giá giữ test cũ.

Đo chất lượng chọn mask với phân bổ cố định trước, rồi thay $K_V$ từ $K/4$ sang $K/8,K/2$ và thử riêng toàn bộ ngân sách ở một nhánh khi khả thi. So với GSPO cập nhật đầy đủ, CPO tham chiếu, chỉ Text, chỉ Vision, chỉ giao diện và các đối chứng tốt nhất ở §7.3. Thử thay hai bó cùng nhánh hoặc chia ngẫu nhiên để đánh giá mức đặc thù đa phương thức. Tách hiệu ứng bảo vệ theo §5.8 bằng cách so ở cùng độ lớn dịch chuyển thực.

Trong lần chạy hoàn chỉnh, chỉ xác nhận danh sách của bộ chọn và giữ nguyên trạng thái optimizer thắng. Dùng các tập $D_0,\ldots,D_4$ theo tỷ lệ đề xuất 10%, 10%, 10%, 50%, 20% của train hiện tại. Không cần các tập chẩn đoán và bảng 25 mask. So thêm kết quả cuối task để kiểm tra lợi thế ngắn hạn có kéo dài không. Đo chi phí trên cùng phần cứng và khớp tổng GPU-giờ. Cho phép đối chứng giữ các bước khởi động và dùng thời gian còn lại để tăng rollout, thử thêm mask hoặc học lâu hơn theo lịch định trước.

Cho $a_{i,j}$ là điểm test của task $j$ sau task $i$, $a_{0,j}$ là điểm gốc. Với $N$ task, quy đổi điểm từng task về cùng thang và tính

$$
\begin{aligned}
\mathrm{Final}&=\frac1N\sum_{j=1}^{N} a_{N,j},\\
\mathrm{Learn}&=\frac1N\sum_{j=1}^{N}(a_{j,j}-a_{j-1,j}),\\
\mathrm{Forget}&=\frac1{N-1}\sum_{j<N}(a_{j,j}-a_{N,j}).
\end{aligned}
\tag{17}
$$

Báo toàn bộ ma trận $a$, mức rơi từ điểm tốt nhất trong quá khứ và cả trường hợp Forget âm. So quên ở cùng mức Learn trong miền kết quả giao nhau. Không dùng test cũ để thay mask, chọn checkpoint hay chỉnh tham số. Lặp trên các thư viện mới, dự kiến ít nhất năm seed và tăng theo phương sai pilot trước khi mở test. Báo khoảng bất định theo seed và cụm ảnh với từng thứ tự học, số token sinh, thời gian thăm dò, bộ nhớ đỉnh và Final theo GPU-giờ. Chốt trước dung sai so Learn và mức quên chấp nhận được. Nếu kiểm định nhiều giả thuyết xác nhận, tách so sánh chính và hiệu chỉnh các kiểm định còn lại.

## 9. Kết quả nào sẽ thay đổi kết luận?

| Kết quả quan sát được | Kết luận hợp lý |
|---|---|
| Tín hiệu ban đầu quá nhiễu hoặc cả hai nhánh đều đứng yên | Chưa phân biệt được thiếu tín hiệu do lấy mẫu với thiếu hướng cập nhật. Đổi mask đơn thuần có thể không giúp |
| Thư viện hiếm khi có cặp tốt bị bỏ sót | Cơ chế có thể tồn tại nhưng ít quan trọng trong không gian đã thử |
| $I_3$ khác $5R$ rõ rệt trên GSPO nhưng điểm vẫn giữ được thứ hạng | Thu hẹp phát biểu định lượng về mô hình lý tưởng, đánh giá tiếp lợi ích đề cử |
| Dự báo tốt $I_H$ nhưng $B_4$ không tăng | Kiểm tra chi phí cơ hội $C_H$ và việc lấy cực đại hai chiều. Tương tác mạnh chưa đủ để quyết định thay cặp |
| Giảm bỏ sót nhưng chọn sai trên $D_4$ | Kiểm tra số cụm đánh giá và phương sai khi học lại. Tách riêng mất mát sau xác nhận |
| Thắng hiệu chuẩn muộn nhưng ngang thử ngẫu nhiên ở cùng chi phí | Có bằng chứng cho thăm dò ngoài mask. Chưa xác lập lợi ích của ghép đúng đối tác |
| Lợi thế không phụ thuộc ảnh hoặc chỉ cần thay giao diện | Thu hẹp diễn giải về tương tác giữa ViT và LLM |
| Có lợi ở bước 4 nhưng mất lợi thế cuối task hoặc quên nhiều hơn ở cùng Learn | Chưa đạt mục tiêu continual learning |
| Tìm lại nhiều cặp bị bỏ sót hơn, cần đúng đối tác và đúng ảnh, tăng Final ở cùng GPU-giờ và giữ được kiến thức cũ ở cùng Learn | Có bằng chứng cho cả cơ chế chọn cặp và giá trị thực dụng trong các điều kiện đã thử |

**Phạm vi đóng góp.** Một câu hỏi chỉ giám sát một phần thông tin của ảnh. Khi cách LLM khai thác thông tin đó thay đổi, chính những nhóm Vision bị rollout ban đầu xếp thấp có thể trở nên hữu ích. Chiều ngược lại cũng có thể xảy ra. V6 đưa ra một cách kiểm tra trực tiếp hai khả năng này bằng cách thay đối tác và một điều kiện toán học để liên hệ phản ứng quan sát được với học chung. Giá trị của phương pháp phụ thuộc vào số cặp thực sự tìm lại được trên ảnh độc lập, chi phí tìm kiếm và mức quên sau cả chuỗi. Các kết quả đã kiểm tra ở §6 chỉ thuộc mô hình nhỏ. Thực nghiệm VLM ở §7–8 là kế hoạch kiểm chứng.
