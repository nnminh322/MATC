# Khi hai nhánh học cùng nhau, rollout ban đầu bỏ sót những tham số nào?

**Chọn cặp ticket Vision–Text trong học liên tục bằng RLVR không replay**  
Đề xuất nghiên cứu · Phiên bản 6 · 16/12/2026  
[Từ bản gốc tới V6, các phản biện và quyết định sửa đổi](/Users/nnminh322/Desktop/personal/Continual/vlm/research_evolution.md) · [Kiểm tra ví dụ chọn cặp](/Users/nnminh322/Desktop/personal/Continual/vlm/check_proposal_v6.py)

## Tóm tắt

Một bộ mã hóa ảnh có thể cung cấp bằng chứng cho nhiều câu hỏi. Phần thưởng cho một câu trả lời lại chỉ phản ánh những quyết định mà chính sách hiện tại đã thực hiện. Sự chênh lệch này tạo ra điểm mù khi dùng rollout để chọn tham số được phép học. Một nhóm Vision có thể chưa nhận được tín hiệu vì mô hình ngôn ngữ chưa biết đọc đặc trưng tương ứng. Theo chiều ngược lại, một nhóm Text có thể chưa nhận được tín hiệu vì Vision chưa tạo ra bằng chứng mà nó có thể khai thác. Nếu đóng băng cả hai nhóm dựa vào một lần đo ở đầu task, quá trình học tiếp theo có thể không bao giờ cho thấy giá trị của chúng.

Chúng tôi đề xuất đánh giá giá trị của một nhóm **có điều kiện theo nhóm ở nhánh kia được phép cập nhật**. Trên các bản sao của cùng checkpoint, phương pháp thay có kiểm soát một phần ticket, thực hiện bước học thử và đo phản ứng của các nhóm chưa mở ở nhánh đối diện. Sau khi sàng lọc theo cả hai chiều, thuật toán cho các cặp ứng viên học chung từ đầu đoạn và chọn theo reward trên ảnh độc lập. Bộ chọn sử dụng verifier có sẵn và không cần nhãn thuộc tính, nhãn vùng ảnh hay quy tắc suy ra bằng chứng riêng cho từng task.

Trong mô hình gradient ascent đồng thời với bước nhỏ, chúng tôi chỉ ra rằng lợi ích của việc thêm một nhóm có gradient ban đầu bằng 0 có thể xuất hiện ở bậc ba theo bước học. Khi ngân sách cố định, hai thay thế riêng lẻ đều có thể làm giảm reward nhưng thay cả cặp lại cải thiện. Thí nghiệm quyết định sẽ kiểm tra liệu can thiệp hai chiều có giúp tìm được nhiều cặp như vậy hơn so với hiệu chuẩn lại sau học chung và tìm kiếm ngẫu nhiên ở cùng GPU-giờ hay không. Hiệu quả trên VLM thực, mức quên và khả năng chuyển giao sang họ task mới vẫn là các giả thuyết cần kiểm chứng.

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
| Mở cả hai nhánh làm thay đổi quỹ đạo optimizer | Khôi phục checkpoint rồi huấn luyện chung cả cặp | Điểm sàng lọc không dự báo được lợi ích học thật |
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

Dòng đầu hỏi liệu việc đổi Vision có làm cán cân giữa hai lựa chọn Text nghiêng về $l_j$ hay không. Việc trừ lần thứ hai loại ảnh hưởng cộng chung của một nhóm vốn đã mạnh với cả hai đối tác. Nếu từng điểm $Q$ ước lượng sai khác với lợi ích mở trễ thật nhiều nhất $\epsilon$, sai số của mỗi hiệu số so với tương tác **mở trễ** tương ứng không quá $4\epsilon$ theo bất đẳng thức tam giác. $\epsilon$ bao gồm sai số lấy mẫu và phần dư (9). Cùng cận $4\epsilon$ áp dụng cho giá trị lớn hơn giữa hai chiều nếu cận ban đầu đúng đồng thời cho mọi ô. Do đó nếu cặp dẫn đầu về tương tác mở trễ thật cách cặp thứ hai hơn $8\epsilon$, phép sàng lọc sẽ giữ được nó. Đây là điều kiện đủ về độ phân giải của phép đo. Chưa có cận tương tự cho khoảng cách đến $I_H$ khi mở cả cặp từ đầu.

Chia $D_2$ thành hai phần bằng nhau theo cụm ảnh. Lấy trung bình hai điểm ước lượng và ghi riêng dấu của từng phần. Đề cử cặp có $\max\{\widehat R^{V\to L}_{ij},\widehat R^{L\to V}_{ij}\}$ lớn nhất. Một chiều có thể đủ để khởi động cả quá trình. Giữ nguyên chỉ số $(i,j)$, giải hòa theo thứ tự đã bốc trước. Kể cả khi điểm lớn nhất âm, thử cặp đứng đầu trong thí nghiệm với số lần thử cố định. Ghi riêng trường hợp toàn bộ tín hiệu bằng 0. So với xếp theo giá trị $Q$ chưa lấy hiệu và xếp từng nhánh độc lập để lượng hóa chi phí của việc ưu tiên tương tác.

Có $P=n_V+n_L+2$ lượt thử, tính cả hai lựa chọn gốc. Một lượt tạo bước cho mọi ứng viên ở nhánh nhận bằng một lần backward tại bước hai, rồi chấm tất cả bằng một lần backward trên $D_2$ nếu đủ bộ nhớ. Số lượt tăng tuyến tính theo tổng số bó được thử ở hai nhánh. Bảng điểm và chi phí ghép cặp vẫn có $n_V n_L$ phần tử. Việc lấy gradient cho nhóm ngoài mask có thể tốn gần bằng lan truyền ngược toàn mô hình.

**Biến thể khi có nhiều vị trí.** Có thể thử đồng thời nhiều phép thay cùng nhánh với các dấu $a_s$ độc lập, đều trên $\{-1,+1\}$, dấu dương dùng nhóm mới và dấu âm giữ nhóm gốc. Gọi $Y_j(a)$ là chênh lệch điểm giữa nhóm nhận mới và cũ. Với hai mask bù nhau trên các vị trí thử, đổi biến $a\mapsto-a$ cho

$$
\mathbb E[a_s(Y_j(a)-Y_j(-a))]
=\mathbb E[Y_j\mid a_s=1]-\mathbb E[Y_j\mid a_s=-1].
$$

Đây là tác động trung bình trên các lựa chọn còn lại. Một cặp chỉ tốt trong cấu hình hiếm có thể bị trung bình che lấp. Nếu dùng biến thể này, phải chấm lại các ứng viên tốt nhất trong cùng lõi $B$ trước khi học chung. Cấu hình chính chỉ đổi một vị trí mỗi nhánh.

### 5.5. Xác nhận bằng quỹ đạo học chung

Khóa danh sách bốn phương án ở §3.2 với $(v_1,l_1)$ là cặp vừa đề cử. Khôi phục $\theta_0$ và trạng thái optimizer riêng cho từng phương án. Huấn luyện cả hai nhánh ngay từ bước đầu trong $H$ bước trên $D_3$. Chấm mỗi checkpoint bằng reward trung bình trên $D_4$ với cùng số rollout mỗi prompt. Chọn giá trị cao nhất, ưu tiên ít thay thế hơn khi hòa rồi dùng thứ tự đã định. Giữ cả trọng số và trạng thái optimizer của phương án thắng, tiếp tục số bước còn lại với mask đã khóa. Một phương án đóng băng thêm chỉ được đưa vào biến thể mà tất cả đối chứng có cùng số lựa chọn.

| Thứ tự | Trạng thái được giữ | Quyết định |
|---|---|---|
| Chọn sớm | Checkpoint đầu task, mask gốc và các bó thay thế | Ấn định ngân sách, phần chung và không gian tìm kiếm |
| Thử Vision → Text rồi Text → Vision | Bảng điểm (8), bỏ trọng số học thử | Đề cử một cặp dựa vào (11) |
| Xác nhận | Bốn checkpoint sau $H$ bước, có thể lưu tuần tự | Dùng $D_4$ chọn giữa giữ, đổi riêng và đổi cả cặp |
| Học tiếp | Một checkpoint và mask thắng | Hoàn tất task, lưu thống kê bảo vệ rồi bỏ các bản thử |

Ngoài tạo mask gốc, chi phí gồm $2P$ bước thử, $P$ lần chấm có gradient, $4H$ bước xác nhận và bốn lần đánh giá trên $D_4$. Có $H$ bước xác nhận được dùng tiếp. So với một lần học duy nhất, phần dư huấn luyện là $2P+3H$ bước nếu cùng kích thước batch, chưa kể các lần chấm. Thực tế phải cộng token sinh, forward, backward, bộ nhớ, sao chép trạng thái và chi phí thống kê. Không suy ra tăng tốc từ tỷ lệ tham số được mở.

### 5.6. Bảo đảm nào đến từ vòng xác nhận?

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

### 5.7. Bảo vệ kiến thức cũ khi không replay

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

## 6. Một cặp ẩn mà hiệu chuẩn lại trên mask gốc không nhận diện được

### 6.1. Xây dựng bài toán

Xét ảnh mang dấu $X\in\{-1,+1\}$, đáp án đúng là $X$. Vision trả về $Z_v(X)=X(1,v_0,\ldots,v_m)$. Text dự đoán $+1$ với xác suất $1/2+X(J-1/2)$, trong đó

$$
J=\tfrac12+0{,}05v_0+0{,}04l_0+
0{,}03\sum_{j=1}^{m}l_j+\kappa v_{i^*}l_{j^*}.
\tag{16}
$$

Biểu thức này thực hiện được từ $Z_v$ vì tọa độ đầu bằng $X$ và mỗi tọa độ còn lại bằng $Xv_i$. Trong miền đang xét các xác suất hợp lệ và reward đúng sai có kỳ vọng $J$. Cặp chỉ số $(i^*,j^*)$ nằm trong $\{1,\ldots,m\}^2$. Khởi tạo tất cả tham số bằng 0. Mỗi mask được mở đúng một tọa độ Vision và một tọa độ Text. Cập nhật đồng thời hai bước, mỗi bước cộng $0{,}1$ lần dấu gradient kỳ vọng, quy ước dấu của 0 bằng 0. Chọn cập nhật theo dấu để dễ tính tay và kiểm tra ngoài giả thiết optimizer của (6).

Điểm ban đầu xếp $v_0,l_0$ cao nhất ở hai nhánh. Khi học trên cặp đó, mọi $v_i,l_j$ ngoài mask đều giữ nguyên ở 0. Trên **toàn bộ đường học này**, reward và mọi đạo hàm bậc nhất đều giống nhau với mọi cặp ẩn. Từng nhóm Vision ngoài mask có gradient 0. Từng nhóm Text ngoài mask có gradient $0{,}03$.

**Mệnh đề 2.** Giả sử cặp ẩn phân phối đều và bộ chọn chỉ quan sát reward kỳ vọng cùng gradient kỳ vọng bậc nhất trên đường học gốc, không có thông tin phụ về chỉ số ẩn. Với $\kappa=0{,}9$, một danh sách chứa tối đa $k$ cặp ngoài mask có xác suất chứa cặp tốt nhất sau hai bước không quá $\min(1,k/m^2)$.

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

### 6.3. Kiểm tra lại

[Mã kiểm tra V6](/Users/nnminh322/Desktop/personal/Continual/vlm/check_proposal_v6.py) dùng số hữu tỉ, $m=4$, duyệt 16 vị trí cặp ẩn, hai chiều và hai mức $\kappa$. Trong cả 64 cấu hình, cặp đề cử đúng vị trí ẩn và phương án thắng trong bốn ô trùng với nghiệm duyệt hết 25 mask. Với $m=4$, sàng lọc hai chiều đã cần 10 lượt. Lợi ích chi phí so với các cách tìm khác vẫn phải đo.

[Kiểm tra khai triển và phản ví dụ gần 0](/Users/nnminh322/Desktop/personal/Continual/vlm/check_bidirectional_tickets.py) đối chiếu hệ số (6) trong mô hình song tuyến tính. [Kiểm tra phản biện V5](/Users/nnminh322/Desktop/personal/Continual/vlm/check_review_v5.py) minh họa trường hợp ngoại suy từ Text làm mất ứng viên trước khi xác nhận. Có thể chạy tại thư mục chứa proposal.

~~~sh
python3 -B -W error check_proposal_v6.py
python3 -B -W error check_bidirectional_tickets.py
python3 -B -W error check_review_v5.py
~~~

Các phép tính trên dùng ví dụ có cấu trúc đã biết. Trên VLM, một đối tác có thể làm tăng nhiều điểm cùng lúc, tác động có thể xuất hiện muộn hơn hai bước và ước lượng gradient có phương sai lớn. Khi ấy truy vấn ngoài mask chỉ có giá trị nếu cải thiện độ phủ đủ để bù chi phí.

## 7. Thực nghiệm quyết định

### 7.1. H1 — Can thiệp tìm được cặp bị hiệu chuẩn thông thường bỏ sót

**Đơn vị thử.** Một checkpoint đầu task, một lõi $B$, năm lựa chọn Vision và năm lựa chọn Text. Cố định thư viện trước khi chạy các bộ chọn. Mỗi bộ chọn thấy cùng không gian 25 cặp. Chạy độc lập toàn bộ 25 mask trên $D_3$ từ cùng trạng thái, lưu mốc $H=2,4,8$. Bộ đánh giá tách biệt chấm trên các cụm chưa dùng để sàng lọc hoặc chọn checkpoint. Chỉ mở bảng đầy đủ sau khi mọi danh sách và quyết định đã khóa. Lặp với nhiều lõi, seed, task và checkpoint. Đây là chi phí nghiên cứu để đo (13), không đưa thông tin từ bảng vào bộ chọn.

**Đối chứng.** So từng cách đề cử một cặp thay thế rồi dùng chung bốn ô. Bổ sung thử nghiệm cho phép chọn bốn mask bất kỳ để kiểm tra chi phí của ràng buộc này.

| Đối chứng | Giả thuyết cạnh tranh |
|---|---|
| Gradient ở đầu task, chuẩn hóa theo tầng, tăng rollout | Vấn đề chỉ là thang đo hoặc nhiễu |
| Học Text trước rồi hiệu chuẩn lại, so thêm với lịch sử của [V5](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v5.md) | Đợi LLM học đã đủ |
| Học chung trên mask gốc rồi tính lại gradient **mọi nhóm**, kể cả nhóm đóng băng | Điểm mới chỉ đến từ việc chọn muộn |
| Học chung ngắn trên mask dày hoặc nhiều mask ngẫu nhiên rồi hiệu chuẩn lại | Quyền được thử ngoài mask đã đủ, không cần giữ thông tin đối tác |
| Tìm cặp ngẫu nhiên, thay tham lam từng nhánh, tìm cặp theo tổng điểm riêng | Thêm lượt thử hoặc chọn hai nhóm mạnh độc lập đã đủ |
| Chỉ một chiều, chấm $Q$ chưa lấy hiệu, lấy tích hai chiều, hoán vị đối tác | Hai hướng và danh tính đối tác không giúp tìm cặp |
| Thay hai nhóm trong cùng nhánh hoặc hai phần chia ngẫu nhiên có chi phí tương ứng | Cơ chế đến từ tương tác tham số chung, thiếu bằng chứng đặc thù đa phương thức |

Đối chứng chấm muộn được khôi phục điểm đầu khi đo năng lực đề cử cho cùng $U_H$. Trong so sánh thực dụng, cho phép nó giữ các bước đã học và dùng toàn bộ thời gian tiết kiệm được. Với hoán vị, dùng nhiều đề cử trên cùng một thư viện rồi hoán vị đối tác giữa chúng, giữ nguyên phân phối nhóm của từng nhánh. Nếu chỉ có một đề cử, ghép lại với đối tác có chi phí và điểm ban đầu gần nhất, ghi rõ đây là đối chứng ghép gần đúng.

**Chỉ số chính.** Đo phần bỏ sót ở (13) theo điểm reward, tỷ lệ đưa được một cặp cách tốt nhất không quá $\tau$ vào danh sách và phần mất thêm khi chọn theo $D_4$. Chốt $\tau$ trước khi mở kết quả. Để giảm thiên lệch do lấy cực đại của 25 ước lượng nhiễu, dùng một nửa các lần lặp độc lập để xác định cặp tham chiếu trong thư viện và trong từng danh sách, nửa kia để chấm các cặp đã khóa rồi đổi vai. Báo cả độ ổn định của cặp tham chiếu. Đây là ước lượng hữu hạn của chênh lệch, có thể âm do nhiễu và sai số xác định cặp tốt nhất.

**Kiểm tra điểm mù.** Đếm riêng các trường hợp hai thay thế đơn không hơn phương án gốc trong dung sai đã chốt nhưng thay cả cặp tăng ít nhất $\tau$. Kiểm tra lại các dấu trên lần lặp độc lập. Báo tỷ lệ có đủ độ chính xác để kết luận. Tách nhóm bị loại vì ngân sách khỏi nhóm có lợi ích ban đầu thật sự nhỏ bằng thử một bước độc lập và cận trên cho lợi ích đó. Khoảng tin cậy rộng là kết quả chưa xác định. Một chiến thắng trung bình mà không tìm lại được cặp bị bỏ sót chỉ ủng hộ hiệu quả thực dụng của bộ chọn.

### 7.2. H2 — Lợi ích liên quan đến bằng chứng thị giác của ảnh cụ thể

Một hiệu ứng giữa hai khối tham số cũng có thể xuất hiện trong LLM thuần. Để kiểm tra diễn giải ở (2), trên các cặp đã khóa, giữ cố định thay đổi Vision $\Delta v$ và tạo

$$
h_i=Z_{v+\Delta v}(I_i)-Z_v(I_i).
$$

Với cùng câu hỏi và verifier của ảnh $i$, đo reward khi decoder nhận $Z_v(I_i)+h_i$ và khi nhận $Z_v(I_i)+h_j$ của một ảnh khác cùng cấu trúc token, ghép theo độ lớn thay đổi. Thử cả trước và sau thay đổi Text, giữ nguyên $\Delta v$ trong hai lần đo. Lấy chênh lệch giữa lợi thế dùng đúng $h_i$ ở hai trạng thái Text. Nếu thay đổi chỉ thêm một vector chung cho mọi ảnh, lợi thế này bằng 0. Báo đủ bốn giá trị, tỷ lệ ghép được và sai số. Ghép sai có thể gây lệch phân phối, nên cần đọc cùng kết quả sinh tự nhiên trên ảnh thật.

Khi có nhiều câu hỏi trên cùng ảnh, đo thêm tác động lên các câu khác chưa tham gia chọn nhóm. So sánh với mở riêng giao diện, chỉ Text, chỉ Vision và kiểm soát độ dài chuỗi, số token ảnh cùng phương sai reward. Chỉ dùng những phép can thiệp này để phân tích. Nếu hoán vị đối tác, thay đổi trong cùng nhánh và tráo phần thay đổi ảnh đều không làm suy giảm lợi thế, cách giải thích bằng modality mismatch chưa có đủ bằng chứng.

### 7.3. H3 — Lợi thế còn lại sau khi tính chi phí học liên tục

Dùng [Qwen3-VL-4B-Instruct](https://arxiv.org/abs/2511.21631) và [MRCL đã hiệu chỉnh](https://huggingface.co/datasets/MaolinLuo/MRCL/blob/main/README.md) cho thử nghiệm đầu. Chuỗi tham chiếu là MedBookVQA → Navigation → We-Math2.0 → Puzzle → FinMME. Với DeepStack, tính mọi đường cấp đặc trưng ảnh vào decoder. Chạy thêm thứ tự đảo và một thứ tự bốc trước. Khóa thiết kế trên tập phát triển tách riêng, giữ nguyên khi chuyển sang họ bài toán chưa dùng để chọn siêu tham số và một VLM có giao diện thị giác khác. Cho phép dùng train của task mới để chọn ticket theo đúng thiết lập continual learning. Verifier đi kèm task, bộ chọn không phân tích luật giải hay cấu trúc đáp án.

Cho $a_{i,j}$ là điểm test của task $j$ sau task $i$, $a_{0,j}$ là điểm gốc. Với $N$ task, quy đổi điểm từng task về cùng thang và tính

$$
\begin{aligned}
\mathrm{Final}&=\frac1N\sum_{j=1}^{N} a_{N,j},\\
\mathrm{Learn}&=\frac1N\sum_{j=1}^{N}(a_{j,j}-a_{j-1,j}),\\
\mathrm{Forget}&=\frac1{N-1}\sum_{j<N}(a_{j,j}-a_{N,j}).
\end{aligned}
\tag{17}
$$

Báo toàn bộ ma trận $a$, kể cả khi Forget âm, và mức rơi từ điểm tốt nhất trong quá khứ. Chỉ bộ đánh giá giữ test cũ. Không dùng các điểm này để thay mask, chọn checkpoint hoặc chỉnh tham số trong chuỗi. So với GSPO cập nhật đầy đủ, CPO theo cấu hình tham chiếu, chia hết ngân sách cho Text, chia hết cho Vision khi khả thi và các đối chứng mạnh nhất ở H1. So cơ chế bảo vệ ở cùng chuẩn dịch chuyển thực và so quên ở cùng mức Learn trong miền kết quả giao nhau.

Hai cách khớp ngân sách trả lời hai câu hỏi riêng. Đầu tiên, cố định số trọng số, số phương án xác nhận, số bước mỗi phương án và số bước học hữu dụng để đo chất lượng đề cử. Sau đó, cố định GPU-giờ tổng trên cùng phần cứng, cho phép đối chứng dùng thời gian còn lại để tăng rollout, thử thêm mask hoặc học lâu hơn theo lịch chọn trước. Báo chi phí tìm kiếm theo phần trăm thời gian task, token sinh, bộ nhớ đỉnh và điểm cuối theo thời gian. Nếu thắng ở phép so thứ nhất nhưng thua ở phép so thứ hai, chỉ có bằng chứng về chất lượng đề cử.

### 7.4. Cấu hình khởi điểm và độ bất định

Đây là thông số đề nghị cho pilot, cần khóa trước thử nghiệm xác nhận.

| Thành phần | Lựa chọn ban đầu |
|---|---|
| Mask | $K$ bằng 1% trọng số MLP đủ điều kiện, nhóm gần 32.768 trọng số, $K_V=K/4$. Thử thêm $K_V=K/8,K/2$. Mỗi vị trí thay gần 1/8 ngân sách của nhánh, làm tròn theo nhóm, báo chi phí thật |
| Tìm kiếm | $n_V=n_L=4$, hai bước thử, $H=4$ chính, đo thêm 2 và 8. Với $P=10,H=4$ có 32 bước học dư, cộng phần chấm. Bán kính khởi điểm $\rho=0{,}02$ |
| Tập train | Chia cụm cho $D_0,\ldots,D_4$ theo tỷ lệ 10%, 10%, 10%, 50%, 20%. Dùng tối đa một prompt mỗi cụm mỗi lượt chấm. Sau khi chọn có thể dùng lại train hiện tại như nhau giữa các phương pháp |
| Sinh và học | 8 rollout mỗi prompt, nhiệt độ 0,8, top-p bằng 1, tối đa 2.048 token. Đối chiếu [script GSPO cục bộ](/Users/nnminh322/Desktop/personal/Continual/vlm/CPO/scripts/GSPO-CL-4B/gspo.sh), khóa optimizer và áp mask từ task đầu. Chỉ so khi các phương pháp có cùng quy tắc dừng và kiểm tra đáp án |
| Độ bất định | Ba seed ghép cặp cho pilot. Chọn số seed xác nhận theo phương sai pilot và ngưỡng hiệu ứng tối thiểu, dự kiến ít nhất năm. Báo từng seed, task, thứ tự và khoảng tin cậy 95% cho chênh lệch ghép cặp, lấy mẫu lại theo seed và cụm ảnh trong từng điều kiện |

Đặt trước trần rollout, cách xử lý reward đồng nhất, mức cải thiện thực tiễn $\tau$, dung sai so Learn và một so sánh chính với hiệu chuẩn lại sau học chung ở $H=4$. Với các đối chứng còn lại, báo khoảng bất định và hiệu chỉnh đa kiểm định nếu đưa ra nhiều kết luận xác nhận. Nếu không đủ cụm độc lập, giảm số quyết định thích nghi, giữ riêng dữ liệu chấm và công bố độ thiếu chính xác.

## 8. Kết quả nào sẽ thay đổi kết luận?

| Kết quả quan sát được | Kết luận hợp lý |
|---|---|
| Hầu hết thư viện không có cặp tốt bị bỏ sót | Cơ chế có thể tồn tại về toán học nhưng ít quan trọng ở quy mô đã thử |
| Có cặp ẩn, phép thử hai bước không thu hẹp phần bỏ sót | Điểm (11) hoặc phạm vi lấy mẫu chưa đủ. Kiểm tra riêng độ phủ, nhiễu và chân trời trước khi mở rộng |
| Đề cử tốt nhưng chọn sai trên $D_4$ | Đo lại phương sai đánh giá và độ lặp lại khi học từ đầu |
| Thắng hiệu chuẩn lại nhưng ngang thử mask ngẫu nhiên ở cùng chi phí | Bằng chứng ủng hộ thăm dò ngoài mask. Chưa xác lập lợi ích của dùng đúng đối tác |
| Nâng reward mà không phụ thuộc ảnh hoặc chỉ cần mở projector | Thu hẹp diễn giải về phối hợp ViT–LLM |
| Cải thiện sau $H$ bước nhưng mất lợi thế cuối task hoặc tăng quên ở cùng Learn | Chưa giải quyết được bài toán học liên tục |
| Giảm bỏ sót, phụ thuộc đúng ảnh và đúng đối tác, cải thiện Final ở cùng chi phí và không tăng quên tại mức Learn tương đương | Có cơ sở thực nghiệm cho cả cơ chế chọn cặp và giá trị trong học liên tục ở các điều kiện đã thử |

**Phạm vi đóng góp.** V6 cho một lý do toán học để thử nhóm có gradient bằng 0, một ví dụ phân biệt thăm dò đối tác với hiệu chuẩn lại trên cùng mask, và một quy trình có thể bác bỏ bằng thí nghiệm nhỏ. Nó chưa có bảo đảm tìm cặp tối ưu cho mạng sâu, thoát trạng thái cả hai nhánh đều đứng yên, hay chuyển lợi ích ngắn hạn thành bảo toàn dài hạn. Thí nghiệm đầu tiên nên là thư viện 25 mask ở H1. Kết quả quan trọng nhất là phần lợi ích bị bỏ sót giảm bao nhiêu trên mỗi GPU-giờ, với sai số đủ nhỏ để phân biệt với hiệu chuẩn lại sau học chung.
