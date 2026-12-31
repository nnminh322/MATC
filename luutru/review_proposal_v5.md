# Phản biện ICML — Lịch sử gradient khi đóng băng ViT dự báo được điều gì sau khi mở ViT?

*Nhận xét về [proposal V5](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v5.md). Các công thức đánh số (1)–(15) thuộc proposal. Các phản ví dụ dưới đây là phân tích độc lập, có [mã kiểm tra](/Users/nnminh322/Desktop/personal/Continual/vlm/check_review_v5.py). Chưa có kết quả huấn luyện VLM.*

## Khuyến nghị

**Reject nếu nộp như một bài báo ở trạng thái hiện tại. Độ tin cậy cao đối với nhận xét lý thuyết.** V5 đã xác định được một câu hỏi đa phương thức đáng nghiên cứu. Bài viết cũng chủ động nêu khả năng xu hướng bão hòa, giữ mask hiệu chuẩn muộn trong danh sách và đề xuất đối chứng khớp chi phí. Những điểm này khiến giả thuyết có thể kiểm chứng.

Lỗ hổng quyết định nằm ở **việc chuyển từ quỹ đạo chỉ học Text sang quỹ đạo học chung**. Mệnh đề 2 cho một cận sai số hợp lệ dưới các giả thiết đã nêu. Cận đó chưa cung cấp lý do để tin rằng sai số chuyển quỹ đạo sẽ nhỏ hơn lợi ích mà lịch sử mang lại. Có thể làm cho dự báo hoàn toàn chính xác trên quỹ đạo chỉ học Text, giữ nguyên điểm $q,s,f$, thậm chí giữ nguyên cả bốn ô can thiệp ở §6.2, mà vẫn đảo ticket tối ưu và khiến toàn bộ danh sách V5 thua danh sách hiệu chuẩn muộn.

Điều này bác bỏ suy luận tổng quát từ lịch sử tới ưu thế của V5. Nó vẫn cho phép một kết quả thực nghiệm có giá trị nếu tác giả chỉ ra được điều kiện mà lịch sử thật sự giúp chọn mask.

## 1. Đọc đúng phát biểu ở (7)–(10)

Với bước thử $d_g$ được khóa tại $T$, phân biệt hai đại lượng sau ở bước $k$ sau khi mở Vision.

$$
\begin{aligned}
z_g^0(k)&=\langle\nabla_{v_g}J(0,\ell^0_{T+k}),d_g\rangle,\\
z_g^S(k)&=\langle\nabla_{v_g}J(v_k^S,\ell_k^S),d_g\rangle .
\end{aligned}
$$

Ở $k=0$ cả hai bằng $q_g$. Sau đó chúng có thể khác nhau do ViT dịch chuyển và do Text tiếp nhận một phân phối token ảnh khác. Công thức (7) ngoại suy $z_g^0(H)$ rồi dùng cận để liên hệ với $V_H(S)$. V5 **không khẳng định đẳng thức** giữa hai quỹ đạo. Vì vậy, phê bình chính xác phải nhắm vào độ chặt và giá trị dự báo của cận.

| Mắt xích | Đánh giá |
|---|---|
| (3) cho thấy gradient ViT có thể thay đổi khi chỉ học Text | Đúng theo quy tắc dây chuyền. Không cho biết chiều thay đổi tương lai |
| (6) xấp xỉ phần lợi ích mới $\Psi$ tại hai checkpoint đã có | Đúng với nhóm rời nhau, các bước cố định và miền thử như định nghĩa |
| (7) dùng $H/T$ để dự báo | Hệ số này có căn cứ hình học cho ngoại suy tuyến tính một bước cố định trên quỹ đạo tham chiếu. Tối ưu đồng thời hai nhánh chưa suy ra hệ số ấy |
| (9)–(10) cho điều kiện đủ để thắng | Hợp lệ theo từng quỹ đạo. Vế sai số chứa độ cong tương lai, dịch chuyển ViT cuối và khoảng cách giữa hai trạng thái Text cuối. Tại $T$ chưa biết chúng nhỏ tới đâu |
| (14) đo tương tác Vision–Text | Đúng trên hình chữ nhật tạo bởi hai checkpoint Text đã quan sát và một thay đổi Vision cố định. Các hướng Text mới do mở Vision gây ra có thể nằm ngoài hình chữ nhật này |

Có ba dự đoán khác nhau cần kiểm tra. Thứ nhất, liệu xu hướng trên nhánh chỉ học Text có kéo dài? Thứ hai, mở ViT có làm thay đổi xu hướng ấy? Thứ ba, ngay cả khi một tích vô hướng theo $d_g$ dự báo tốt, nó có xếp đúng các checkpoint sau $H$ bước optimizer thực hay không? Ví dụ bão hòa của V5 thử chủ yếu câu thứ nhất.

## 2. Vì sao có thể đổi chiều ngay ở bước đầu?

Tại $(0,\ell_T)$, gọi $p_g=\nabla_{v_g}J$ và ký hiệu các khối Hessian là $K_{gV},K_{g\ell}$. Với bước cập nhật nhỏ và Hessian đủ trơn,

$$
\Delta p_g^{\rm joint}
=K_{g\ell}\Delta\ell^{\rm joint}
 +K_{gV}\Delta v_S
 +O(\|(\Delta v_S,\Delta\ell^{\rm joint})\|^2).
$$

Trên nhánh chỉ học Text, hạng $K_{gV}\Delta v_S$ bằng 0. Ngay cả nếu bước Text đầu tiên trùng nhau, $K_{gV}\Delta v_S$ vẫn có thể lớn hơn hạng dự báo và ngược dấu. Với $g\in S$, hạng này gồm cả độ cong nội tại của nhóm và tác động từ các nhóm khác cùng mở.

Từ bước tiếp theo, gradient Text cũng thay đổi theo $K_{\ell V}\Delta v_S$. Trong mô hình mục tiêu trơn, $K_{\ell V}=K_{V\ell}^\top$. **Chính tương tác mà V5 khai thác để giải thích Text làm lộ hướng Vision cũng cho phép Vision làm xuất hiện hướng Text mới.** Hai tác động phụ thuộc vào hai hướng cập nhật khác nhau. Đối xứng Hessian không bảo đảm chúng lớn như nhau, cùng dấu, hoặc triệt tiêu nhau.

Ví dụ, một thay đổi Text chỉ đi theo tọa độ $x$ quan sát được $K_{Vx}$. Sau khi mở Vision, một tọa độ Text $z$ trước đó có gradient 0 có thể nhận tín hiệu qua $K_{zV}$. Đo thêm hàng nghìn rollout khi vẫn giữ ViT ở 0 không giúp thấy phản ứng này từ gradient bậc nhất dọc quỹ đạo cũ.

## 3. Hai phản ví dụ giữ nguyên toàn bộ lịch sử chỉ học Text

### 3.1. Điểm xuất phát và danh sách thật của V5

Tôi chạy lại [mã kiểm tra V5](/Users/nnminh322/Desktop/personal/Continual/vlm/check_proposal_v5.py). Cả 48 kiểm tra đều qua. Trong hàm `rollout_end`, mọi mask đều tăng Text lên 0,25 mỗi bước. Các đạo hàm đã được kiểm tra dương nên cập nhật này phù hợp với mô hình gốc, nhưng hạng sai lệch quỹ đạo Text của (9) luôn bằng 0 theo thiết kế.

Lấy trường hợp xu hướng tiếp diễn trong §4.3. Viết $x$ cho tọa độ Text cũ. Với ảnh chứa $X=\pm1$, đáp án đúng $X$, đặt xác suất sinh $+1$ bằng $1/2+X(J-1/2)$. Khi đó $J$ là reward kỳ vọng đúng/sai. Dùng biểu diễn ảnh $Z=X(1,v_A,v_B,v_C,v_D)$ như V5, decoder có thể tính cả các biểu thức dưới đây từ $Z$. Trên miền đang xét,

$$
J_*(v,x)=0{,}5+0{,}04x+0{,}08xv_A+
0{,}10v_B+0{,}096v_C+0{,}092v_D .
$$

Dùng đúng $T=4$, $H=2$, bước theo dấu gradient từng tọa độ, độ lớn 0,25 cho Text và 0,05 cho Vision, gradient 0 thì đứng yên. Chọn một nhóm Vision, giới hạn dịch chuyển không hoạt động. Trước khi mở Vision, $v=0$ và $x_t=t/4$. Giả sử cho bộ chọn biết chính xác gradient kỳ vọng để loại nhiễu khỏi lập luận.

| Nhóm | $q_g$ | $s_g$ | $f_g$ |
|---|---:|---:|---:|
| A | 0,0040 | 0,0040 | **0,0060** |
| B | **0,0050** | 0 | 0,0050 |
| C | 0,0048 | 0 | 0,0048 |
| D | 0,0046 | 0 | 0,0046 |

Theo §5.3, $S_Q=B$, $S_F=S_\Psi=A$. Sau loại trùng và bù theo $q$, V5 thử **B, A, C**. Đối chứng muộn ba mask thử **B, C, D**. Cả hai còn có nhánh chỉ học Text. Trong cả hai biến thể dưới đây, mọi reward và gradient tại $v=0$ trên quỹ đạo tham chiếu đều giữ nguyên, kể cả sau $T$. Cả hai đều có $C_g=0$ và $a_g=0$ trong ký hiệu của Mệnh đề 2.

### 3.2. Phản ví dụ A — Xu hướng gradient đảo chiều dù Text vẫn đi đúng quỹ đạo cũ

Chỉ thêm độ cong theo Vision,

$$
J_{\rm cong}=J_*-\tfrac12\big(0{,}8v_A^2+0{,}3v_B^2+0{,}3v_C^2\big).
$$

Ở $v=0$, giá trị và mọi đạo hàm bậc nhất của phần thêm đều bằng 0. Khi mở A, gradient trở thành $0{,}08x-0{,}8v_A$.

| Mốc | $x$ | $v_A$ khi mở A | Gradient A nếu chỉ học Text | Gradient A nếu học chung |
|---|---:|---:|---:|---:|
| $T$ | 1 | 0 | 0,08 | 0,08 |
| $T+1$ | 1,25 | 0,05 | 0,10 | 0,06 |
| $T+2$ | 1,50 | 0,10 | 0,12 | 0,04 |

Xu hướng từ tăng chuyển sang giảm ngay ở bước đầu. Dấu gradient vẫn dương, nên ngay cả hai bước ViT cũng đúng như dự kiến. Sai số trong (9) của mask A chỉ còn hạng độ cong Vision. Với $L_V=0{,}8$, hạng này bằng $0{,}8(0{,}1)^2/4=0{,}002$, đúng bằng $|V_H(A)-f_A|$. Chênh lệch dự báo $f_A-f_B$ chỉ là 0,001. Ví dụ xác nhận cận (9) và cho thấy vì sao cận không đủ để bảo vệ thứ hạng.

### 3.3. Phản ví dụ B — Chỉ riêng phản hồi từ Vision sang Text làm đổi nhóm tốt nhất

Thêm một tọa độ $z$ nằm trong cùng nhóm Text được mở với $x$, khởi tạo $z=0$. So sánh hai mô hình cùng kiến trúc với $\lambda=0$ và $\lambda=0{,}4$,

$$
J_\lambda(v,x,z)=J_*(v,x)+\lambda z v_D .
$$

Mô hình tuyến tính theo Vision nên $K_{VV}=0$. Suốt quá trình chỉ học Text, $v_D=0$ nên $\partial_zJ=0$ và $z$ luôn bằng 0. Vì thế hai mô hình có cùng mọi số đo của V5 trong đoạn đầu. Mạnh hơn nữa, ở cả hai checkpoint Text dùng trong (14), **mọi can thiệp Vision khi giữ Text cố định** đều cho cùng reward ở hai mô hình. Riêng D có $\Psi_D=\Gamma_D=0$ ở cả hai.

Tuy nhiên, khi mở D và $\lambda=0{,}4$,

1. Bước đầu đưa $v_D$ từ 0 lên 0,05. Cập nhật đồng thời nên $z$ vẫn bằng 0 ở cuối bước này.
2. Ở bước thứ hai, $\partial_zJ=0{,}4\times0{,}05=0{,}02>0$. Optimizer đưa $z$ lên 0,25 và $v_D$ lên 0,10.
3. Reward tăng thêm $0{,}4\times0{,}25\times0{,}10=0{,}0100$ so với trường hợp $\lambda=0$ khi cùng mở D.

Kết quả dưới đây là **mức tăng reward cuối đoạn** $H V_H$ so với chỉ học Text. Mỗi bộ chọn được quyền chọn hoàn hảo trong danh sách của mình.

| Mô hình | A | B | C | D | V5 tốt nhất | Muộn tốt nhất |
|---|---:|---:|---:|---:|---:|---:|
| Gốc | 0,0120 | 0,0100 | 0,0096 | 0,0092 | **A · 0,0120** | B · 0,0100 |
| A. Có độ cong ViT | 0,0080 | 0,0085 | 0,0081 | 0,0092 | B · 0,0085 | **D · 0,0092** |
| B. Có phản hồi sang Text | 0,0120 | 0,0100 | 0,0096 | 0,0192 | A · 0,0120 | **D · 0,0192** |

Phản ví dụ B cô lập đúng hạng cuối trong (9). Ngoại suy trên quỹ đạo tham chiếu là chính xác, hai bước Vision giống bước thử, độ cong theo Vision bằng 0. Sai số hoàn toàn do quỹ đạo Text của D thay đổi. Việc giữ $S_Q$ trong danh sách giúp V5 luôn có B. Nó không cứu được D đã bị loại trước khi học thử. Nếu được thử hết bốn nhóm thì khác biệt đó biến mất.

**Phạm vi kết luận.** Một bộ chọn chỉ nhận lịch sử gradient trên quỹ đạo đóng băng ViT và các phép đo reward giữ cố định hai trạng thái Text không thể luôn phân biệt hai hệ ở §3.3. Nhìn vào đạo hàm hỗn hợp theo các hướng Text khác, hoặc cho Vision tác động rồi đo phản ứng cập nhật Text, cung cấp thêm thông tin. Kết quả này không bác bỏ mọi bộ chọn có quyền truy cập mô hình.

### 3.4. Kiểm tra độ nhạy với optimizer và lấy mẫu

**Gradient ascent thông thường.** Thay bước theo dấu bằng gradient kỳ vọng với learning rate 0,5 cho Vision và 6,25 cho Text, giữ $T=4,H=2$. Hệ số Text giữ nguyên bước ban đầu $6{,}25\times0{,}04=0{,}25$. Tính lại cả $q,s,f$ với optimizer mới. Hai danh sách vẫn là $\{A,B,C\}$ và $\{B,C,D\}$. Trong phản ví dụ B, A tăng reward 0,011744, D tăng 0,012696. Muộn vẫn thắng dù cập nhật liên tục theo độ lớn gradient.

**Một trường hợp GSPO có thể tính chính xác.** Dùng một token nhị phân, nhiệt độ 1, tám rollout, một lần cập nhật theo dấu cho mỗi batch on-policy, không momentum, không KL. Giữ lịch sử và thứ hạng như §3.1, điều kiện hóa trên batch đầu ở $T$ có cả đúng và sai. Đây là phép kiểm tra riêng giai đoạn học chung khi danh sách đã khóa. Với tỷ lệ đúng $u$ và độ lệch chuẩn tổng thể, tại điểm tỷ số xác suất bằng 1, [GSPO (5)–(7)](https://arxiv.org/html/2507.18071v2) cho gradient

$$
\frac{\sqrt{u(1-u)}}{J(1-J)}\nabla J
$$

khi $0<u<1$. Thật vậy, hai nhóm đúng và sai có score lần lượt là $\nabla J/J$ và $-\nabla J/(1-J)$. Nhân với advantage đã chuẩn hóa rồi lấy trung bình cho biểu thức trên. Quy ước bỏ qua batch không có phương sai. Do đó mỗi batch có cả đúng và sai cho chính xác bước theo dấu ở §3.3.

Ở bước thứ hai, lấy tám rollout mới theo từng policy. Với D, reward trước bước này là $j=0{,}5546$, sau bước có chênh lệch thưởng là 0,5792. Xác suất không cập nhật là $j^8+(1-j)^8$. Kỳ vọng reward cuối của D bằng **0,57894172**. Trong danh sách V5, ngay cả nhánh tốt nhất ở kết quả lấy mẫu thuận lợi nhất cũng chỉ đạt **0,572**. Đây là phép tính có điều kiện trong một biến thể GSPO tối giản, chưa dự báo được hiệu ứng thực với Adam, chuỗi dài hoặc batch nhiều prompt.

## 4. Tại sao giảm learning rate chưa bảo vệ được công thức $H/T$?

Có thể lập luận rằng bước ViT đủ nhỏ sẽ giữ hai quỹ đạo gần nhau. Điều cần so là **sai số do bỏ qua đồng thích nghi so với phần hiệu chỉnh mà V5 thêm vào điểm muộn**. Hai đại lượng có thể cùng bậc.

Xét điều kiện thuận lợi hơn huấn luyện thực tế. Dùng gradient ascent đồng thời trên reward kỳ vọng trơn bậc ba, không clipping hay trạng thái optimizer, learning rate $\eta_V,\eta_L=O(\epsilon)$ cố định trên mỗi nhánh, $T,H$ cố định. Text trước và sau $T$ dùng cùng quy tắc. Gọi $P_S$ là phép chiếu trực giao lên mask, $p=\nabla_v J$, $p_S=P_Sp$, $b=\nabla_\ell J$ trong các tọa độ Text được mở. Mọi đạo hàm dưới đây lấy tại $(0,\ell_T)$.

Từ $p-p_0=T\eta_L K_{V\ell}b+O_T(\epsilon^2)$ và $d_g=\eta_Vp_g$, tổng điểm dự báo của V5 có khai triển

$$
F(S)=\eta_V\|p_S\|^2
+H\eta_V\eta_L\,p_S^\top K_{V\ell}b
+O_{T,H}(\epsilon^3).
\tag{R1}
$$

Để kiểm tra bước thay tích vô hướng bằng chuẩn trong (5), dùng $0\le\|p_g\|\|p_{0,g}\|-p_g^\top p_{0,g}\le\|p_g-p_{0,g}\|^2/2$. Sau khi nhân với $\eta_V$, sai lệch này chỉ xuất hiện từ bậc ba trong thiết lập đang xét.

Trong khi đó, từ định nghĩa (2) của V5, giá trị học chung thực có khai triển

$$
\begin{aligned}
V_H(S)={}&\eta_V\|p_S\|^2\\
&+(H-\tfrac12)\eta_V^2 p_S^\top K_{VV}p_S\\
&+(2H-1)\eta_V\eta_L\,p_S^\top K_{V\ell}b
+O_H(\epsilon^3).
\end{aligned}
\tag{R2}
$$

*Dẫn xuất.* Gọi $w=(v,\ell)$, $g=\nabla J(w)$, $K=\nabla^2J(w)$, $D=\operatorname{diag}(\eta_VP_S,\eta_L I)$. Lặp $H$ bước $w_{i+1}=w_i+D\nabla J(w_i)$ cho

$$
w_H-w=HDg+\binom H2 DKDg+O_H(\epsilon^3).
$$

Thế vào Taylor bậc hai của $J$ rồi chia $H$, ta được $g^\top Dg+(H-\tfrac12)(Dg)^\top K(Dg)+O_H(\epsilon^3)$. Trừ nhánh chỉ học Text với $D_0=\operatorname{diag}(0,\eta_L I)$, hai hạng thuần Text triệt tiêu, cho (R2).

**Ba hệ quả.**

- Hệ số của tương tác chéo là $2H-1$ trong (R2) và $H$ trong (R1). Với $H>1$, dự báo thiếu một phần tương tác ngay cả khi $K_{VV}=0$. Khi $H=1$, hệ số chéo trùng nhau, vẫn còn độ cong Vision.
- Khi hai learning rate cùng cấp, sai số do $K_{VV}$ và phần tương tác bị thiếu có thể cùng bậc với hiệu chỉnh lịch sử. Giảm bước làm mọi hiệu ứng nhỏ đi, chưa bảo đảm đúng thứ tự những nhóm gần hòa ở điểm muộn. Với trường hợp $p_S$ cũng tiến về 0, các hạng có thể còn nhỏ hơn phần dư. Khi đó khai triển bậc hai chưa phân biệt được chúng.
- Thay $H$ bằng $2H-1$ một cách máy móc vẫn bỏ qua tương tác giữa các nhóm Vision, thay đổi optimizer và lấy mẫu. Các hệ số trên chỉ được chứng minh cho gradient ascent trong thiết lập đã nêu. Không suy rộng trực tiếp sang GSPO.

Một giới hạn khác đi thẳng từ công thức V5. Nếu $p_{0,g}=0$ chính xác, thì $s_g=q_g$, $f_g=(1+H/T)q_g$. **Trong tập các nhóm mù hoàn toàn ban đầu, cả ba điểm cho cùng thứ hạng** khi chi phí bằng nhau. Lịch sử có thể đổi ưu tiên giữa nhóm mù và nhóm đã hoạt động, nhưng chưa phân biệt tốt hơn hiệu chuẩn muộn giữa hai nhóm mù. Nếu $q_g\le0$, quy tắc §5.3 loại nhóm đó khỏi mọi danh sách, kể cả khi nó có thể hữu ích sau một số bước học chung.

## 5. Cơ sở lý thuyết nào thực sự có thể bảo vệ giả thuyết?

Một hướng hợp lý là đưa ra **điều kiện ổn định của quỹ đạo**, rồi kiểm tra nó có đủ chặt trên VLM hay không. Sau đây là một điều kiện đủ cho sự tiếp diễn của gradient chiếu theo bước $d_g$. Nó không giả định trước thứ tự đúng của ticket.

Gọi $u_k$ là trạng thái Text, gồm cả optimizer nếu có. Hai nhánh bắt đầu cùng trạng thái $u_0$. Giả sử có cùng ánh xạ cập nhật Text $U_k$ với

$$
\|U_k(v,u)-U_k(0,u')\|
\le \alpha_k\|u-u'\|+\gamma_k\|v\|,
\qquad \|v_k^S\|\le R_k .
$$

Đây là giả thiết thực chất về tác động ngược của ViT lên bước học Text. Cần các cận có thể thiết lập độc lập với việc đã biết ticket nào thắng. Từ truy hồi và sai lệch ban đầu bằng 0,

$$
\|u_k^S-u_k^0\|\le
D_k=\sum_{j=0}^{k-1}\gamma_j R_j
\prod_{i=j+1}^{k-1}\alpha_i .
$$

Giả sử thêm rằng gradient của nhóm $g$ là Lipschitz theo Vision và Text với các hằng $L_{gV},L_{gL}$. Dùng ký hiệu $C_g,a_g$ của V5 và cộng trừ $z_g^0(k)$, suy ra

$$
\begin{aligned}
\left|z_g^S(k)-q_g-\frac{k}{T}s_g\right|
&\le B_g(k),\\
B_g(k)&=
\frac{k(T+k)}2 C_g+\frac{k}{T}a_g
+\|d_g\|\big(L_{gV}R_k+L_{gL}D_k\big).
\end{aligned}
\tag{R3}
$$

Hai số hạng đầu kiểm soát ngoại suy khi ViT đóng băng. Hai số hạng cuối kiểm soát tác động của việc mở ViT. Nếu $(k/T)s_g>B_g(k)$ thì tích vô hướng thực tại $k$ vẫn cao hơn tại $T$. Nếu muốn tăng đơn điệu từng bước, một điều kiện đủ mạnh hơn là $s_g/T>B_g(k)+B_g(k-1)$ ở mọi $k$ đang xét.

Điều kiện này minh họa cơ sở cần có. Giới hạn bán kính của V5 có thể giúp chặn $R_k$. Nó chưa khống chế $\gamma_k$, mức khuếch đại qua tích các $\alpha_i$ hay độ cong tương lai $C_g$. Một hướng Visual có độ nhạy cao với Text cũng có thể gây phản hồi mạnh. Cần đo cả hai chiều. Sau cùng, bảo toàn xu hướng chiếu vẫn chưa đủ cho $V_H$ nếu hướng cập nhật thực thay đổi mạnh. Khi đó cần thêm kiểm soát hướng và độ lớn cập nhật như ở (9).

Với rollout rời rạc, hai policy dùng cùng seed có thể sinh các token khác nhau. Không mặc định ánh xạ cập nhật theo từng mẫu là Lipschitz. Có thể nghiên cứu ổn định theo kỳ vọng dưới một phép ghép mẫu, hoặc giới hạn phát biểu vào động lực gradient xác định. [Maclaurin và cộng sự](https://proceedings.mlr.press/v37/maclaurin15.html) là ví dụ phân tích đạo hàm qua quá trình tối ưu. [Meta-Gradient Reinforcement Learning](https://arxiv.org/abs/1805.09801) và [Vuorio và cộng sự](https://arxiv.org/abs/2209.11303) cho thấy việc theo dõi tác động qua các bước học RL còn liên quan đến cách xử lý thay đổi phân phối lấy mẫu và đánh đổi độ chệch với phương sai. Các công trình này không cung cấp bảo đảm sẵn cho (7).

## 6. Thí nghiệm có thể thay đổi đánh giá của reviewer

### 6.1. Phân rã sai số trên cùng một checkpoint

Giữ nguyên bài toán không replay. Chọn một số checkpoint và nhóm kiểm tra **trước** khi quan sát kết quả, gồm nhóm V5 chọn, nhóm hiệu chuẩn muộn chọn và nhóm cả hai cùng bỏ qua. Khớp tầng, chi phí và mức bảo vệ. Từ cùng trạng thái ở $T$, chạy một nhánh chỉ học Text và các nhánh học chung. Cho phép mỗi policy sinh rollout mới. Ghép prompt, trạng thái khởi đầu và seed để giảm nhiễu.

Ở $k=1,2,\lfloor H/2\rfloor,H$ khi hợp lệ, trên prompt đánh giá độc lập, dùng cùng $d_g$ để đo bốn đại lượng.

| Đại lượng | Mục đích |
|---|---|
| $q_g+(k/T)s_g$ | Dự báo V5 đã khóa ở $T$ |
| $\langle\nabla_gJ(0,\ell^0_{T+k}),d_g\rangle$ | Đo sai số ngoại suy thuần túy trên nhánh chỉ học Text |
| $\langle\nabla_gJ(v_k^S,\ell^0_{T+k}),d_g\rangle$ | Thay ViT trong khi giữ trạng thái Text tham chiếu, cô lập tác động của dịch chuyển Vision |
| $\langle\nabla_gJ(v_k^S,\ell_k^S),d_g\rangle$ | Thay tiếp Text bằng trạng thái đã đồng thích nghi, đo sai lệch do quỹ đạo Text |

Hiệu giữa từng hàng liên tiếp cộng đúng thành sai số dự báo gradient chiếu trên đường học chung. Hai hàng cuối là can thiệp tại checkpoint. Việc gán phần tương tác phụ thuộc thứ tự thay, vì vậy cần đo thêm thứ tự ngược hoặc báo riêng số hạng tương tác.

### 6.2. Đổi chéo hai nhánh sau khi đã học chung

Đây là phép thử tôi đánh giá quan trọng nhất. Tại $H$, đặt $v=v_H^S$, $\ell^S=\ell_H^S$, $\ell^0=\ell^0_{T+H}$. Kết hợp hai ViT với hai trạng thái Text, không học thêm. Từ bốn reward sinh tự do, phân rã chính xác

$$
\begin{aligned}
H V_H(S)={}&
\underbrace{J(v,\ell^0)-J(0,\ell^0)}_{\text{hiệu ứng ViT với Text tham chiếu}}\\
&+\underbrace{J(0,\ell^S)-J(0,\ell^0)}_{\text{thay đổi Text đo với ViT gốc}}\\
&+\underbrace{J(v,\ell^S)-J(v,\ell^0)-J(0,\ell^S)+J(0,\ell^0)}_{\text{tương tác sau khi cùng học}}.
\end{aligned}
$$

Trong phản ví dụ B, với D, ba hạng trên lần lượt bằng **0,0092, 0 và 0,0100**. Hạng cuối lớn hơn cả lợi ích riêng của ViT, trong khi $\Gamma_D$ trước khi mở Vision bằng 0. Phép thử (14) của V5 và phép đổi chéo này trả lời hai câu hỏi khác nhau. Cả hai đều cần thiết nếu muốn kết luận về cơ chế.

Chạy thêm một đối chứng ngắn sau $T$ với Text đóng băng và chỉ ViT học. Nếu thứ hạng đã đảo ở đối chứng này, nên kiểm tra độ cong Vision và hướng bước trước. Nếu chỉ đảo khi học đồng thời, cần lượng hóa phản hồi sang Text. Không diễn giải mọi chênh lệch giữa hai checkpoint là bằng chứng đã học đúng thuộc tính ảnh. Giữ phép kiểm tra ghép sai phần thay đổi token ảnh của V5.

### 6.3. Tiêu chí ra quyết định

- **Kiểm định trực tiếp phần hiệu chỉnh.** Trên mask chưa dùng để chọn phương pháp, so dự báo $F(S)-Q(S)$ với phần dư thật $V_H(S)-Q(S)$, trong đó $Q(S)=\sum_{g\in S}q_g$. Đo tỷ lệ đúng dấu, sai số dự báo, thứ hạng ghép cặp và tần suất thắng ở các cặp mà (8) đảo hạng. Dùng rollout độc lập để ước lượng điểm muộn ở hai vế khi phân tích tương quan, vì dùng chung một đại lượng nhiễu có thể tạo liên hệ giả.
- **Đo rủi ro của danh sách ngắn.** So ứng viên tốt nhất bị loại với ứng viên tốt nhất được giữ trong một tập mask kiểm định có cả nhóm ngoài hai danh sách. Tách sai số chọn ứng viên khỏi sai số xác nhận. So thêm với thay ngẫu nhiên đúng một vị trí của danh sách muộn và với chi phí bỏ ra cho một hoặc hai bước thăm dò học chung. Báo cả kết quả khi so cùng số mask lẫn khi so cùng GPU-giờ.
- **Đánh giá đúng độ dài khóa mask.** Lặp tại một bước, $H$ bước, cuối task và cuối chuỗi. Đo mức quên ở cùng mức tiếp thu. Báo độ bất định qua checkpoint, seed và cụm ảnh. Theo dõi riêng các nhóm bằng 0, nhóm gần 0 do nhiễu và nhóm đã có gradient rõ ở đầu task.
- **Điều kiện để giữ tuyên bố.** Nếu xu hướng chỉ tiếp diễn khi đóng băng ViT nhưng mất khi học chung, nên bỏ tuyên bố (7) dự báo được giá trị học chung. Nếu danh sách V5 vẫn thắng qua nhiều họ task và cùng chi phí, có thể giữ đóng góp thực nghiệm về tạo ứng viên. Nếu chỉ chọn muộn đã đạt cùng hiệu quả, nên thu hẹp đóng góp về thời điểm hiệu chuẩn.

## 7. Kết luận

V5 có một trực giác đa phương thức đáng giữ. LLM có thể học cách khai thác thay đổi thị giác mà ban đầu nó bỏ qua. Nhưng khi ViT cũng được học, chiều ngược lại trở thành một phần của bài toán. Một cập nhật ViT có thể làm một hướng học Text trước đó vô hình trở nên hữu ích. Chính cơ chế này có thể nằm ở nhóm bị loại trước vòng xác nhận.

Tôi sẽ yêu cầu tác giả chứng minh hoặc đo được rằng sai lệch do thay đổi cả hai nhánh đủ nhỏ **so với khoảng cách thứ hạng mà lịch sử được kỳ vọng sẽ đảo**. Một lựa chọn thực nghiệm khác là chứng minh trực tiếp lịch sử giúp tìm thêm ứng viên tốt dưới cùng chi phí, đồng thời giới hạn diễn giải lý thuyết của (7) ở mức giả thuyết ngoại suy. Bằng chứng hiện có chưa đủ cho tuyên bố mạnh hơn.
