# Phản biện theo tiêu chí ICML — Probe chọn được ticket Vision nào cho RLVR?

*Nhận xét độc lập về [proposal V4](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v4.md). Các số về reward và đầu dò dưới đây được tính trên mô hình toán học minh họa. Chưa có kết quả huấn luyện VLM.*

**Khuyến nghị nếu nộp dưới dạng bài báo hiện tại — Reject.** Tôi đánh giá cao câu hỏi nghiên cứu và đề nghị tiếp tục một thí nghiệm kiểm chứng cơ chế. Điểm yếu quyết định là V4 dùng một phép đo về **khả năng thích nghi của cặp ViT–đầu dò khi có đáp án chuẩn** để dự đoán **hiệu quả học của cặp ViT–LLM khi có reward**. Hai hệ dùng đầu đọc, hướng cập nhật và mục tiêu khác nhau. Ngay cả khi ước lượng hoàn hảo điểm đầu dò trên ảnh độc lập, thứ hạng ticket theo reward vẫn có thể đảo ngược.

V4 thận trọng khi gọi đây là giả thuyết và tách khởi động có giám sát khỏi GSPO thuần. Bài báo thực nghiệm có thể thuyết phục mà không cần định lý tổng quát. Điều còn thiếu ở bản hiện tại là một cơ chế giải thích **khi nào hai thứ hạng phải có liên hệ**, hoặc bằng chứng thực nghiệm trực tiếp cho mối liên hệ ấy.

## 1. Đại lượng cần dự báo

Cố định checkpoint, thuật toán học, số bước $H$, ngân sách, mask Text $L$ và phần Vision chung $B$. Gọi $\mathcal A_H$ là toàn bộ quy trình học thật, bao gồm lấy mẫu, optimizer, giới hạn (12) và seed $\xi$. Gọi $J$ là reward kỳ vọng trên prompt mới. Giá trị biên của nhóm $g$ là

$$
V_H(g\mid B,L)=
\mathbb E_\xi\left[
J\big(\mathcal A_H(\theta_0,B\cup\{g\},L;\xi)\big)
-J\big(\mathcal A_H(\theta_0,B,L;\xi)\big)
\right].
$$

Để xét hai nhóm cùng chi phí, chỉ cần so $V_H(g\mid B,L)$ với $V_H(h\mid B,L)$. Mức quên cần được kiểm tra riêng ở cùng mức tiếp thu. Khi còn thay đổi tỷ lệ Vision và Text, cần thêm đối chứng sử dụng phần ngân sách đó cho Text.

V4 có ba đại lượng dễ bị đồng nhất.

| Đại lượng | Phép can thiệp được đo | Giới hạn suy luận |
|---|---|---|
| $a_g$ ở (6) và $S_g^V$ ở (8) | Phân bổ thay đổi loss dọc đường cập nhật **toàn bộ** ViT, giữ đầu đọc cuối cố định | Chưa đo lợi ích biên khi chỉ mở $g$ trên nền $B$ |
| $G(S)$ ở (4), (9) | Học thử tập $S$ bằng đáp án chuẩn, rồi huấn luyện lại đầu đọc | Đo lợi ích trong hệ thử nghiệm ViT–đầu dò |
| $V_H$ | Quay lại checkpoint, mở mask, học bằng RLVR và sinh tự do | Đây là mục tiêu của cấu hình chính ở §3.8 |

Mệnh đề 1 ở (7) là một đẳng thức phân rã đúng dưới giả thiết đã nêu. Trong đẳng thức không có projector, chính sách, reward hay quỹ đạo GSPO. Ngay cả một tích phân được tính chính xác cũng chỉ phân rã được đại lượng đã chọn. Phản ví dụ ở §1.3 chỉ ra một giới hạn của gradient hiện tại đối với việc nhận diện **thuộc tính được hỏi**. Nếu decoder mãi bỏ qua cả hai thuộc tính, chính ví dụ ấy còn cho $V_H=0$ với cả hai ticket khi chỉ học ViT.

## 2. Phản ví dụ chính — Cả ba kiểm tra của V4 đều đạt, ticket vẫn sai

### 2.1. Hai nhóm cùng chi phí, một câu trả lời duy nhất

Xét task đầu tiên, chưa có thống kê lịch sử. Câu hỏi cố định, ảnh chứa $X\in\{-1,1\}$ đồng xác suất, đáp án $A=X$. Có hai nhóm vô hướng, chỉ được mở một nhóm. Dùng tọa độ đã chuẩn hóa để bán kính bằng 1. Tại điểm neo $x_1=x_2=0$,

$$
Z=X(2x_1,x_2),\qquad
\Pr_\pi(Y=1\mid Z)=\sigma(w^\top Z),\qquad
r=\mathbf 1_{\{Y=X\}}.
$$

$\sigma$ là sigmoid. Projector là đồng nhất. Đầu đọc hiệu dụng $w$ cố định trong phép so sánh Vision, tương ứng với trường hợp không mở Text. Mô hình có thể có các đặc trưng khác không liên quan đến câu hỏi. Rút gọn còn một token quyết định, bỏ EOS giống nhau cho mọi phương án. Thêm EOS tất định chỉ thay đổi một hệ số chung trong loss chuẩn hóa.

### 2.2. Đầu dò xếp nhóm 1 cao hơn

Dùng đầu dò logistic có điều chuẩn $\|\phi\|^2/2$ khi fit, đánh giá bằng cross-entropy thuần trên phân phối thật. Xét lần thử đạt cùng độ lớn dịch chuyển $|x_g|=1$ cho các nhóm đang mở. Đây là một trường hợp thử có kiểm soát, không phải mô phỏng chính xác tám bước huấn luyện đầu dò Transformer ở V4.

Đặt $v=(2x_1,x_2)$ và $m=\phi^\top v$. Nghiệm tối ưu của $\log(1+\exp(-m))+\|\phi\|^2/2$ thỏa mãn

$$
\phi=\frac{v}{1+e^m},\qquad
m(1+e^m)=\|v\|^2 .
$$

Do đó $m$ tăng nghiêm ngặt theo $\|v\|^2$. Với ảnh đúng, loss là $\ell(m)=\log(1+e^{-m})$. Khi thay ảnh bằng một ảnh độc lập, dấu của margin ngẫu nhiên, loss trung bình là $[\ell(m)+\ell(-m)]/2$. Ban đầu $R_0=R_Q=\log 2$. Suy ra chính xác

$$
G=U=\log 2-\ell(m)>0,\qquad P=m/2>0 .
$$

| Nhóm được thử riêng | Margin $m$ | $G=U$ | $P$ |
|---|---:|---:|---:|
| 1 | 1,04260 | **0,39116** | **0,52130** |
| 2 | 0,40106 | 0,18056 | 0,20053 |

Các chênh lệch đều dương ở mức tổng thể. Sai số lấy mẫu có thể nhỏ tùy ý. Khi thử chung hai nhóm ở cùng biên độ, (6) phân bổ theo tỷ lệ $v_1^2:v_2^2=4:1$, vì $\phi$ cùng phương với $v$ và hai nhóm có chung thừa số tích phân. Hai dấu nhiễu cho cùng thứ hạng. Nếu lần khởi tạo 0 đứng yên, nó đóng góp 0 cho cả hai. Vì vậy cả thứ hạng sơ bộ lẫn lợi ích thử riêng đều ưu tiên nhóm 1 trong ví dụ này.

Đáng chú ý, mỗi nhóm riêng lẻ đều đã mã hóa hoàn hảo $X$ khi $x_g\ne0$. Chênh lệch loss đến từ biên phân loại và điều chuẩn của đầu đọc. Một phần lợi ích mà V4 đo được có thể chỉ là thay đổi thang đặc trưng.

### 2.3. RLVR có thể xếp ngược hoàn toàn

Reward kỳ vọng bằng

$$
J(x)=\sigma(2w_1x_1+w_2x_2).
$$

Chọn $w=(0,1)$. Khi mở nhóm 1, reward luôn bằng $1/2$, kể cả sau khởi động cục bộ. Khi mở nhóm 2, đạo hàm reward tại điểm neo là $1/4$. Một bước tăng gradient đủ nhỏ cải thiện reward. Chọn lại $w=(1,0)$ thì nhóm hữu ích đổi sang nhóm 1.

**Kết quả không thể nhận diện.** Hai hệ có cùng ảnh, câu hỏi, đáp án, ViT, lịch sử rỗng và phân phối rollout ban đầu. Mọi quan sát mà bộ chọn Vision ở §3.1–3.5 sử dụng đều như nhau nếu giữ nguyên embedding văn bản và chỉ đổi hướng đọc thị giác phía sau. Ticket tối ưu khác nhau. Bất kỳ bộ chọn nào chỉ dùng các quan sát này đều phải sai ở ít nhất một hệ nếu buộc chọn một nhóm. Với hai hệ đồng xác suất, xác suất chọn đúng tối đa là $1/2$. Kết quả này độc lập với kiến trúc đầu dò, số bước fit và cách xấp xỉ (6). Nó giới hạn bảo đảm tổng quát, vẫn cho phép phương pháp hữu ích trên một họ VLM cụ thể.

### 2.4. Thất bại vẫn xảy ra khi cả hai gradient đều khác 0

Chọn $w=(0{,}1,1)$. Đặt $b=(2w_1,w_2)=(0{,}2,1)$. Tại điểm neo, $\partial_{x_g}J=b_g/4$. Một bước tăng gradient chính xác với learning rate 1, chỉ mở nhóm $g$, cho mức tăng $\sigma(b_g^2/4)-1/2$.

| Nhóm | $G$ cao hơn là tốt hơn cho đầu dò | Gradient reward ban đầu | Mức tăng reward sau một bước |
|---|---:|---:|---:|
| 1 | **0,39116** | 0,05 | 0,00250 |
| 2 | 0,18056 | **0,25** | **0,06218** |

Nhóm 2 tăng reward gần **25 lần** nhóm 1 trong phép tính này. Hệ số cụ thể phụ thuộc optimizer và learning rate.

Mối liên hệ với [GSPO, công thức (5)–(7)](https://arxiv.org/html/2507.18071v2) cũng kiểm tra được. Ở bước on-policy đầu tiên, tỷ số xác suất bằng 1, clipping chưa hoạt động. Với một token nhị phân, gradient log xác suất mẫu $i$ ở điểm neo bằng $(r_i-1/2)b$. Khi nhóm có cả đúng và sai, trung bình của $(r_i-1/2)\widehat A_i$ dương và chung cho hai nhóm tham số. Do đó hướng gradient GSPO tỷ lệ với $b$. Với độ lệch chuẩn tổng thể và nhóm toàn đúng hoặc toàn sai đóng góp 0, liệt kê đủ 256 kết quả của 8 rollout cho gradient kỳ vọng $(0{,}09278,0{,}46391)$. Thứ hạng đảo ngay ở tín hiệu cập nhật GSPO. Bảng trên dùng gradient reward chính xác, không dự đoán tỷ số sau nhiều bước GSPO với Adam.

### 2.5. V4 cũng có thể bỏ sót đúng nhóm cần mở

Giữ nguyên bài toán, cho $Z_a=X(\cos a,\sin a)$ và decoder chỉ đọc tọa độ thứ hai. Mọi $a$ đều cho cùng khả năng giải mã dưới đầu dò tuyến tính học lại với điều chuẩn đẳng hướng. Vì chuẩn đặc trưng không đổi, $G=P=0$. Quy tắc (9) loại ticket này. Nhưng

$$
J(a)=\sigma(\sin a),\qquad J'(0)=1/4 .
$$

Ở đây ViT có thể **đưa thông tin vốn đã tồn tại sang hướng decoder đọc được**. Học lại đầu dò sau mỗi lần thử làm phép đo bất biến với chính phép xoay có ích cho VLM. Đây là một thiếu sót trực giác đặc biệt quan trọng trong bài toán đa phương thức.

## 3. Có cơ sở lý thuyết nào ủng hộ trực giác của V4?

### 3.1. Phần đã có cơ sở

[Predictive V-information](https://arxiv.org/abs/2002.10689) mô tả lượng thông tin một họ bộ dự đoán với năng lực xác định có thể khai thác. [Conditional probing](https://aclanthology.org/2021.emnlp-main.122/) cho phép đặt câu hỏi về phần thông tin sử dụng được khi đã có một đầu vào nền. Đó là cơ sở hợp lý cho việc so sánh khả năng dự đoán $A$ từ $(Q,Z)$ với từ $Q$.

Với đầu đọc Bayes tối ưu, log-loss của toàn bộ đáp án và cùng phân phối dữ liệu, mức giảm rủi ro là

$$
H(A\mid Q)-H(A\mid Q,Z)=I(A;Z\mid Q).
$$

Khi so hai biểu diễn, mức tăng tương ứng là hiệu hai lượng thông tin có điều kiện. V4 dùng số bước fit hữu hạn và chia loss theo độ dài từng đáp án, nên chỉ có thể diễn giải $G$ theo quy trình đầu dò cụ thể. Ngay cả khi đạt đẳng thức lý tưởng, nó vẫn nói về dự đoán của đầu đọc tối ưu. Việc LLM có tận dụng thông tin ấy sau $H$ bước RL hay không là câu hỏi khác. [Elazar và cộng sự](https://aclanthology.org/2021.tacl-1.10/) chỉ ra giới hạn khi suy từ probing sang hành vi. V4 còn cần dự báo lợi ích của **một quá trình huấn luyện tương lai**.

### 3.2. Một điều kiện đủ có nội dung kiểm chứng được

Tiếp tục mô hình ở §2 để tách rõ giả định nào quyết định kết quả. Khi chỉ mở nhóm $g$, đặt $Z=Xx_g u_g$, với $u_g$ là hướng thay đổi biểu diễn mà nhóm có thể tạo ra. Cho mọi nhóm cùng chi phí và cùng biên độ thử. Từ nghiệm đầu dò ở §2.2, $G_g$ tăng nghiêm ngặt theo $\|u_g\|^2$.

Gọi $W$ là hướng đọc thị giác hiệu dụng của chính sách tại thời điểm bắt đầu cập nhật Vision, có thể sau một số bước học Text chung cho mọi ứng viên. Với $W$ cố định, xét một bước tăng gradient reward chính xác từ $x_g=0$, không dùng tiền điều kiện hay phép chiếu. Mức tăng reward là

$$
\Delta J_g(W)=
\sigma\!\left(\frac{\eta}{4}(W^\top u_g)^2\right)-\frac12 .
$$

**Mệnh đề có điều kiện.** Nếu phân phối của $W$ đối xứng quay trong không gian sinh bởi các $u_g$, giống nhau cho mọi ứng viên và có xác suất dương đọc được không gian này, thì thứ hạng theo $G_g$ trùng với thứ hạng theo $\mathbb E_W[\Delta J_g(W)]$.

*Chứng minh.* Đối xứng quay cho $W^\top u_g\overset{d}{=}\|u_g\|T$ với cùng phân phối vô hướng $T$ cho mọi $g$. Vì $\Pr(T\ne0)>0$ và sigmoid tăng nghiêm ngặt, kỳ vọng mức tăng reward tăng nghiêm ngặt theo $\|u_g\|^2$ khi $\eta>0$.

Với bước nhỏ và mômen bậc hai hữu hạn, có thể thay đối xứng quay bằng một điều kiện yếu hơn trên mômen bậc hai. Vì $\sigma'(0)=1/4$ và $\sigma'$ bị chặn bởi $1/4$, ta có

$$
\lim_{\eta\downarrow0}\frac{\mathbb E_W[\Delta J_g(W)]}{\eta}
=\frac1{16}u_g^\top M u_g,\qquad M=\mathbb E[WW^\top].
$$

Nếu các trị riêng của $M$ trên không gian xét nằm trong $[m_-,m_+]$, thì $m_-\|u_g\|^2>m_+\|u_h\|^2$ đủ để nhóm $g$ thắng nhóm $h$ ở bậc nhất. Nếu $m_-=0$, cận này không giúp xếp hạng. Với một decoder cố định, $M=ww^\top$ có thể suy biến ngay khi có hai hướng độc lập.

**Ý nghĩa đối với V4.** Đầu dò tự học hướng đọc thuận lợi cho từng ứng viên. Chính sách chịu ràng buộc bởi merger, projector, LLM, mask Text và quỹ đạo học thực tế. Nếu các hướng hữu ích cho đầu dò có cơ hội được chính sách khai thác gần như nhau, điểm đầu dò có cơ sở để dự báo lợi ích trung bình trong mô hình này. Chính giả thuyết về điểm mù lại gợi ý cơ hội đó có thể rất khác nhau. Đặc biệt, khi chỉ xét nhóm có rollout thấp, ta có thể đã chọn ra những hướng gần trực giao với $W$ hiện tại. Cần kiểm chứng điều kiện trên **bên trong vùng bất đồng**. Mệnh đề trên chưa áp dụng trực tiếp cho ViT phi tuyến, hiệu ứng nhóm, cập nhật đồng thời hai nhánh hoặc GSPO nhiều bước.

### 3.3. Ngay cả khi dùng đúng đầu đọc, log-loss và reward có thể xếp hạng khác nhau

Giả sử thuận lợi hơn V4 đến mức xác suất của probe sau thử bằng chính xác xác suất policy cuối cùng. Có hai prompt nhị phân đồng xác suất, mỗi prompt có một đáp án đúng. Tính reward cho một lần lấy mẫu.

| Trạng thái | Xác suất đáp án đúng ở hai prompt | Giảm log-loss trung bình | Tăng reward trung bình |
|---|---|---:|---:|
| Ban đầu | $(0{,}01,\ 0{,}40)$ | 0 | 0 |
| Ticket A | $(0{,}04,\ 0{,}40)$ | **0,6931** | 0,015 |
| Ticket B | $(0{,}01,\ 0{,}80)$ | 0,3466 | **0,200** |

Log-loss thưởng mạnh cho việc nhân bốn một xác suất rất nhỏ. Reward lấy mẫu phụ thuộc vào mức tăng xác suất tuyệt đối. Với greedy, chỉ B đổi được một đáp án từ sai sang đúng. Khi nhiều chuỗi cùng nhận thưởng, xác suất của một đáp án tham chiếu còn bỏ qua khối xác suất trên các lời giải hợp lệ khác. Do đó cần phân biệt ba biến trong thí nghiệm, gồm loss tham chiếu, reward khi lấy mẫu và điểm đánh giá khi giải mã theo giao thức chính.

## 4. Điểm mù thực sự tạo ra cơ hội nào cho một bộ chọn tốt hơn?

V4 nên tách ba trường hợp vì chúng dẫn tới ba dự đoán khác nhau.

| Trạng thái | Điều có thể thu được khi mở Vision | Đối chứng quyết định |
|---|---|---|
| Có gradient hữu ích nhưng ước lượng rollout nhiễu | Đầu dò có thể giúp tìm lại nhóm gradient thật cao | Tăng số rollout và đo thứ hạng trên prompt độc lập |
| Chính sách chưa dùng hướng đó, nhưng học Text có thể thay đổi cách đọc | Đầu dò có thể dự báo nhóm sẽ học được về sau | Cố định ViT, học Text trong thời gian ngắn, đo lại giá trị từng nhóm Vision |
| Hướng bị chặn suốt quá trình học khả dụng | Mask Vision đơn thuần không tạo được lợi ích qua hướng đó | Can thiệp có giới hạn lên ViT, kiểm tra đầu ra sau giao diện và reward thật |

Trường hợp thứ hai có động lực đa phương thức mạnh nhất. Với $J$ đủ trơn và một thay đổi Text nhỏ $\Delta_L$, gradient reward theo nhóm Vision có thể thay đổi theo

$$
\nabla_g J(\theta_V,\theta_L+\Delta_L)
=\nabla_g J(\theta_V,\theta_L)
+\nabla^2_{gL}J\,\Delta_L+O(\|\Delta_L\|^2).
$$

Một nhóm ban đầu có gradient bằng 0 vẫn có thể học được về sau. Đại lượng cần dự báo là khả năng tương tác với **hướng học Text thực tế**. Điểm (8) chưa đo hạng tương tác này. Không cần tính Hessian để kiểm tra dự đoán. Có thể dùng cùng một checkpoint sau vài bước chỉ học Text, rồi thử từng mask. [Zhang và cộng sự](https://arxiv.org/abs/2610.23983) ghi nhận trong các môi trường agent rằng khả năng sử dụng thông tin ảnh có thể thay đổi khi độ chính xác probe của vision encoder tương đối ổn định. Kết quả đó tạo động lực cho phép thử này, chưa xác nhận V4 trên continual RLVR.

Cũng cần tách hai chế độ §3.8. Với mask thuần và một bước gradient reward chính xác, lợi ích bậc nhất là $\eta\|\nabla_g J\|^2$. Với bước khởi động có hướng $d_g$, lợi ích tức thời bậc nhất là $\langle\nabla_g J,d_g\rangle$. Cùng một nhóm có thể tốt để mở nhưng hướng khởi động lại làm giảm reward. Trong §2, thay $x_g$ bằng $-x_g$ giữ nguyên điểm đầu dò đã học lại và đảo dấu thay đổi logit của policy. Chọn dấu theo $G$ không giải quyết được sự bất định này.

## 5. Những vấn đề khác ảnh hưởng đến kết luận

1. **Thử cả ticket chưa xử lý được ứng viên đã mất ở bước xếp hạng.** Theo §3.5, mọi tập được thử lại đều sinh từ một danh sách ưu tiên. Nếu hai nhóm bổ trợ nhau bị loại ở (8), $D_3$ không còn cơ hội phát hiện cặp tốt. Cần lấy thêm một số ticket cùng chi phí ngoài danh sách để đo mức bỏ sót.
2. **Điều kiện $G,U,P>0$ đặt câu hỏi quá hẹp.** Thay ảnh kiểm tra mức phụ thuộc của đầu dò vào cặp ảnh–câu hỏi. Nó chưa cho biết hướng thay đổi có qua được giao diện hay có phù hợp với policy. Phép xoay ở §2.5 cho thấy ba điều kiện cũng không cần thiết cho giá trị RL dương.
3. **Đổi ngân sách Vision lấy ngân sách Text là một quyết định khác.** Một ticket Vision vượt mọi cận bootstrap vẫn có thể kém hơn dành cùng số trọng số cho Text. Nên đánh giá thứ hạng nội bộ nhánh trước khi kết luận phân bổ ngân sách thích nghi có lợi.
4. **Độ nhạy không đồng nghĩa với quên.** (11) đo ảnh hưởng trung bình của hướng tham số lên biểu diễn chuẩn hóa. Dịch chuyển có thể giữ nguyên thông tin hoặc chỉ thay đổi hệ tọa độ. (12) thu hẹp vùng thử theo thống kê cũ, nên thứ hạng đo cả tính hữu ích lẫn độ tự do được cấp. Cần so với bán kính chung và mức dịch chuyển thực tương đương, như V4 đã dự kiến.
5. **Chi phí và độ bất định.** Sáu lượt thử toàn ViT, nhiều lượt tích phân và tối đa 12 ứng viên thử lại là chi phí đáng kể cho một bộ chọn. Với tối đa 512 ảnh ở $D_3$, chỉ có tối đa 256 cặp độc lập. Ở 12 ứng viên, đuôi bootstrap $0{,}05/36$ chỉ có khoảng 28 trong 20.000 lượt lấy mẫu lại. Nên báo độ ổn định của quyết định mở ViT theo phân hoạch, seed và số ảnh. Tăng số lần bootstrap không tạo thêm ảnh độc lập.

## 6. Thí nghiệm có thể thay đổi đánh giá của reviewer

Tôi sẽ ưu tiên mở rộng H2 ở §4.3 trước khi chạy toàn bộ chuỗi continual. Phép so A–B–C đã đúng hướng. Cần thêm đối chứng D chỉ mở phần chung $B$ và giữ nguyên mask Text. A thắng B và C vẫn có thể xảy ra khi cả ba lựa chọn đều kém hơn D.

**Bước 1 — Đo giá trị ứng viên độc lập với quá trình chọn.** Lấy mẫu nhóm cùng tầng, cùng chi phí, cùng mức bảo vệ lịch sử ở cả bốn vùng điểm probe cao/thấp và rollout cao/thấp. Lấy cả nhóm bị (9) loại. Cố định phần mask còn lại. Tính $S_g^V$, lợi ích probe khi thử riêng và mức tăng reward thật $V_H$ trên prompt đánh giá mới. Tách điểm của từng nhóm khỏi điểm của cả ticket.

**Bước 2 — Đo hiệu quả ngay và sau khi Text thay đổi.** Từ mỗi checkpoint, tạo một nhánh giữ nguyên và một nhánh chỉ học Text trong số bước định trước. Trên từng nhánh, mở lần lượt các nhóm Vision đã chọn trước, học cùng số bước RLVR và so với đối chứng không thêm Vision. Trong phép đo cơ chế có thể đóng băng Text sau giai đoạn chung để cô lập ảnh hưởng của ViT. Sau đó xác nhận lại bằng cấu hình học đồng thời của V4. Dùng thêm đối chứng hiệu chuẩn trực tiếp bằng rollout sau giai đoạn Text với cùng tổng chi phí.

**Bước 3 — Kiểm tra thông tin tăng thêm.** Trong các cặp đã khớp về điểm rollout thấp, đo xác suất nhóm có điểm probe cao hơn cũng cho $V_H$ cao hơn, tính hòa bằng nửa điểm. Báo chênh lệch reward ghép cặp, tỷ lệ $V_H>0$, độ phủ của nhóm bất đồng và khoảng tin cậy theo seed, checkpoint, cụm ảnh. Đo thêm mức thiệt so với ticket tốt nhất trong một tập ứng viên đánh giá độc lập, dùng tách mẫu để tránh thiên lệch khi chọn cực đại. Không dựa vào một hệ số tương quan gộp qua các tầng và task.

**Bước 4 — Bảo toàn đúng tuyên bố.** Chạy hai chế độ reset và khởi động trên cùng mask. Với khởi động, đo ngay cả trước bước RL đầu tiên. Giữ đối chứng teacher forcing qua toàn VLM với cùng đáp án, mask ngẫu nhiên, tăng rollout cùng chi phí và đối chứng chuyển cùng ngân sách sang Text. Khi hiệu ứng đã xuất hiện, lặp lại trên một họ task giữ lại và đo quên ở cùng mức học mới.

| Kết quả | Kết luận reviewer có thể chấp nhận |
|---|---|
| Probe dự báo được lợi ích ở vùng rollout thấp, A thắng B và D dưới reset | Có thông tin tăng thêm về khả năng học của Vision so với tín hiệu rollout hiện tại |
| A còn thắng C và đối chứng chuyển ngân sách sang Text ở cùng chi phí | Có cơ sở thực nghiệm cho quyết định thay thế ticket và phân bổ ngân sách |
| Lợi ích chỉ xuất hiện sau giai đoạn học Text chung | Có bằng chứng phù hợp với giả thuyết khả năng đọc ảnh thay đổi theo quá trình học Text. Cần so với hiệu chuẩn rollout muộn |
| Hiệu quả chỉ đến từ việc giữ bước khởi động | Đóng góp nằm ở thích nghi thị giác có giám sát hoặc tương tác của nó với mask |
| Probe không dự báo được $V_H$ sau khi khớp điểm rollout | Nên dừng tuyên bố về bộ chọn RLVR, dù phép đo khả năng giải mã vẫn có giá trị chẩn đoán |

**Kết luận.** V4 có một vấn đề nghiên cứu đáng theo đuổi. Chính việc tách đầu dò khỏi decoder giúp nó phát hiện thông tin mà decoder bỏ qua, đồng thời làm nó thiếu thông tin để biết decoder có thể tận dụng thay đổi đó hay không. Câu hỏi có giá trị nhất cho bài báo là liệu khả năng giải mã tăng thêm có dự báo được **lợi ích RLVR trong tương lai của những nhóm mà rollout hiện tại xếp thấp**, sau khi đã kiểm soát chi phí và khả năng thay đổi cách đọc ảnh của Text. Đây là một giả thuyết kiểm chứng được và có trường hợp thất bại rõ ràng.
