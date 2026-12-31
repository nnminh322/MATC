# Phản biện proposal v2 về Fisher chéo ViT–LLM trong continual RLVR

*14/12/2026 · Nhận xét theo tiêu chí ICML cho [bản đề xuất](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v2.md). Các số liệu về Qwen3-VL dưới đây lấy từ bài CPO. Các phản ví dụ và mô phỏng trong bản nhận xét này là kiểm tra toán học riêng, chưa có kết quả huấn luyện phương pháp đề xuất.*

## Khuyến nghị

**Nên làm thí nghiệm kiểm chứng cơ chế. Nếu nộp bản hiện tại như một bài ICML, tôi nghiêng về Reject.** Lý do chính là mục tiêu dùng để tuyển chọn và bài toán tối ưu khi huấn luyện chưa khớp, phép lọc Fisher có thể phá tính lồi, và chưa có bằng chứng cho thấy bù liên nhánh có lợi trên ảnh mới ở cùng mức học task mới. Các vấn đề kỹ thuật đầu tiên sửa được. Kết quả kiểm chứng cuối cùng mới quyết định giá trị nghiên cứu.

Đóng góp đáng theo đuổi nhất là tìm ra **khi nào nên dành một phần ngân sách cho các hướng có gradient task mới rất nhỏ**. Hãy thử chứng minh rằng các hướng đó có thể tái tạo sai lệch đầu ra do nhánh kia gây ra trên nhiều ảnh cũ, đủ chính xác để việc đi ngược sai lệch đem lại lợi ích ngoài mẫu. Một phát hiện định lượng cho cả trường hợp thành công lẫn thất bại sẽ có giá trị hơn tuyên bố chung rằng Fisher đầy đủ tốt hơn Fisher đường chéo.

## 1. Cơ sở thực nghiệm và tính mới

Bảng 10 của [Luo và cộng sự, CPO v4, Phụ lục G](https://arxiv.org/html/2607.04364v4#A7) cho kết quả sau trên Qwen3-VL-4B trong chuỗi có MedBookVQA trước Navigation.

| Phương pháp | Navigation ngay sau khi học | Navigation sau We-Math2.0 | Mức giảm | We-Math2.0 sau khi học |
|---|---:|---:|---:|---:|
| GSPO | 85,85% | 59,56% | 26,29 điểm % | 61,49% |
| CPO | 83,64% | 72,24% | 11,40 điểm % | 66,20% |

Dữ liệu này xác nhận hiện tượng quên. Vẫn cần bằng chứng để quy mức quên này cho việc bỏ qua khối chéo ViT–LLM. CPO dùng độ dịch chuyển để chọn mask rồi phạt L1 trên các tọa độ được bảo vệ. Chính [§3.3–3.4 của bài CPO](https://arxiv.org/html/2607.04364v4) đã đi từ KL lịch sử tới Fisher đầy đủ trước khi xấp xỉ. Chênh lệch với CPO có thể đến từ cách đo độ nhạy, L1 so với bậc hai, cách neo, việc đóng băng phần lớn mô hình hoặc optimizer. Đối chứng trực tiếp nhất là Fisher block-diagonal trong cùng không gian B.

| Công trình liên quan | Phần đã có và hệ quả đối với đóng góp |
|---|---|
| [Optimal Brain Surgeon](https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html) | Bù một thay đổi tham số bằng điều chỉnh các tham số khác qua độ cong đã có tiền lệ trong pruning. |
| [Natural Continual Learning](https://arxiv.org/abs/2106.08085) | Dùng độ cong của tri thức cũ để định hướng quá trình tối ưu và kéo tham số về vùng được bảo vệ. Nên có đối chứng dùng cùng bộ nhớ và không tuyển chọn. |
| [Sketched Structural Regularization](https://arxiv.org/abs/2104.08604) và [SP-EWC](https://arxiv.org/abs/2611.20288) | Đã có các cách lưu thông tin ngoài đường chéo với chi phí thấp. SP-EWC nghiên cứu bảo toàn hành vi an toàn khi học reasoning, khác bài toán continual VLM nhưng gần về động cơ dùng không gian con. |
| [Das & Kempe, JMLR 2018](https://www.jmlr.org/papers/v19/16-534.html) | Hàm tập dạng $g_S^\top M_{SS}^{-1}g_S$ có cấu trúc của bài toán forward regression. Có thể khai thác kết quả về weak submodularity khi đủ điều kiện, cần xử lý riêng chi phí không đều. |
| [The Multiple Ticket Hypothesis](https://arxiv.org/abs/2602.01599) | Kết quả về mask ngẫu nhiên trong RLVR khiến random ticket trở thành đối chứng quan trọng. Chọn 1% trọng số tự do vẫn có thể cho hàng triệu bậc tự do. Điều đó chưa xác nhận vài nghìn hệ số cố định đủ cho MRCL. |

Một câu hỏi reviewer sẽ đặt ra là nếu xóa nhãn ViT/LLM sau khi dựng $B,C,h,g,c$, thuật toán (7)–(8) có đổi kết quả không? Với các đại lượng này cố định thì không. Thuật toán đang khai thác tương tác bất kỳ giữa các tọa độ. Muốn kết luận có cơ chế đặc thù đa phương thức, cần đo lợi ích tăng thêm của bù **khác nhánh** so với bù **cùng nhánh** và so với các cách chia khối ngẫu nhiên có cùng kích thước. Đây cũng là lý do cần tránh khẳng định tuyệt đối “chưa có phương pháp nào” ở §2.4.

## 2. Trực giác cần bổ sung

### Hai nhánh cùng quan trọng vẫn có thể không bù được cho nhau

Tại một anchor, đặt $s_V,s_L$ là score trên cùng ảnh, prefix và token. Với một bước ViT cố định $a$, Fisher mô tả

$$
q(a,b)=\tfrac12\mathbb E[(s_V^\top a+s_L^\top b)^2].
$$

Đây là bài toán hồi quy sai lệch $-s_V^\top a$ bằng các score của LLM với **một bộ hệ số chung cho mọi ảnh**. DeepStack tạo đường truyền gradient, chưa cho biết hai tập hàm này có phần giao lớn. Chẳng hạn, nếu ViT làm logit tăng trên một nửa số ảnh và giảm tương ứng trên nửa còn lại, còn hướng LLM chỉ thêm một bias chung, cả hai nhánh đều nhạy nhưng khối chéo trung bình có thể bằng 0. Ngược lại, nếu hai nhánh cùng thay đổi xác suất sinh ký hiệu trình bày, khối chéo có thể rất lớn dù mô hình vẫn đọc sai bản đồ.

Khi chỉ cho một tọa độ mỗi bên và $r=0$, (6) đúng. Tỷ lệ giảm của **mục tiêu có damping** so với $b=0$ là $C_{ij}^2/[C_{ii}(C_{jj}+\gamma)]$ nếu $a\ne0,C_{ii}>0$. Vì thế độ lớn tuyệt đối của $C_{ij}$ dễ gây hiểu lầm. Dấu còn đổi khi đảo dấu một cột của $B$. Tác động vật lý phụ thuộc vào tích $C_{ij}ab$. Với nhiều hướng, ngay cả $C_{LV}$ lớn vẫn có thể cho $C_{LV}a=0$ trên đúng hướng GSPO cần đi.

### Một mệnh đề có thể kiểm chứng trực tiếp

Dùng Fisher quần thể $F$ trên phân phối cũ, cố định $a$ với $a^\top F_{VV}a>0$ và tập hướng LLM được xét. Đặt $b_*=-F_{LL}^{\dagger}F_{LV}a$ là nghiệm tối ưu không damping và $\widehat b$ là bước thực tế từ dữ liệu hữu hạn. Do $F\succeq0$, $F_{LV}a$ thuộc ảnh của $F_{LL}$. Hoàn thành bình phương cho ta

$$
\frac{q(a,0)-q(a,\widehat b)}{q(a,0)}
=
\underbrace{\frac{a^\top F_{VL}F_{LL}^{\dagger}F_{LV}a}{a^\top F_{VV}a}}_{\text{phần sai lệch có thể bù}}
-
\underbrace{\frac{\|\widehat b-b_*\|_{F_{LL}}^2}{a^\top F_{VV}a}}_{\text{tổn thất do ước lượng và damping}}.
$$

Số hạng đầu nằm trong $[0,1]$. Lợi ích thật dương khi phần có thể bù lớn hơn sai số. Đây là đẳng thức cục bộ cho độ cong quần thể, chưa phải kết quả về accuracy. Trong thí nghiệm, đo trực tiếp vế trái bằng Fisher độc lập và bằng KL thật cho nhiều độ dài bước. Với nhiều anchor, tách riêng phần kéo về tâm $-M_{LL}^{-1}r_L$ và phần sinh ra bởi bước ViT $-M_{LL}^{-1}C_{LV}a$ khi $g_L=0$, $M=C+\gamma I$. Nếu bỏ qua, một bước quay về anchor có thể bị tính nhầm là bù liên nhánh.

### Kiểm tra số khi không có tín hiệu liên nhánh

Tôi mô phỏng một hướng ViT với score $y$ và 128 hướng LLM với score $X$. Mọi phần tử độc lập và có phân phối chuẩn tắc nên $F_{VL}=0$ trong quần thể. Mỗi lần lấy 256 mẫu, đặt $a=1$ và giải ridge như (6) mở rộng với $\gamma=0{,}01$. Trung bình 200 lần, tỷ số drift sau bù chia trước bù là **0,501 trên mẫu fit** và **1,934 trên quần thể**. Trên mẫu fit có vẻ giảm gần 50%, trong khi ngoài mẫu tăng khoảng 93%. Đây là ví dụ cho cơ chế hồi quy chưa hiệu chỉnh, không mô phỏng toàn bộ bước lọc của proposal và không dự đoán kết quả trên Qwen.

<details>
<summary>Mã NumPy tái lập kiểm tra trên</summary>

```python
import numpy as np

rng = np.random.default_rng(42)
n, p = 256, 128
ratios = []
for _ in range(200):
    X = rng.standard_normal((n, p))
    y = rng.standard_normal(n)
    G = np.einsum("ij,ik->jk", X, X) / n
    u = np.einsum("ij,i->j", X, y) / n
    b = -np.linalg.solve(G + 0.01 * np.eye(p), u)
    residual = y + np.einsum("ij,j->i", X, b)
    ratios.append([(residual**2).sum() / (y**2).sum(), 1 + (b**2).sum()])
print(np.mean(ratios, axis=0))
```

Với một mẫu độc lập, $\mathbb E[(y+x^\top b)^2\mid b]=1+\|b\|^2$. Đây là lý do tính được chính xác tỷ số quần thể của mỗi lần fit.

</details>

## 3. Kiểm tra lý thuyết theo từng phương trình

### §3.3, (2) — Lọc đồng dấu có thể phá tính bán xác định dương

Fisher thô là tổng các tích ngoài nên luôn PSD. Phép xóa từng phần tử theo dấu ở hai nửa không bảo toàn tính chất đó. Đặt

$$
T(u,v)=
\begin{pmatrix}
1&u&v\\u&1&u\\v&u&1
\end{pmatrix},
\quad F_1=T(0.9,0.7),\quad F_2=T(0.65,-0.1).
$$

Trị riêng nhỏ nhất của hai ma trận lần lượt là $0.02996$ và $0.02940$. Lấy trung bình rồi xóa cặp $(1,3),(3,1)$ do trái dấu cho $T(0.775,0)$, có trị riêng nhỏ nhất $1-\sqrt2(0.775)\simeq-0.096$. Nếu cả ba tọa độ cùng nhánh thì shrinkage chỉ trên khối chéo cũng không sửa được phản ví dụ. Damping khi giải (7) có thể cứu phép nghịch đảo nếu đủ lớn, nhưng (9) lại dùng $C$ gốc. Khi đó $H$ có thể giảm ngay cả khi rời một anchor duy nhất. Kiểm tra được bất đẳng thức (9) bằng số vẫn chưa khôi phục ý nghĩa drift hay tính lồi.

**Cách sửa.** Với $F$ thô, dùng $F_\rho=\rho F+(1-\rho)\operatorname{blockdiag}(F_{VV},F_{LL})$, $0\le\rho\le1$. Đây là tổ hợp lồi các ma trận PSD. Có thể co thêm về đường chéo. Dùng hai nửa để đánh giá chất lượng dự báo của bước bù trên các hướng thử có sẵn khi kết thúc task cũ và chọn độ co theo quy trình xác định trước. Nếu cần lọc từng phần tử, phải bảo đảm PSD sau lọc trước khi tính cả $C$ và $h$. Dưới giả thuyết không, hai ước lượng độc lập có dấu đối xứng vẫn đồng dấu với xác suất 1/2. Vì vậy đồng dấu tự nó là bộ lọc yếu khi có hàng triệu cặp.

### §3.3, (3)–(5) và §3.5, (9) — Có một kết quả mạnh hơn có thể chứng minh

Phép nén thành $C,h$ và công thức biến thiên (5) đúng chính xác với các dạng toàn phương đã chọn, cùng hệ tọa độ $B$ và trọng số cũ giữ nguyên. Muốn khôi phục giá trị tuyệt đối của $H_t$ từ bộ nhớ còn cần một hằng số vô hướng, nhưng kiểm tra (9) chỉ cần hiệu.

Ở cuối task $t$, anchor mới đóng góp đúng 0 tại $z_t$. Do đó

$$
H_{t+1}(z_t)=H_t(z_t)
\le H_t(z_{t-1})+\varepsilon_t.
$$

Vì $H_1=0$, bằng quy nạp, với checkpoint bất kỳ được chấp nhận trong task $t$ và các Fisher PSD,

$$
\frac{w_k}{2}\|z_n-z_k\|_{\widehat F_k}^2
\le H_t(z_n)\le\sum_{i=2}^{t}\varepsilon_i,\quad k<t.
$$

Đây là một chặn cho từng **surrogate** xuyên suốt chuỗi. Một task riêng vẫn có thể xấu đi hơn $\varepsilon_t$ trong một lần chuyển. Ví dụ một chiều với $z_1=0,z_2=2$, hai Fisher và trọng số đều bằng 1. Ở task 3, đi từ 2 về 0 giữ $H_3$ bằng 2, trong khi phạt của task 2 tăng từ 0 lên 2. Bước nhỏ từng minibatch cũng không giữ $z$ gần mọi anchor sau nhiều bước. Tổng ngân sách có thể tăng theo số task.

Để nối với KL thật, đặt $\delta=z-z_k$. Nếu trên đoạn nối từ anchor tới $z$, Hessian của KL có hằng số Lipschitz $L$ và $\|\widehat F_k-F_k\|_{\rm op}\le e$, Taylor cho

$$
D_k(z)\le \tfrac12\|\delta\|_{\widehat F_k}^2+
\tfrac e2\|\delta\|^2+\tfrac L6\|\delta\|^3.
$$

Điều này chỉ rõ hai đại lượng còn thiếu. Trên các hướng gần null mà solver ưu tiên, hai số hạng sai số có thể lấn át phần Fisher. Cần đo độ khớp của KL dự đoán và KL đo thật theo khoảng cách đến anchor, kể cả cuối task. Phần giới hạn của proposal đã thừa nhận tính cục bộ, nên tôi sẽ không yêu cầu một định lý bảo đảm không quên vô điều kiện.

### §3.4, (7)–(8) — Ba đại lượng đang được dùng lẫn nhau

Đặt $s=\varepsilon_t-[H_t(z_n)-H_t(\bar z_t)]\ge0$, $M=C+\gamma I$, và trong đoạn này mọi vector, ma trận đều hạn chế trên tập $S$ đang xét. Để diễn giải (7) thuận lợi nhất, trước tiên xét bài toán **đã thêm damping vào ràng buộc bước**, chưa xét chặn chuẩn riêng,

$$
V(S)=\max_d -g^\top d
\quad\text{với}\quad r^\top d+\tfrac12d^\top M d\le s.
$$

Hoàn thành bình phương quanh $-M^{-1}r$, đặt $Q=g^\top M^{-1}g$, $R=r^\top M^{-1}r$, $P=g^\top M^{-1}r$. Khi $Q>0$ và $2s+R>0$,

$$
d^*=-M^{-1}r-\sqrt{\frac{2s+R}{Q}}M^{-1}g,\qquad
V(S)=P+\sqrt{(2s+R)Q}.
$$

1. **(7) là dạng nghiệm KKT khi đã chỉ định đúng metric và chọn đúng $\lambda$.** Ở đây $\lambda=\sqrt{Q/(2s+R)}$. Nếu dùng (9) nguyên bản thì metric là $C$, có thể suy biến. Nếu thêm chặn cứng $\|d\|\le\tau$, điều kiện dừng có dạng $(\lambda C+\mu I)d=-(g+\lambda r)$ với hai nhân tử không âm. Nói chung không có lý do để $\mu/\lambda$ cố định bằng $\gamma$.
2. **(8) tính đúng $\Delta Q$, chưa phải $\Delta V$.** Khi $r=0$, $V=\sqrt{2sQ}$. Với $s>0$, chi phí bằng nhau và cùng tập xuất phát, hai cách xếp hạng trùng nhau. Khi chia gain cho các $c_j$ khác nhau, thứ tự có thể đảo. Khi $r\ne0$, cần tính thay đổi của cả $P,R,Q$. Nếu giữ $\lambda$ cố định trong bài toán Lagrange thì thay $g$ bằng $g+\lambda r$ và nhân gain với $1/(2\lambda)$ là hợp lệ cho mục tiêu phạt đó. Tối ưu lại $\lambda$ riêng cho từng tập có thể cho thứ hạng khác.
3. **Câu “hai số hạng triệt tiêu” ở dòng 91 quá mạnh.** Đặt $u=M_{jS}M_{SS}^{-1}g_S=1$. Khi $g_j=1$ thì tử số bằng 0, nhưng $g_j=3$ cho tử số 4. Khi ấy hướng mới có thể có giá trị do tự cải thiện task mới theo chiều ngược chiều bù. Thêm biến vào tập khả thi luôn cho phép đặt nó bằng 0. Để kết luận chọn đơn nhánh tốt hơn, cần tính chi phí cơ hội thay thế một hướng khác. Ngoài ra, $g_j\simeq0$ chỉ nói về bậc nhất. Với loss mới $-a+\kappa b^2/2$, một bước bù đủ lớn xóa hết lợi ích dù gradient theo $b$ tại gốc đúng bằng 0.

Trong chuỗi chuẩn, ngay đầu We-Math sau MedBook và Navigation, $r=w_1\widehat F_1(z_2-z_1)$ thường khác 0. Chạy riêng Navigation rồi We-Math chỉ kiểm tra được trường hợp đầu task có $r=0$. Đến giữa task thứ hai, điều kiện $r=0$ cũng thường đã mất. Tôi đã kiểm tra công thức $V(S)$, điều kiện dừng, đẳng thức phân rã lợi ích bù và gia số Schur trên 200 ma trận xác định dương ngẫu nhiên. Các phép kiểm tra số đều khớp với công thức giải tích.

### §3.4 — Greedy có thể bỏ lỡ đúng cặp cần tìm

Lấy ngân sách hai tọa độ chi phí bằng nhau, $r=0$ và

$$
M=\begin{pmatrix}1&0.99&0\\0.99&1&0\\0&0&1\end{pmatrix},
\qquad g=(1,0,1.1)^\top.
$$

Hướng 1 ở ViT, hướng 2 ở LLM, hướng 3 độc lập. Gain riêng lẻ là $1,0,1.21$. Greedy chọn 3 rồi 1, đạt $Q=2.21$. Cặp $(1,2)$ đạt $Q=1/(1-0.99^2)=50.25$. Với cùng ngân sách dương theo metric $M$, tỷ số giữa hai mức cải thiện tuyến tính là $\sqrt{50.25/2.21}\simeq4.77$, chưa tính giới hạn chuẩn khác. Đây là phản ví dụ cho suy luận từ gain cục bộ tới chất lượng của cả ticket. Nó không phủ nhận đẳng thức Schur.

Hướng 2 vô ích khi đứng một mình nhưng rất hữu ích sau hướng 1. Đây chính là tính bổ trợ mà đề xuất muốn khai thác và là trường hợp không có tính lợi ích biên giảm dần. Nên so sánh greedy với xét cặp từ đầu trên danh sách ứng viên ngắn, đổi một hướng sau khi chọn, và nghiệm vét cạn trên một bài toán nhỏ. Nếu sàng lọc theo $|g_j|$ ở cả hai phía, dễ loại luôn hướng bù.

### §3.5 — Cắt hệ số bước có thể đứng yên ngay khi còn hướng tốt

Ở biên, lấy $C=I,r=(1,0),g=(-2,1),\lambda=1$. Hướng (7) là $(1,-1)/(1+\gamma)$. Mọi $\alpha>0$ đều làm (9) vi phạm. Tuy nhiên $d=(-0.01,-0.1)$ cho $\Delta H=-0.00495$ và $-g^\top d=0.08>0$. Có thể co nhỏ $d$ để thỏa bán kính nhỏ hơn. Cách chọn $\lambda$ tùy ý rồi backtracking trên một tia có thể bỏ phí minibatch. Ví dụ này không áp dụng nếu đã giải chính xác nhân tử cho bài toán phù hợp.

**Hai cách hoàn thiện phương pháp.** Cách gọn nhất là chọn bài toán có damping ở trên, dùng $\Delta V/c_j$ và giải lại $\lambda$ trên mỗi tập, ghi rõ tác động của chặn chuẩn bổ sung. Nếu muốn giữ (9) chính xác, có thể tối thiểu hóa $g^\top d+\|d\|^2/(2\eta)$ dưới (9). Khi $C$ PSD, giải $(\eta^{-1}I+\lambda C)d=-(g+\lambda r)$, thử bước không ràng buộc trước rồi tìm $\lambda$ một chiều khi cần và điều kiện khả thi nghiêm ngặt thỏa. Khi đó hoặc tính gain cho cùng bài toán hoặc gọi (8) là heuristic và đo sai lệch xếp hạng. Cần nêu quy tắc cho task 1 khi chưa có Fisher, khi $g=0$ và khi toàn bộ ngân sách đã dùng.

## 4. Từ Fisher đến giữ năng lực reasoning

**Phân phối cần bảo toàn.** (2) là ước lượng Monte Carlo đúng của Fisher có điều kiện khi prefix có phân phối đã nêu, token được lấy từ policy và score cũng tính với chính policy đó. Lấy đều token trong mọi rollout gộp lại và lấy đều một vị trí trong mỗi rollout có thể cho hai cách đặt trọng số khác nhau khi độ dài thay đổi. Nếu ưu tiên entropy mà không hiệu chỉnh xác suất lấy mẫu, mục tiêu KL cũng thay đổi. Nếu muốn giữ nguyên mục tiêu, dùng phân phối đề xuất có hỗ trợ đầy đủ và trọng số importance sampling. Nếu chủ động đổi mục tiêu, cần nêu rõ đại lượng mới.

**Entropy cao không đồng nghĩa với phụ thuộc ảnh.** Mô hình có thể chắc chắn khi đọc đúng một mũi tên nhưng phân vân giữa nhiều cách diễn đạt bước suy luận kế tiếp. [Jin và cộng sự, VEPO](https://arxiv.org/abs/2606.03937) báo cáo việc lọc theo entropy có thể bỏ sót token nhạy thị giác. Để kiểm định trên chính MRCL, giữ prefix cố định và đo thay đổi phân phối khi thay ảnh bằng một biến thể hợp lệ có khác biệt thị giác được kiểm soát. Phân tách token lời dẫn, token chỉ hướng và đáp án. Tránh diễn giải thay đổi do ảnh nhiễu ngoài phân phối thành bằng chứng trực tiếp về grounding.

**KL trên policy lấy mẫu và exact match khi giải mã.** [CPO, mệnh đề 3.1 và phụ lục D–E](https://arxiv.org/html/2607.04364v4) liên hệ KL theo phân phối prefix cũ với chênh lệch kỳ vọng reward bị chặn của policy ngẫu nhiên. Chặn phụ thuộc độ dài chuỗi. Trong workspace, [GSPO train](/Users/nnminh322/Desktop/personal/Continual/vlm/CPO/scripts/GSPO-CL-4B/gspo.sh#L95) dùng nhiệt độ 0,8, [inference](/Users/nnminh322/Desktop/personal/Continual/vlm/CPO/src/eval/inference.py#L213) dùng 0 và repetition penalty 1,05. [Reward Navigation](/Users/nnminh322/Desktop/personal/Continual/vlm/CPO/src/train/reward_funcs_navigation.py#L51) cho điểm theo tiền tố đúng, còn test yêu cầu đúng toàn bộ đường đi.

Ví dụ $p=(0.501,0.499)$, $q=(0.499,0.501)$. KL chỉ khoảng $8\times10^{-6}$ nat nhưng argmax đã đổi. Nếu đó là hướng di chuyển quyết định thì một mẫu có thể mất toàn bộ điểm. Ngược lại, KL cao ở phần diễn giải có thể vô hại. Nên đo đồng thời KL chuỗi, chênh lệch logit giữa hai lựa chọn đầu ở token quyết định, tỷ lệ đổi hướng đầu tiên, tỷ lệ lỗi định dạng và exact match khi sinh tự do. Phân nhóm đường đi 2–10 và 11–15 bước vì các đường dài 11–15 chỉ xuất hiện ở test theo thiết kế được công bố.

**Chi phí và độ độc lập của score.** Một lần backward của tổng log-prob thường cho tổng score, không tự trả về từng vector score theo prefix. Trong decoder nhân quả, một activation ảnh có thể ảnh hưởng nhiều token tương lai. Cần kiểm tra hook bằng đối chiếu với gradient từng prefix trên mô hình nhỏ, gồm cả các tọa độ nằm ngoài ticket vừa train. Nếu các tọa độ này bị bỏ qua, bộ tuyển chọn ở task tiếp theo sẽ nhầm hướng chưa đo là hướng an toàn. Trước lọc, hạng của Fisher mẫu tối đa là $\min(N,d)$. Nhiều prefix từ cùng ảnh không tương đương nhiều ảnh độc lập.

Một cách giảm chi phí nếu mục tiêu là **Fisher cấp chuỗi** là tính score $u=\sum_\ell s_\ell$ riêng cho từng rollout on-policy. Vì $\mathbb E[s_\ell\mid x,y_{<\ell}]=0$, các tích chéo khác thời điểm có kỳ vọng bằng 0. Do đó $\mathbb E[uu^\top]=\mathbb E[\sum_\ell s_\ell s_\ell^\top]$ với horizon hữu hạn và xử lý EOS nhất quán. Phương án này đổi cách chuẩn hóa so với một số kiểu lấy mẫu prefix, có thể có phương sai lớn và cần kiểm tra riêng. Không áp dụng đẳng thức một cách máy móc cho rollout đã lọc theo reward.

## 5. Không gian B và ý nghĩa ngân sách

- Một cột $B$ nhân với một số $z_j$ chỉ tạo **một bậc tự do**, dù nó làm thay đổi hàng nghìn trọng số. Báo cáo riêng số hệ số học được, số trọng số gốc nằm trong hợp support, bộ nhớ và GPU-giờ. Nếu nhiều hướng cùng chạm một nhóm thì tổng $c_j$ có thể đếm trùng. Một vector kỳ dị của ma trận MLP toàn tầng thường trải qua nhiều channel. Cần ghi công thức dựng từng cột cho gate, up, down và xác định phần nào thực sự nằm trong một nhóm.
- Thay $B_j$ bằng $aB_j$ và $z_j$ bằng $z_j/a$ giữ nguyên mô hình. Damping $\gamma I$ và chặn chuẩn trong tọa độ $z$ có thể thay đổi thứ hạng dù không gian vật lý y hệt. Chuẩn hóa cột theo quy tắc công bố trước hoặc dùng metric $B^\top B$ khi phù hợp, xử lý các cột phụ thuộc tuyến tính. Cần báo cáo phổ và độ nhạy theo damping.
- Kích thước 4, 64 và 256 MiB cho một ma trận FP32 là đúng. Chi phí đầy đủ còn có biểu diễn $B$, thu score, phân rã, bộ nhớ tạm, truyền thông và chi phí chọn tập. Nên dùng Cholesky hoặc giải hệ có kiểm tra điều kiện. Đo độ ổn định của ticket khi thay batch GSPO. $g_j$ nhỏ do phương sai lớn hay do lấy trung bình các prompt trái dấu chưa đủ để gọi là hướng chỉ dùng cho bù.

## 6. Thí nghiệm tối thiểu để quyết định có nên đi tiếp

### Bước 1. Xác nhận có điều cần bù

Kiểm tra hiệu năng từng task cho cả $B$ đầy đủ và ticket theo đúng hạn mức. So với LLM-only, ViT-only, random cùng phân bổ theo tầng và GSPO/LoRA. Khởi tạo các nhánh so sánh từ cùng checkpoint sau Navigation. Đo forgetting của GSPO ngay trong $B$ trước khi áp dụng bất kỳ cơ chế nào. Nếu đóng băng ViT đã cho đường đánh đổi tốt tương đương, cần giải thích vì sao nên trả chi phí mở ViT. Kiểm tra cả chiều LLM cập nhật chính, ViT bù.

### Bước 2. Thử bác bỏ cơ chế trước khi chạy năm task

1. Tách độc lập theo **ảnh hoặc bài toán gốc** trước khi lấy rollout. Không để các prefix cùng ảnh đi vào cả hai nửa. Nếu dùng một tập để chọn damping, dành một tập khác cho đánh giá cuối. Tách đánh giá chẩn đoán khỏi luồng train replay-free. Không đưa ảnh hay chỉ số task cũ trở lại bộ chọn khi đã sang task mới.
2. Lấy nhiều gradient We-Math từ các nhóm prompt độc lập. Cố định bước chính $a$, ghép với từng phương án gồm không bù, bù khác nhánh, bù cùng nhánh và bước ngẫu nhiên cùng chuẩn. Thêm đối chứng đảo ghép score giữa hai nhánh theo mẫu trước khi dựng Fisher để phá liên hệ thực, giữ nguyên các khối trong nhánh. Hoán vị đồng thời tọa độ của $C,g,B$ chỉ đổi tên biến.
3. Thử nhiều độ dài bước trong khoảng thực tế của optimizer. Đo $1-D_{KL}(a,\widehat b)/D_{KL}(a,0)$ trên ảnh độc lập kèm hiệu tuyệt đối để tránh chia cho số rất nhỏ. Đo cả task mới trên batch khác, gồm $g_L^\top b$, thay đổi loss thực và reward. Khi cố định $a$, bước có bù thường dùng tổng chuẩn lớn hơn. Bổ sung so sánh cùng chuẩn hoặc cùng mức cải thiện thật trên We-Math.
4. Báo khoảng tin cậy ghép cặp theo ảnh, độ biến thiên qua seed và tỷ lệ hướng bù hữu ích. Nếu chỉ thấy giảm KL trên tập fit, dừng để xử lý sai số. Nếu chỉ giảm KL phần văn bản mà không giữ quyết định Navigation, cần thay đổi mục tiêu bảo toàn. Nếu cả bù cùng nhánh và khác nhánh đều tốt tương đương, đổi trọng tâm sang tuyển chọn theo độ cong tổng quát.

### Bước 3. Tách đóng góp của tuyển chọn và optimizer

Trên cùng dữ liệu, checkpoint khởi đầu, cơ sở, hạn mức và lịch rollout, chạy thiết kế $2\times2$ sau. Ký hiệu BD là giữ đầy đủ hai khối nội nhánh và bỏ khối chéo. Full là giữ thêm khối chéo. Dùng cùng họ solver và quy tắc đặt ngân sách cho các ô.

| Bộ chọn | Solver BD | Solver Full |
|---|---|---|
| BD | Mốc cơ sở | Đo lợi ích bù khi giữ cách chọn cũ |
| Full | Đo lợi ích chọn hướng khi bỏ bù trong solver | Phương pháp đầy đủ |

Với nhiều anchor, **phải lưu $h^{BD}=\sum_k w_k\operatorname{blockdiag}(\widehat F_k)z_k$ riêng** cho nhánh đối chứng, và tương tự với diagonal. Nếu chỉ xóa $C_{VL}$ nhưng giữ $h$ đầy đủ, tâm của ràng buộc bị sai. Ngay ở một anchor $z_1$, gradient giả thành $(C^{BD}-C)z_1$ thay vì 0. Với từng phương pháp, tính độ tăng drift bằng chính cặp $C,h$ nhất quán và dùng KL thật độc lập làm thước đo chung.

Thêm đối chứng **Full trên toàn bộ $d$ không chọn ticket** để biết việc chọn thực sự thêm gì khi $d$ đã nhỏ. Đánh dấu rõ đây là đối chứng khác ngân sách nếu vượt $K_{\max}$. Với các ticket cùng chi phí, thay riêng nhóm có $|g_j|$ nhỏ nhưng gain cao bằng nhóm ngẫu nhiên cùng nhánh và độ nhạy tương đương, rồi giải lại bước. Cách này kiểm định trực tiếp luận điểm về giá trị của các hướng bù.

Chạy cả chuyển tiếp cô lập và chuỗi MedBookVQA → Navigation → We-Math2.0 trước khi mở rộng đủ năm task. Đăng ký trước các cấu hình, so đường đánh đổi giữa retention và plasticity, báo cả accuracy ngay sau khi học và mức giảm sau chuyển task. Không lựa checkpoint bằng điểm task cũ. Ngoài số rollout cần báo cả GPU-giờ vì đo Fisher có thể tốn chi phí đáng kể.

**Hai lưu ý tái lập.** [MRCL đã sửa dữ liệu](https://huggingface.co/datasets/MaolinLuo/MRCL/blob/main/README.md) nên ghi revision chính xác. [Script CPO 4B trong workspace](/Users/nnminh322/Desktop/personal/Continual/vlm/CPO/scripts/GSPO-CL-4B/compute_mask.sh#L19) đặt top 10%, trong khi [Phụ lục E của CPO v4](https://arxiv.org/html/2607.04364v4#A5) ghi 2,5% cho 4B. Ngoài ra [launcher GSPO](/Users/nnminh322/Desktop/personal/Continual/vlm/CPO/scripts/GSPO-CL-4B/gspo.sh#L35) tự nạp mask nếu tìm thấy trong thư mục chung. Tách thư mục chạy và kiểm tra log để tránh vô tình bật CPO trong baseline GSPO.

## Điều gì sẽ thay đổi đánh giá của tôi?

Tôi sẽ đánh giá cao nếu bài chỉ ra được trên ảnh độc lập rằng sai lệch do một bước học thực sự gây ra ở một nhánh có thể được nhánh kia bù tốt hơn phương án cùng chi phí, rồi chứng minh việc chủ động tuyển các hướng đó cải thiện retention tại cùng plasticity qua nhiều lần chuyển task. Nếu solver Full thắng nhưng bộ chọn Full không mang thêm lợi ích, nên giữ kết quả về optimizer và bỏ tuyên bố mạnh về tuyển chọn. Nếu chỉ thắng diagonal và hòa BD, bằng chứng hiện tại ủng hộ vai trò của độ cong nội nhánh. Khi đó câu chuyện về tương tác ViT–LLM cần được xem xét lại.
