# Khi nào ViT và LLM có thể bù sai lệch cho nhau trong học liên tục?

**Tuyển chọn nhóm tham số bằng Fisher chéo cho continual VLM reasoning với RLVR**  
Đề xuất nghiên cứu · Phiên bản 3 · 14/12/2026

## Tóm tắt

Khi một mô hình thị giác–ngôn ngữ học giải toán hình học, cập nhật giúp mô hình đọc hình vẽ tốt hơn có thể làm nó chọn sai hướng trên bản đồ đã từng giải được. Nghiên cứu này đặt câu hỏi liệu có nên dành một phần ngân sách cập nhật cho những nhóm tham số có gradient rất nhỏ trên bài toán mới, nếu chúng giúp triệt tiêu sai lệch trên bài toán cũ do nhánh còn lại gây ra.

Chúng tôi xem khả năng bù giữa vision transformer (ViT) và mô hình ngôn ngữ (LLM) như một bài toán hồi quy trên thay đổi log xác suất của đầu ra. Cách nhìn này tách phần sai lệch có thể bù về mặt lý thuyết khỏi phần lợi ích mất đi do ước lượng từ ít mẫu. Phương pháp đề xuất ước lượng Fisher trong một không gian cập nhật cố định, hiệu chỉnh khối chéo bằng độ nhất quán giữa hai tập ảnh và tích lũy các dạng toàn phương quanh nhiều điểm neo. Trên task mới, thuật toán xét cả nhóm đơn lẫn cặp nhóm, dùng phần bù Schur để sàng lọc và giải cùng một bài toán tối ưu có ràng buộc để chọn nhóm và cập nhật mô hình.

Sau khi kiểm tra năng lực học của không gian cập nhật, chúng tôi sẽ kiểm tra liệu bước bù ước lượng từ Navigation có làm giảm phân kỳ KL trên **ảnh Navigation độc lập** khi mô hình học We-Math2.0 hay không. Kết luận về bảo toàn năng lực suy luận đòi hỏi thêm bằng chứng trên câu trả lời sinh tự do, ở cùng mức tiếp thu task mới và cùng ngân sách. Thiết kế thực nghiệm tách tác dụng của bộ chọn khỏi tác dụng của bộ tối ưu, đồng thời so sánh bù liên nhánh với bù trong cùng nhánh. Đây là kế hoạch nghiên cứu. Các con số hiệu năng đã công bố dưới đây thuộc về các phương pháp đối chứng.

## 1. Động lực và giả thuyết

Trong học liên tục không phát lại dữ liệu (*replay-free continual learning*), mô hình chỉ sử dụng dữ liệu huấn luyện của task hiện tại. Khi chuyển task, mô hình có thể giữ một bộ nhớ thống kê có kích thước cố định. Khi suy luận, mọi câu hỏi đều dùng chung một bộ trọng số và không có mã định danh task. Chúng tôi nghiên cứu thiết lập này trong hậu huấn luyện bằng học tăng cường với phần thưởng kiểm chứng được (RLVR). Một task là một giai đoạn học trên một tập bài toán có cùng giao thức chấm điểm.

Trên chuỗi MedBookVQA → Navigation → We-Math2.0 của MRCL, [Luo và cộng sự, CPO v4, Bảng 10](https://arxiv.org/html/2607.04364v4#A7) công bố kết quả sau cho Qwen3-VL-4B.

| Phương pháp | Navigation ngay sau khi học | Navigation sau We-Math2.0 | Mức giảm | Điểm We-Math2.0 |
|---|---:|---:|---:|---:|
| GSPO | 85,85% | 59,56% | 26,29 điểm % | 61,49% |
| CPO | 83,64% | 72,24% | 11,40 điểm % | 66,20% |

Sự suy giảm này có thể bắt nguồn từ nhiều yếu tố, gồm thay đổi biểu diễn thị giác, thay đổi cách LLM diễn giải ảnh, lối trình bày câu trả lời và độ dài chuỗi suy luận. Bảng trên xác lập quy mô vấn đề. Để quy một phần mức quên cho tương tác ViT–LLM, cần can thiệp trực tiếp vào cách bộ chọn và bộ tối ưu sử dụng tương tác đó.

[Qwen3-VL](https://arxiv.org/abs/2511.21631) đưa đặc trưng từ nhiều tầng thị giác vào decoder qua DeepStack. Cấu trúc này cho phép cả hai nhánh tác động lên cùng đầu ra. Khả năng bù đòi hỏi một điều kiện mạnh hơn. **Cùng một bước cập nhật ở nhánh đối ứng phải tái tạo được sai lệch với dấu ngược lại trên nhiều ảnh và nhiều trạng thái suy luận.** Chẳng hạn, nếu ViT làm tăng logit của một hướng di chuyển trên nửa số bản đồ và giảm trên nửa còn lại, một hướng LLM chỉ cộng độ lệch cố định sẽ không giúp ích. Ngược lại, hai nhánh có thể bù tốt cho nhau ở các từ nối mà vẫn chọn sai đường đi.

Chúng tôi kiểm định ba giả thuyết theo thứ tự.

| Giả thuyết | Dự đoán có thể bác bỏ |
|---|---|
| **H1. Khả năng bù ngoài mẫu** | Với bước chính lấy từ gradient task mới, bước bù ước lượng trên task cũ giảm KL trên ảnh độc lập tốt hơn ghép ngẫu nhiên và tốt hơn bù cùng nhánh có cùng chi phí. |
| **H2. Giá trị của việc tuyển chọn** | Khi giữ nguyên bộ tối ưu có khối chéo, chủ động chọn nhóm đối ứng giúp giữ điểm task cũ tốt hơn bộ chọn bỏ khối chéo. Lợi ích suy giảm khi thay riêng các nhóm đối ứng có gradient nhỏ. |
| **H3. Bảo toàn suy luận qua nhiều task** | Lợi ích còn tồn tại trên câu trả lời sinh tự do trong chuỗi nhiều điểm neo, khi kiểm soát mức học task mới, số hệ số được phép thay đổi và chi phí tính toán. |

Điều kiện tiên quyết là không gian cập nhật đủ sức học từng task và vẫn có hiện tượng quên cần giải quyết. Nếu điều kiện này thất bại, thí nghiệm trong không gian đó chưa trả lời được H1–H3.

## 2. Vị trí của nghiên cứu

**Học liên tục trong RLVR.** [GSPO](https://arxiv.org/abs/2507.18071) tối ưu ở cấp chuỗi. [CPO](https://arxiv.org/html/2607.04364v4) xuất phát từ KL hành vi trên truy vấn và prefix lịch sử, suy ra xấp xỉ Fisher rồi dùng độ dịch chuyển tham số để chọn các tọa độ chịu phạt L1. [RaPO của Lou và cộng sự](https://arxiv.org/abs/2605.09640) đưa độ dịch chuyển quỹ đạo vào tín hiệu thưởng và duy trì thống kê qua các task. [RAPO của Liu và cộng sự](https://arxiv.org/abs/2608.03660) điều chỉnh mức cập nhật và lấy mẫu theo rủi ro. Chúng tôi giữ mục tiêu GSPO và nghiên cứu quyết định dành ngân sách cho hướng nào trong hai nhánh.

**Độ cong và hiệu chỉnh tham số.** [Optimal Brain Surgeon](https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html) đã dùng độ cong để bù tác động của cắt tỉa. [EWC](https://arxiv.org/abs/1612.00796) sử dụng độ quan trọng từng tham số. [Natural Continual Learning](https://arxiv.org/abs/2106.08085) dùng thông tin độ cong cũ để định hướng tối ưu. [Sketched Structural Regularization](https://arxiv.org/abs/2104.08604) và [SP-EWC](https://arxiv.org/abs/2611.20288) cho thấy các cách giữ thông tin ngoài đường chéo với chi phí hạn chế. Vì vậy, riêng việc nén Fisher hay lấy nghịch đảo ma trận không đủ để xác lập đóng góp của nghiên cứu này.

**Lựa chọn tập con.** Kết quả của [Multiple Ticket Hypothesis](https://arxiv.org/abs/2602.01599) khiến tập ngẫu nhiên trở thành một đối chứng quan trọng trong RLVR. Một tỷ lệ nhỏ trọng số tự do vẫn có thể chứa hàng triệu bậc tự do. Khả năng học bằng vài nghìn hệ số liên kết nhiều trọng số cần được đo độc lập. Các kết quả về [lựa chọn biến trong hồi quy và tính dưới môđun yếu](https://www.jmlr.org/papers/v19/16-534.html) cũng gợi ý rằng độ tương quan cao giữa các hướng có thể làm suy yếu bảo đảm của lựa chọn tham lam.

**Đóng góp dự kiến** gồm một phép đo khả năng bù theo hướng học thực tế, một thủ tục chọn cặp có tính tới chi phí cơ hội dưới giới hạn drift, và một phép kiểm định xem phần lợi ích nào thực sự đến từ tương tác giữa hai nhánh. Công thức tối ưu dùng được với nhiều cách chia tham số. Tính đặc thù ViT–LLM sẽ được đánh giá bằng đối chứng cùng nhánh và phân hoạch ngẫu nhiên.

## 3. Cơ chế bù và đại lượng cần đo

### 3.1. Không gian cập nhật và ngân sách

Xét chuỗi task $\mathcal D_1,\ldots,\mathcal D_T$ có ranh giới đã biết. Gọi $\theta_0$ là trọng số Qwen3-VL-4B-Instruct ban đầu. Trong toàn bộ chuỗi, mô hình có dạng

$$
\theta(z)=\theta_0+Bz,\qquad z=(z_V,z_L)\in\mathbb R^d,\qquad B^\top B=I.
\tag{1}
$$

Mỗi cột $B_j$ gắn với một nhóm channel trong một MLP của đúng một nhánh. Trong ViT, một channel gồm một hàng của phép chiếu vào và một cột của phép chiếu ra. Trong LLM, một channel gồm hai hàng gate, up và một cột down. Giữ cố định bias, attention, embedding, các khối merger và DeepStack, các tầng chuẩn hóa và đầu dự đoán token. Gradient vẫn truyền qua các khối cố định.

Theo [cấu hình chính thức của Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/main/config.json), chiều ẩn ViT là 1.024 và LLM là 2.560. Chúng tôi dùng **15 channel ViT hoặc 4 channel LLM cho một hệ số**. Số trọng số gốc mỗi nhóm bằng nhau theo công thức

$$
c=15(2\cdot1024)=4(3\cdot2560)=30\,720\ \text{trọng số}.
\tag{2}
$$

Trong từng tầng, hoán vị channel bằng seed cố định, chia thành các nhóm rời nhau và bỏ phần dư. Phân bổ $d/2$ nhóm mỗi nhánh, chia đều tới mức có thể giữa các tầng theo thứ tự từ nông tới sâu. Với $P_j$ là phép giữ các phần tử thuộc nhóm $j$ và đặt các phần tử khác về 0, hướng mặc định là

$$
B_j=\frac{P_j\theta_0}{\|P_j\theta_0\|_2}.
\tag{3}
$$

Bỏ qua nhóm có chuẩn bằng 0. Các nhóm không giao nhau nên (1) đúng và $\|B\Delta z\|_2=\|\Delta z\|_2$. Có thể hiện thực bằng phép nhân các lát trọng số gốc với $1+z_j/\|P_j\theta_0\|_2$, rồi gộp hệ số vào trọng số khi suy luận. Không cần tạo ma trận $B$ đặc. Biến thể kiểm tra năng lực biểu diễn thay vector gốc từng nhóm bằng hướng ngẫu nhiên chuẩn hóa trên đúng tập trọng số, giữ nguyên số hệ số. Mỗi chuỗi chỉ dùng một cơ sở đã chốt.

Trong task $t$, tập $S_t$ (gọi là *ticket*) gồm tối đa $K$ hệ số được phép cập nhật. Phần còn lại giữ giá trị cuối task trước và có thể được chọn lại ở task sau. Với cách chia này, số trọng số gốc có thể thay đổi tối đa là $K_{\max}=30\,720K$. Ví dụ $K=256$ cho 256 bậc tự do và tối đa 7.864.320 trọng số gốc. Chúng tôi báo riêng hai con số này cùng GPU-giờ. Huấn luyện ít hệ số vẫn có thể phải lan truyền ngược qua hầu hết mô hình.

### 3.2. Từ phân phối chuỗi tới Fisher

Ở cuối task $k$, gọi $z_k$ là điểm neo và $\pi_k=\pi_{\theta(z_k)}$ là policy lấy mẫu. Với câu hỏi kèm ảnh $x$, $Y$ là chuỗi sinh tới EOS hoặc giới hạn độ dài. Dùng cùng nhiệt độ và quy tắc dừng khi sinh và tính log xác suất. Đại lượng cần xấp xỉ là KL thuận trung bình trên mỗi câu hỏi,

$$
D_k(z)=\mathbb E_{x\sim\mathcal D_k}
\left[D_{\rm KL}\big(\pi_k(Y\mid x)\,\|\,\pi_{\theta(z)}(Y\mid x)\big)\right].
\tag{4}
$$

Với score chuỗi $u=\nabla_z\log\pi_{\theta(z)}(Y\mid x)|_{z=z_k}$, đặt $F_k=\mathbb E[uu^\top]$. Tại điểm neo, gradient của (4) bằng 0 và Hessian bằng $F_k$ dưới điều kiện khả vi và cùng miền hỗ trợ. Vì thế $D_k(z_k+\delta)\simeq\tfrac12\delta^\top F_k\delta$ trong lân cận điểm neo.

Nếu $u=\sum_\ell s_\ell$ với $s_\ell$ là score token, thì $\mathbb E[s_\ell\mid x,Y_{<\ell}]=0$. Các tích chéo giữa hai thời điểm có kỳ vọng bằng 0. Với horizon hữu hạn và score sau EOS bằng 0,

$$
F_k=\mathbb E\!\left[\sum_\ell s_\ell s_\ell^\top\right].
\tag{5}
$$

Như vậy có thể dùng một gradient riêng cho mỗi chuỗi thay vì tính gradient riêng cho mọi prefix. Không chia log xác suất của từng chuỗi cho độ dài, vì phép chia này đổi trọng số trong (4). Các chuỗi có nhiều quyết định có thể đóng góp KL lớn hơn. Chúng tôi sẽ báo cả KL trên mỗi token như chỉ số phụ.

### 3.3. Khi nào một hướng có thể bù cho hướng khác?

Xét một điểm neo, một tập hướng chính ở ViT và một tập ứng viên bù ở LLM. Ký hiệu $F$ là Fisher quần thể giới hạn trên hai tập này. Với bước chính cố định $a$ và bước bù $b$,

$$
q(a,b)=\tfrac12\mathbb E[(u_V^\top a+u_L^\top b)^2].
\tag{6}
$$

Bước bù tốt nhất theo mô hình cục bộ là hệ số hồi quy của $-u_V^\top a$ theo $u_L$. Khi $a^\top F_{VV}a>0$, định nghĩa

$$
b_*=-F_{LL}^{\dagger}F_{LV}a,\qquad
\rho^2(a)=\frac{a^\top F_{VL}F_{LL}^{\dagger}F_{LV}a}{a^\top F_{VV}a}.
\tag{7}
$$

**Mệnh đề 1.** Với $F\succeq0$, ta có $0\le\rho^2(a)\le1$. Với mọi bước bù hữu hạn $\widehat b$, kể cả sau khi chọn nhóm và hiệu chỉnh ước lượng,

$$
\frac{q(a,0)-q(a,\widehat b)}{q(a,0)}
=\rho^2(a)-
\frac{\|\widehat b-b_*\|_{F_{LL}}^2}{a^\top F_{VV}a},
\qquad \|v\|_A^2=v^\top A v.
\tag{8}
$$

*Chứng minh.* Với mọi $v\in\ker F_{LL}$, biến $u_L^\top v$ bằng 0 hầu chắc chắn. Do đó $v^\top F_{LV}a=0$ và $F_{LV}a$ nằm trong ảnh của $F_{LL}$. Hoàn thành bình phương cho $q(a,b)=q(a,b_*)+\tfrac12\|b-b_*\|_{F_{LL}}^2$. Dùng $0\le q(a,b_*)\le q(a,0)$ thu được cả hai kết luận.

Điều kiện để bước bù có ích là sai số ước lượng trong (8) nhỏ hơn phần sai lệch có thể bù. Một khối chéo lớn vẫn có thể thỏa $F_{LV}a=0$ trên hướng học cụ thể. Mặt khác, ước lượng từ ít ảnh có thể cho giá trị rất cao trên tập vừa khớp. Vì vậy, phép đo chính dùng bước $\widehat b$ đã cố định và KL thật trên ảnh độc lập. Tỷ lệ giảm KL đo được ở bước hữu hạn có thể âm. Đó là dấu hiệu bước bù gây hại.

Với một cặp tọa độ và gradient task mới $g_j=0$ ở phía bù, lợi ích bậc nhất trên task mới giữ nguyên khi thêm $b$. Tuy nhiên, một thành phần loss mới dạng $\kappa b^2/2$ vẫn có thể xóa hết lợi ích đó. Mọi thử nghiệm bù đều phải đo thêm loss hoặc reward mới trên batch độc lập. Lập luận áp dụng tương tự khi LLM là nhánh chính hoặc khi hai tập hướng rời nhau nằm trong cùng một nhánh.

## 4. Phương pháp

### 4.1. Ước lượng và hiệu chỉnh Fisher trước khi rời task

Tại checkpoint cuối $z_k$, lấy $m$ câu hỏi theo phân phối huấn luyện của task hiện tại và sinh $R$ chuỗi mới độc lập có điều kiện trên mỗi câu hỏi. Dùng policy cuối task, không lọc theo reward, không dùng chuỗi từ policy cũ hơn và không tái cân bằng theo entropy. Tính score theo **toàn bộ $d$ tọa độ**, kể cả các hướng chưa được mở trong task vừa học,

$$
G_k=\frac1m\sum_{i=1}^m\frac1R\sum_{r=1}^R u_{ir}u_{ir}^\top.
\tag{9}
$$

Tích ngoài của gradient cộng gộp cả batch không phải phép tính trong (9). Có thể tích lũy theo từng khối hàng của ma trận score rồi giải phóng bộ nhớ. Kiểm tra gradient đối chiếu từng chuỗi trên batch nhỏ trước khi chạy quy mô lớn. Hạng của $G_k$ tối đa là $\min(d,mR)$ và tăng số rollout của cùng câu hỏi không thay thế được tính đa dạng của ảnh.

**Hiệu chỉnh độ tin cậy.** Trước khi sinh, chia ngẫu nhiên thành hai phần cân bằng theo ảnh hoặc bài toán gốc. Các biến thể của cùng ảnh thuộc cùng phần. Gọi $P,Q$ là hai khối $VL$ ước lượng riêng trên từng phần. Chọn hệ số $\alpha_k$ giảm sai số dự báo chéo giữa hai nửa theo chuẩn Frobenius,

$$
\begin{aligned}
\alpha_k
&=\arg\min_{0\le a\le1}
  \big(\|aP-Q\|_F^2+\|aQ-P\|_F^2\big)\\
&=\operatorname{clip}_{[0,1]}
  \frac{2\langle P,Q\rangle_F}{\|P\|_F^2+\|Q\|_F^2}.
\end{aligned}
\tag{10}
$$

Nếu mẫu số bằng 0, đặt $\alpha_k=0$. Đây là một quy tắc co khối dựa trên độ lặp lại của ước lượng. Nó không tối ưu trực tiếp lợi ích theo hướng ở (8) và có thể co quá mức khi tín hiệu chỉ nằm trong ít hướng. Báo $\alpha_k$ và đối chiếu với các giá trị cố định $0,0.5,1$. Không dùng dữ liệu task tương lai để chọn hệ số.

Đặt $\operatorname{BD}(G)=\operatorname{blockdiag}(G_{VV},G_{LL})$ và $\operatorname{Diag}(G)$ là ma trận chỉ giữ đường chéo. Với $\xi\in[0,1]$ cố định,

$$
\widehat F_k=(1-\xi)\left[\alpha_k G_k+(1-\alpha_k)\operatorname{BD}(G_k)\right]
+\xi\operatorname{Diag}(G_k).
\tag{11}
$$

Cả ba ma trận thành phần đều bán xác định dương (PSD), nên $\widehat F_k$ PSD và giữ nguyên đường chéo. Không xóa từng phần tử theo dấu. Nếu $\alpha_k=0$, mô hình tự trở về dạng tách hai nhánh cho task này. Chúng tôi báo cả tỷ lệ task có hệ số co bằng 0.

### 4.2. Bộ nhớ nhiều điểm neo

Mỗi task cũ có trọng số cố định $w_k>0$, mặc định $w_k=1$. Với $t$ là task đang học, định nghĩa hàm phạt xấp xỉ độ dịch chuyển hành vi (*drift*) và hai thống kê

$$
\begin{aligned}
H_t(z)&=\tfrac12\sum_{k<t}w_k\|z-z_k\|_{\widehat F_k}^2,\\
C_t&=\sum_{k<t}w_k\widehat F_k,\qquad
h_t=\sum_{k<t}w_k\widehat F_kz_k,\qquad
r_t(z)=C_tz-h_t .
\end{aligned}
\tag{12}
$$

Mọi thay đổi của $H_t$ được tính đúng bằng

$$
H_t(z+p)-H_t(z)=r_t(z)^\top p+\tfrac12p^\top C_t p .
\tag{13}
$$

Bộ nhớ lâu dài chỉ gồm $C_t,h_t$ ngoài trọng số và cơ sở chung. Để kiểm tra ràng buộc, dùng (13) từ điểm đầu task $\bar z_t=z_{t-1}$ với $p=z-\bar z_t$. Không cần lưu các checkpoint lịch sử. Sau khi cập nhật thống kê, loại ảnh, câu hỏi, rollout, score và Fisher riêng của task khỏi trạng thái mà thuật toán được phép truy cập.

**Mệnh đề 2.** Giả sử mọi bước được chấp nhận thỏa $H_t(z)-H_t(\bar z_t)\le\varepsilon_t$ với $\varepsilon_t>0$. Khi bộ nhớ được cập nhật theo (12), tại mọi checkpoint trong task $t$ và mọi $k<t$,

$$
\tfrac{w_k}{2}\|z-z_k\|_{\widehat F_k}^2
\le H_t(z)\le\sum_{i=2}^t\varepsilon_i .
\tag{14}
$$

*Chứng minh.* Từng số hạng không âm do (11). Điểm neo mới đóng góp 0 ngay khi được thêm vào, nên $H_{t+1}(z_t)=H_t(z_t)$. Quy nạp từ $H_1=0$ cho chặn trên.

(14) chặn từng dạng toàn phương bằng tổng ngân sách từ đầu chuỗi. Một task cũ vẫn có thể xấu đi hơn $\varepsilon_t$ trong một lần chuyển nếu task khác cải thiện. Để xác định khoảng cách tới KL thật, giả sử $\|\widehat F_k-F_k\|_{\rm op}\le e_k$ và Hessian của (4) là Lipschitz với hằng số $L_k$ trên đoạn từ $z_k$ đến $z$. Đặt $\delta=z-z_k$. Từ Taylor và (14),

$$
D_k(z)\le \frac{\sum_{i=2}^t\varepsilon_i}{w_k}
+\tfrac12e_k\|\delta\|_2^2+\tfrac{L_k}{6}\|\delta\|_2^3 .
\tag{15}
$$

Với reward $\mathcal R$ có khoảng biến thiên $B_k$ và cùng quy tắc lấy mẫu, bất đẳng thức Pinsker và Jensen cho $|\mathbb E_{\pi_k}\mathcal R-\mathbb E_{\pi_{\theta(z)}}\mathcal R|\le B_k\sqrt{D_k(z)/2}$. Cả hai kỳ vọng đều lấy trên cùng phân phối câu hỏi cũ. Ở đây KL tính theo **chuỗi**. Sai số ước lượng, quãng đường tích lũy và khác biệt giữa sampling với giải mã tham lam có thể làm chặn này ít thông tin. Chúng tôi không suy ra bảo đảm về exact match từ (14).

### 4.3. Một bài toán cho cả chọn nhóm và cập nhật

Ở bước $n$, ký hiệu $g=\nabla_z\mathcal L_{\rm GSPO}$ theo quy ước cực tiểu hóa loss, $C=C_t$ và $r=r_t(z)$. Với $m_n$ bước còn lại kể cả bước hiện tại, đặt

$$
D_n^H=H_t(z)-H_t(\bar z_t),\qquad
s_n=\frac{\varepsilon_t-D_n^H}{m_n},\qquad
W=I+\beta C/\bar c,\quad \bar c=\operatorname{tr}(C)/d.
\tag{16}
$$

Khi $\bar c=0$, đặt $W=I$. $s_n$ chia đều phần ngân sách còn lại và tự điều chỉnh nếu một bước làm giảm $H_t$. Hệ số $\beta\ge0$ điều khiển mức ưu tiên hướng ít drift khi ràng buộc còn lỏng. Nếu $\beta=0$ và ràng buộc chưa hoạt động, nghiệm chỉ dựa trên gradient mới. Chúng tôi sẽ đo tần suất trường hợp này.

Trên một tập $S$, ngoài $S$ đặt $p=0$. Định nghĩa lợi ích dự đoán $U_n(S)$ là giá trị tối ưu của bài toán

$$
\begin{aligned}
U_n(S)=\max_{p_S}\quad
&-g_S^\top p_S-\frac{1}{2\eta_n}p_S^\top W_{SS}p_S\\
\text{với}\quad
&r_S^\top p_S+\tfrac12 p_S^\top C_{SS}p_S\le s_n .
\end{aligned}
\tag{17}
$$

Đây là mức cải thiện tuyến tính đã trừ chi phí bước trong bài toán cục bộ. Nó có thể khác mức tăng reward sau khi huấn luyện. Thành phần $I$ của $W$ giữ chi phí bước dương ngay cả trên các hướng có độ cong ước lượng bằng 0. Thành phần chứa $C$ tăng chi phí dọc những hướng nhạy trên task cũ. Hạng bậc hai nằm trong bộ tối ưu, giữ nguyên cách lấy mẫu, advantage và clipping của GSPO. Không chạy thêm AdamW hay weight decay sau nghiệm (17).

Chọn $\eta_n=\min(\eta_n^{\rm sched},\tau/\|g\|_2)$ với lịch dương và bán kính $\tau>0$. Ở lúc tuyển chọn, dùng cùng gradient đầy đủ và cùng $\eta_n$ cho mọi tập ứng viên. Khi ticket đã cố định, chỉ cần gradient trên ticket. Nếu gradient bằng 0 hoặc lịch học bằng 0, quy ước bước bằng 0. Nhờ $W\succeq I$, (17) có nghiệm duy nhất, kể cả khi $C$ suy biến. Với tập rỗng đặt $U_n(\varnothing)=0$.

Đặt $A(\lambda)=W/\eta_n+\lambda C$, $b(\lambda)=g+\lambda r$. Với $s_n>0$, điều kiện tối ưu Karush–Kuhn–Tucker cho

$$
p_S(\lambda)=-A_{SS}(\lambda)^{-1}b_S(\lambda),\qquad
U_n(S)=\min_{\lambda\ge0}
\left[\lambda s_n+\tfrac12 b_S(\lambda)^\top A_{SS}(\lambda)^{-1}b_S(\lambda)\right].
\tag{18}
$$

Trước hết thử $\lambda=0$. Nếu bước vi phạm ràng buộc, khởi tạo cận trên bằng 1, tăng gấp đôi cho tới khi khả thi rồi chia đôi để tìm nghiệm trên biên. Đạo hàm của hàm đối ngẫu theo $\lambda$ bằng $s_n-r_S^\top p_S-\tfrac12p_S^\top C_{SS}p_S$ và không giảm do tính lồi. Giải hệ bằng Cholesky, hoặc phân rã riêng $C_{SS}$ một lần khi $S$ cố định vì $W_{SS}$ là hàm affine của nó. Chọn đầu mút khả thi và kiểm tra lại (13) với bước thực sự được áp dụng.

**Bảo đảm bước.** Với nhân tử tối ưu, nhân điều kiện dừng với $p$ và dùng điều kiện bù trừ cho

$$
-g^\top p=\eta_n^{-1}p^\top Wp+
\lambda\left(s_n+\tfrac12p^\top Cp\right)
\ge\eta_n^{-1}\|p\|_2^2 .
\tag{19}
$$

Suy ra $\|p\|_2\le\eta_n\|g\|_2\le\tau$. Đồng thời $D_{n+1}^H\le D_n^H+s_n\le\varepsilon_t$. Nếu $\varepsilon_t>0$, phần dư dương được duy trì trước bước cuối trong số học chính xác vì mỗi lần chỉ được dùng tối đa $1/m_n$ phần dư. Nếu sai số số học làm hết phần dư sớm, tính lại bằng độ chính xác cao hơn. Với $s_n=0,r_S=0$, giải trên $\ker C_{SS}$, còn $s_n=0,r_S\ne0$ vẫn có điểm khả thi nghiêm ngặt. Nếu kiểm tra khả thi thất bại, giữ nguyên trạng thái, ghi nhận lỗi và tính minibatch đó vào ngân sách.

**Nhận diện thành phần bù.** Với $S$ đã chọn, giữ cố định $\lambda$ và bước ViT $p_V$. Phương trình hàng LLM cho

$$
p_L=-A_{LL}^{-1}g_L-\lambda A_{LL}^{-1}r_L
     -A_{LL}^{-1}A_{LV}p_V .
\tag{20}
$$

Ba số hạng lần lượt thể hiện tác động trực tiếp từ gradient mới, lực kéo về các điểm neo và đáp ứng với bước ViT. Phân rã này là đẳng thức tại nghiệm đã cho. Khi can thiệp bằng cách bỏ khối chéo, phải giải lại toàn bộ bài toán vì cả $\lambda$ và $p_V$ đều có thể thay đổi. Cách phân tích này tránh quy mọi chuyển động ở nhóm có gradient nhỏ cho cơ chế bù.

### 4.4. Chọn cả nhóm đơn và cặp nhóm

Mục tiêu tuyển chọn ở đầu task là tìm tập $S$ có $|S|\le K$ với $U_n(S)$ lớn. Với tập bổ sung $J$ gồm một hoặc hai nhóm rời $S$, lợi ích thực trong bài toán cục bộ là

$$
\Delta U(J\mid S)=U_n(S\cup J)-U_n(S).
\tag{21}
$$

Một nhóm có thể không mang lại lợi ích khi đứng riêng nhưng trở nên hữu ích trong cặp. Ví dụ khi ràng buộc lỏng, đặt $\eta_n=1$, $g=(1,0,1.1)^\top$ và $W$ tỉ lệ với ma trận có đường chéo đơn vị, chỉ hai phần tử $(1,2),(2,1)$ ngoài đường chéo bằng $0.99$. Với ngân sách 2, chọn từng nhóm sẽ lấy 3 rồi 1, trong khi cặp $(1,2)$ có giá trị lớn hơn khoảng 22,7 lần theo (17). Ví dụ minh họa tính bổ trợ trong một ma trận xác định dương, không dự báo mức tăng reward thực tế.

**Mệnh đề 3.** Gọi $\lambda_S$ là nghiệm đối ngẫu hữu hạn của tập hiện tại. Lấy $A,b$ ở $\lambda_S$ và đặt

$$
L_J=A_{JJ}-A_{JS}A_{SS}^{-1}A_{SJ},\qquad
v_J=b_J-A_{JS}A_{SS}^{-1}b_S .
$$

Khi đó

$$
0\le\Delta U(J\mid S)\le
\mathcal B(J\mid S)=\tfrac12v_J^\top L_J^{-1}v_J.
\tag{22}
$$

*Chứng minh.* Đặt bước ở $J$ bằng 0 cho thấy nghiệm cũ vẫn khả thi. Tại $\lambda_S$, giá trị đối ngẫu của tập mở rộng là cận trên của $U_n(S\cup J)$, trong khi đối ngẫu của $S$ bằng $U_n(S)$. Hiệu hai giá trị theo công thức nghịch đảo khối đúng bằng vế phải (22). Với $S$ rỗng, lấy $\lambda_S=0$ và bỏ các hạng chứa $S$. Nếu hai tập có cùng nhân tử tối ưu, cận trên đạt dấu bằng.

**Thuật toán tìm tập.** Tại mỗi vòng, tính cận cho mọi nhóm đơn chưa chọn. Lấy tối đa 8 nhóm có cận cao nhất mỗi nhánh làm đầu cặp. Ghép mỗi đầu với **mọi** nhóm còn lại ở cả hai nhánh, kể cả nhóm có $g_j=0$. Nếu chỉ còn một chỗ, chỉ xét nhóm đơn. Khử cặp trùng và xếp ứng viên theo $\mathcal B(J\mid S)/|J|$ giảm dần. Lần lượt giải lại (18) trên $S\cup J$, giữ tỷ số $\Delta U/|J|$ tốt nhất. Có thể dừng quét khi mọi cận còn lại không vượt tỷ số tốt nhất. Khi tính gần đúng, dùng cận đối ngẫu của tập mở rộng trừ giá trị nguyên thủy khả thi của tập hiện tại, cộng sai số làm tròn bảo thủ. Nếu chưa phân biệt được hai ứng viên, giải chính xác hơn hoặc áp dụng quy tắc phá hòa theo chỉ số cố định.

Thêm ứng viên thắng và lặp tới khi hết ngân sách hoặc không còn lợi ích dương trong danh sách. Sau cùng thử một lượt hoán đổi một nhóm đã chọn với một nhóm ngoài tập, dùng cùng (21) và chỉ nhận thay đổi tăng $U_n$. Với thao tác đổi, so sánh trực tiếp hai giá trị tối ưu trước và sau khi đổi. Với bài toán lớn, giới hạn lượt đổi ở 8 nhóm có tổn thất nhỏ nhất khi bỏ và 16 nhóm ngoài tập có cận đơn lớn nhất. Cận (22) giúp bỏ qua phép giải thừa **trong danh sách đã tạo**. Danh sách đầu cặp, lựa chọn tham lam và lượt đổi đều là heuristic. Không có bảo đảm tối ưu tổ hợp toàn cục.

### 4.5. Quy trình một task và chi phí

1. **Khởi tạo.** Đặt $z=\bar z_t$, cố định $C_t,h_t$ trong toàn task. Task đầu có $C_1=h_1=0$, $W=I$ và không cần ngân sách drift. Khi ấy chọn top-$K$ theo $|g_j|$ giải đúng bài toán tập con và bước đầu là gradient descent trên tập đã chọn.
2. **Tuyển chọn.** Từ các rollout GSPO đầu task, tính gradient trung bình trên toàn bộ $d$ hướng. Lấy batch đầu có tín hiệu theo quy tắc cố định và dùng lại batch này cho bước đầu tiên. Nếu chưa có tương phản reward hay gradient bằng 0, tiếp tục theo ngân sách sẵn có. Nếu hết ngân sách vẫn không có tín hiệu, giữ checkpoint và báo task không học được. Giữ $S_t$ cố định để cô lập tác dụng của lựa chọn ban đầu.
3. **Cập nhật.** Với mỗi batch tiếp theo, tính lại gradient trên $S_t$, ngân sách còn lại và nghiệm (17). Dùng gradient ước lượng từ batch hiện tại trong (19) để bảo toàn điều kiện dừng đã suy ra. Đếm riêng bước không có tín hiệu, bước có ràng buộc hoạt động và bước bị từ chối vì lỗi số.
4. **Kết thúc.** Tại $z_t$, khi còn quyền truy cập dữ liệu task hiện tại, tính (9)–(11) rồi cập nhật $C_{t+1}=C_t+w_t\widehat F_t$, $h_{t+1}=h_t+w_t\widehat F_t z_t$. Sau đó giải phóng các trạng thái riêng của task. Có thể bỏ lần thu Fisher cuối cùng nếu chuỗi thực sự kết thúc.

Một ma trận FP32 có kích thước $d^2$ chiếm 4, 64 hoặc 256 MiB khi $d$ lần lượt bằng 1.024, 4.096 hoặc 8.192. Đây chỉ là chi phí của một ma trận. Tích lũy Fisher từ $N=mR$ vector score cần $O(Nd^2)$ phép tính ngoài chi phí sinh và lan truyền ngược. Có thể dùng chung phép giải cho các cột ứng viên tại một $\lambda_S$. Phân rã riêng trên ticket cố định tốn $O(K^3)$ một lần, sau đó mỗi bước cần $O(K^2)$ để đổi cơ sở và $O(K)$ mỗi lần thử nhân tử trong cơ sở riêng. Chi phí xét cặp và giải lại nhiều tập lúc tuyển chọn có thể lớn. Chúng tôi báo số tập thực sự phải giải, thời gian từng pha, bộ nhớ đỉnh, tổng token sinh và GPU-giờ.

## 5. Thiết kế thực nghiệm

### 5.1. Giao thức và tách dữ liệu

Dùng Qwen3-VL-4B-Instruct và [MRCL đã hiệu chỉnh](https://huggingface.co/datasets/MaolinLuo/MRCL/blob/main/README.md). Ghi revision của mô hình, dữ liệu và mã trước khi chạy. MRCL đã sửa lỗi lộ đáp án do khoảng trắng ở MedBookVQA và loại mẫu trùng hoặc rỗng ở We-Math2.0. Chạy lại baseline trên cùng revision. Các số ở §1 chỉ là động lực nghiên cứu.

**Huấn luyện.** Giữ reward của từng task, gồm điểm theo tiền tố di chuyển đúng ở Navigation, điểm từng phần ở các câu nhiều đáp án và phạt câu quá ngắn theo mã MRCL. Theo [CPO v4, Phụ lục E](https://arxiv.org/html/2607.04364v4#A5), cấu hình tham chiếu dùng 8 rollout mỗi prompt, nhiệt độ 0,8, giới hạn 2.048 token, clipping GSPO hai phía $3\cdot10^{-4}$ và $4\cdot10^{-4}$. MedBookVQA có 300 bước, các task còn lại 600 bước ở quy mô 4B. Các rollout lấy Fisher được tính riêng vào chi phí, kể cả khi không dùng cho gradient RL.

**Tách dữ liệu.** Trong pilot, chia train theo ảnh hoặc bài toán gốc thành 80% để học và thu Fisher, 10% để hiệu chuẩn trên task hiện tại, 10% giao cho chương trình đánh giá độc lập. Điểm dev của task hiện tại chỉ dùng để chốt cấu hình học một task, trước thí nghiệm chuyển tiếp. Hai nửa trong (10) đều nằm trong phần được phép thu Fisher. Cố định phép chia và kiểm tra trùng lặp trước khi sinh rollout. Khi chạy xác nhận, khóa thiết kế và dùng split chính thức của MRCL. Không cập nhật mô hình, chọn nhóm, điều chỉnh siêu tham số hay chọn checkpoint bằng điểm task cũ hoặc test.

**Đánh giá tách biệt.** Chương trình đánh giá được quyền truy cập tập giữ riêng hoặc test và lưu bản sao điểm neo phục vụ đo KL. Nó chỉ nhận checkpoint hay bước cần đánh giá từ quá trình train, không trả lại logits, score, dữ liệu hoặc kết quả cho thuật toán. Bản sao đánh giá không tham gia bộ nhớ huấn luyện. Kết quả pilot chỉ quyết định giả thuyết nào còn đáng kiểm chứng. Nếu sửa thuật toán sau pilot, ghi rõ đây là phiên bản khám phá và xác nhận trên dữ liệu chưa dùng.

### 5.2. Cấu hình xuất phát và kiểm tra năng lực học

Các giá trị sau là lựa chọn ban đầu cho pilot. Mỗi lượt phân tích độ nhạy chỉ thay một yếu tố so với cấu hình mốc.

| Thành phần | Mốc ban đầu | Phép kiểm tra độ nhạy |
|---|---|---|
| Số chiều và hạn mức | $d=4096,\ K=256$ | $d\in\{1024,8192\}$, $K\in\{128,512,d\}$ khi khả thi |
| Cơ sở | Hướng (3), chia đều hai nhánh | Đổi seed phân nhóm, hướng ngẫu nhiên trên cùng tập trọng số, tập riêng từng nhánh |
| Thu Fisher | Dùng mọi câu hỏi trong phần train được phép truy cập, $R=2$ chuỗi mỗi câu | $R=1,4$ và các tập con ảnh lồng nhau |
| Hiệu chỉnh | $\xi=0.1$, $\alpha_k$ theo (10) | $\xi=0$, $\alpha_k$ cố định, hoán vị ghép score |
| Bộ tối ưu | $\beta=1$, $w_k=1$ | $\beta=0$ để tách ảnh hưởng của metric khỏi giới hạn cứng |
| Ngân sách | $\varepsilon_t=0.1$ trên thang KL chuỗi của (4) | $0.01,1$ và bỏ ràng buộc, báo tỷ lệ bước bị giới hạn |
| Tìm kiếm | 8 đầu cặp mỗi nhánh và một lượt đổi | Chọn đơn, bỏ lượt đổi, vét cạn ở $d=16,K=4$ |

Vì chuẩn hóa (3) thay đổi thang gradient, không sao chép trực tiếp learning rate của AdamW trên toàn mô hình. Trên tập phát triển đơn task, đo $G_0$ là trung vị chuẩn gradient khác 0 trên các batch thử và $L_0$ là trung vị chuẩn của phần trọng số gốc thuộc một tập $K$ nhóm ngẫu nhiên. Thử $\tau/L_0\in\{10^{-5},10^{-4},10^{-3}\}$, lấy $\eta_{\rm peak}=\tau/G_0$ và dùng warmup 10% rồi giảm cosine. Ước lượng các thang này một lần trên task hiện tại ở checkpoint chung trước phép so sánh, tính chi phí hiệu chuẩn vào ngân sách và giữ cùng lịch cho các ô đối chứng. Với chuỗi có lịch sử khác nhau, áp dụng cùng quy tắc đã khóa tại từng điểm chuyển task. Nếu $G_0$ không xác định, báo tỷ lệ nhóm rollout có phương sai reward bằng 0 và kiểm tra tín hiệu học trước khi so solver.

**Điều kiện tiếp tục.** Trên Navigation và We-Math2.0 học độc lập, so GSPO toàn mô hình, LoRA, toàn bộ $B$, tập $K$ theo gradient và tập $K$ ngẫu nhiên. Đo phần tăng điểm so với mô hình gốc. Ngưỡng pilot đề xuất là tập $K$ đạt ít nhất 80% mức tăng của GSPO toàn mô hình trên cả hai task khi mức tăng tham chiếu dương và phân biệt được với nhiễu. Nếu toàn bộ $B$ đạt mà tập $K$ không đạt, khảo sát ngân sách và cách chọn. Nếu ngay cả toàn bộ $B$ cũng không đạt, ưu tiên thay cơ sở. Sau đó chạy GSPO không bảo toàn trong cùng $B$ trên Navigation → We-Math2.0. Nếu mức quên không phân biệt được với nhiễu, chuyển tiếp này chưa đủ để chứng minh lợi ích giữ kiến thức. Ngưỡng 80% là tiêu chí thực dụng định trước cho pilot.

### 5.3. H1 — Thí nghiệm bù trên ảnh độc lập

Khởi đầu bằng chuỗi cô lập Navigation → We-Math2.0 để có một điểm neo và $r=0$. Từ checkpoint chung sau Navigation, lấy 32 batch We-Math2.0 độc lập theo prompt khi đủ dữ liệu. Không huấn luyện tuần tự giữa các lần thử. Mỗi lần đều quay lại đúng checkpoint sau Navigation. Với mỗi batch, chọn $K/2$ hướng có $|g_j|$ cao nhất ở nhánh chính và lấy bước $a$ theo (17) chỉ trên các hướng đó. Thử cả ViT → LLM và LLM → ViT, ghi nhận các bước bằng 0. Thực hiện cùng can thiệp ở các tỷ lệ $0.25,0.5,1$ của bước tham chiếu.

Với $a$ cố định, dành $K/2$ vị trí còn lại cho tập bù $J$. Để cô lập cơ chế, tạm bỏ gradient mới trên $J$ trong phép thử này. Ở mỗi phía bù, xếp nhóm theo điểm tỉ lệ với mức giảm riêng lẻ $[(\widehat F_{jA}a)^2/(\widehat F_{jj}+\gamma)]$, trong đó $A$ là tập chính. Sau khi lấy đủ nhóm, giải đồng thời

$$
\widehat b_J=-(\widehat F_{JJ}+\gamma I)^{-1}\widehat F_{JA}a,\qquad
\gamma=0.1\operatorname{tr}(\widehat F)/d .
\tag{23}
$$

Nếu trace bằng 0, đặt $\widehat b=0$ và ghi nhận không có tín hiệu. Đây là can thiệp chẩn đoán theo (6) trên bản sao đánh giá. Các bước thử không được ghi vào checkpoint huấn luyện và có thể nằm ngoài ngân sách của (17). Kiểm tra lại với các nhóm do bộ chọn thực tế tìm được. Ở lần kiểm tra này, giữ cùng $a$, độ dài và số hướng đối ứng giữa các phương án.

| Can thiệp | Câu hỏi được kiểm tra |
|---|---|
| Chỉ bước $a$ | Sai lệch ban đầu lớn tới đâu? |
| Bù từ nhánh kia theo (23) | Khối chéo có dự báo được chiều bù trên ảnh khác? |
| Bù bằng các nhóm rời $A$ trong cùng nhánh | Có cần đến nhánh kia với cùng số hướng và chi phí? |
| Bước ngẫu nhiên trên cùng tập tọa độ, cùng chuẩn với bước bù | Lợi ích có phụ thuộc hướng cụ thể? |
| Hoán vị các hàng score LLM so với ViT trước khi lập Gram | Phá ghép theo mẫu trong khi giữ từng khối nội nhánh có làm mất lợi ích? |

Với đối chứng hoán vị, tạo bản Gram đã phá ghép ngay khi kết thúc Navigation, chỉ giữ ma trận cho thí nghiệm chẩn đoán. Dùng các hàng có trọng số bằng nhau và giữ nguyên hệ số co của phương án thật. Để tách tác dụng của hướng khỏi tác dụng của độ dài, so thêm các bước cùng chuẩn tổng và so ở cùng mức giảm loss We-Math trên batch độc lập. Ước lượng mức giảm loss trên lưới độ dài bước bằng cùng một batch We-Math chưa dùng để tạo hướng. Chỉ nội suy trong đoạn đơn điệu có miền giá trị chung. Khi không thể khớp hai phương án, ghi rõ thiếu miền so sánh.

**Thước đo chính.** Với mỗi ảnh đánh giá, lấy các prefix theo policy Navigation tại điểm neo. Tính tổng KL giữa hai phân phối token đầy đủ trên cùng prefix, rồi lấy trung bình theo chuỗi và ảnh để ước lượng (4). Gọi $\overline D(a,b)$ là trung bình trên cùng bộ ảnh và hướng thử. Báo cùng lúc

$$
\Delta_{\rm KL}=\overline D(a,0)-\overline D(a,\widehat b),\qquad
R_{\rm KL}=1-\frac{\overline D(a,\widehat b)}{\overline D(a,0)}.
\tag{24}
$$

Dùng chênh lệch KL có dấu, tính theo nat, cho kiểm định. Chỉ báo tỷ số khi mẫu số vượt ngưỡng nhiễu số đo bằng phép chạy lặp không cập nhật. Không lấy trung bình tỷ số của những ảnh riêng lẻ có KL gần 0. Báo thêm tỷ lệ hướng giúp ích, sai lệch giữa dự báo bậc hai và KL thật, đóng góp trực tiếp $-g_J^\top \widehat b_J$ đo trên batch khác và thay đổi reward We-Math khi sinh mới.

H1 được ủng hộ ở chiều đã định trước ViT → LLM nếu tại bước chuẩn, khoảng tin cậy ghép cặp 95% của mức giảm KL so với từng đối chứng chính (không bù, cùng nhánh, hoán vị) nằm phía trên 0 và kiểm định một phía còn ý nghĩa sau hiệu chỉnh Holm ở mức 5% cho ba so sánh, đồng thời không mất lợi ích khi khớp mức học mới. Báo riêng chiều ngược lại và mọi độ dài bước. Nếu chỉ thắng không bù, kết luận giới hạn ở khả năng hiệu chỉnh chung.

### 5.4. H2 — Tách vai trò của bộ chọn và bộ tối ưu

Chạy bốn biến thể từ cùng checkpoint đầu We-Math, cùng gradient tuyển chọn ban đầu, cơ sở $B$, hạn mức, lịch huấn luyện và quy tắc lấy mẫu. Sau khi policy thay đổi, mỗi biến thể sinh rollout on-policy riêng. **Full** giữ (11) và **BD** thay mỗi $\widehat F_k$ bằng $\operatorname{BD}(\widehat F_k)$.

| Bộ chọn | Bộ tối ưu BD | Bộ tối ưu Full |
|---|---|---|
| BD | A. Mốc tách hai nhánh | B. Chỉ bộ tối ưu dùng tương tác chéo |
| Full | C. Chỉ bộ chọn dùng tương tác chéo | D. Cả hai dùng tương tác chéo |

Tại bước tạo ticket, mỗi bộ chọn tính $U$ bằng bộ nhớ của chính nó. Sau khi chọn, bộ tối ưu giải lại (17) với bộ nhớ của nó, kể cả ở bước đầu. Trong hai ô hỗn hợp, đó là can thiệp có chủ đích. Với nhiều điểm neo, phải tích lũy đồng thời

$$
C_t^{\rm BD}=\sum_{k<t}w_k\operatorname{BD}(\widehat F_k),\qquad
h_t^{\rm BD}=\sum_{k<t}w_k\operatorname{BD}(\widehat F_k)z_k .
\tag{25}
$$

Dùng $h_t$ của Full cùng $C_t^{\rm BD}$ sẽ đổi tâm ràng buộc và có thể tạo gradient giả ngay tại một điểm neo duy nhất. Áp dụng cùng quy tắc cho biến thể đường chéo và mọi phân hoạch khác. Mỗi nhánh thí nghiệm dùng các điểm neo của chính lịch sử huấn luyện đó. Phân tích chuyển tiếp từ checkpoint chung được báo riêng để loại ảnh hưởng của lịch sử khác nhau.

So sánh **D với B** là phép kiểm định chính cho tuyển chọn. So sánh D với C đánh giá giá trị của bộ tối ưu trên cùng cách chọn. Hiệu $(D-B)-(C-A)$ trên điểm giữ lại đo tương tác giữa hai quyết định. Bổ sung đối chứng đường chéo, ViT-only, LLM-only, ngẫu nhiên khớp số nhóm từng tầng, chia ngẫu nhiên hai khối cùng kích thước và Full với $K=d$. Gắn nhãn khác ngân sách cho $K=d$. Nếu tìm kiếm dừng sớm, báo cả số nhóm thực dùng và chạy đối chứng cùng số nhóm. Cùng $\varepsilon_t$ nhưng metric khác nhau có thể cho KL thực tế khác nhau, nên mọi kết luận cuối dựa trên số đo chung bên ngoài solver.

**Can thiệp vào nhóm có gradient nhỏ.** Trên các batch mới độc lập với batch tuyển chọn, đo trung bình và sai số chuẩn gradient theo nhóm. Trong phân tích chính, một nhóm được xếp là có tín hiệu trực tiếp nhỏ nếu $|\bar g_j|+1.96\,{\rm SE}(\bar g_j)$ không vượt phân vị 25% của $|\bar g|$ trong cùng nhánh. Đây là tiêu chí vận hành để tránh gắn nhãn nhầm do gradient quá nhiễu. Định lượng thành phần bù qua (20). Trong các nhóm đạt tiêu chí, thay nửa có độ lớn thành phần bù cao nhất bằng các nhóm chưa chọn, khớp nhánh, tầng, độ nhạy $C_{jj}$ và mức gradient mới. Ghép với nhóm gần nhất theo các đại lượng trên trong cùng tầng, không dùng lại nhóm đã ghép. Các batch dùng để đo gradient phụ lấy từ dữ liệu task hiện tại và được tính vào chi phí chẩn đoán. Giải lại bước và chạy lại từ cùng điểm xuất phát. Báo số nhóm thay được, kể cả trường hợp bằng 0. Dùng thêm đối chứng thay cùng số nhóm gradient nhỏ có thành phần bù thấp.

Nếu D thắng B nhưng thay nhóm không ảnh hưởng, có bằng chứng cho bộ chọn khai thác độ cong, song chưa đủ để kết luận nhóm có gradient nhỏ là nguyên nhân. Nếu D hòa B nhưng B thắng A, đóng góp thực nghiệm chủ yếu nằm ở bộ tối ưu.

### 5.5. H3 — Từ KL tới bảo toàn câu trả lời

Chạy lần lượt chuỗi cô lập, chuỗi MedBookVQA → Navigation → We-Math2.0 và cuối cùng đủ năm task với Puzzle và FinMME. Ở đầu We-Math trong chuỗi ba task, $r=w_1\widehat F_1(z_2-z_1)$ có thể khác 0. Đây là phép thử trực tiếp cho cơ chế nhiều điểm neo. Đối chiếu thêm GSPO, CPO, RaPO và RAPO theo cấu hình tham chiếu, ghi rõ trường hợp phải chuyển thuật toán từ benchmark hoặc backbone khác. Đối chứng cơ chế chính vẫn là bốn ô cùng không gian cập nhật.

**Chỉ số hành vi.** Khi đánh giá chính, dùng giải mã tham lam, repetition penalty 1,05 và tối đa 2.048 token theo giao thức MRCL. Navigation yêu cầu khớp toàn bộ đường đi. Với hai phân phối $(0.501,0.499)$ và $(0.499,0.501)$, KL chỉ khoảng $8\cdot10^{-6}$ nat nhưng argmax đổi. Do đó ghi thêm tỷ lệ đổi hướng đầu tiên, vị trí sai đầu tiên, lỗi định dạng, khoảng cách logit giữa hai lựa chọn dẫn đầu ở token quyết định và điểm tách theo đường đi 2–10 bước so với 11–15 bước. Nhóm 11–15 bước chỉ có trong test MRCL.

Để kiểm tra lợi ích đến từ hiểu ảnh hay ổn định lời dẫn, tách KL phần giải thích, token chỉ hướng và đáp án. Trên một tập chẩn đoán riêng, thay ảnh bằng bản đồ hợp lệ có cùng định dạng nhưng khác đường đi, giữ nguyên phần câu hỏi và prefix trước quyết định cần đo. Kiểm tra khả năng đổi đáp án đúng theo ảnh mới. Không mặc định token entropy cao phụ thuộc ảnh, vì các token nhạy thị giác cũng có thể có entropy thấp như [Jin và cộng sự](https://arxiv.org/abs/2606.03937) đã quan sát.

**Chỉ số học liên tục.** Gọi $A_{t,k}$ là điểm phần trăm trên task $k$ sau khi học task $t$, $A_{0,k}$ là điểm mô hình gốc. Đo mức tiếp thu $P_t$, mức quên trung bình $F_t^{\rm avg}$ và điểm cuối chuỗi,

$$
P_t=A_{t,t}-A_{t-1,t},\qquad
F_t^{\rm avg}=\frac1{t-1}\sum_{k<t}(A_{k,k}-A_{t,k})\quad(t>1),\qquad
A_{\rm final}=\frac1T\sum_{k=1}^T A_{T,k}.
\tag{26}
$$

Báo cả ma trận $A_{t,k}$, mức quên xấu nhất và điểm tuyệt đối sau từng task để phát hiện phương án ít quên do học ban đầu kém. Điểm trước task mới chỉ do bộ đánh giá tính sau khi khóa các lần chạy. So sánh trên đường đánh đổi giữ kiến thức – tiếp thu, dùng các cấu hình đã đăng ký trước. Với chuyển tiếp chính, ưu tiên cặp kết quả có cùng điểm xuất phát và điểm We-Math chênh không quá 1 điểm phần trăm. Nếu không có cặp, chỉ nội suy trong miền chồng lấp và báo rõ. Khóa trước các cặp so sánh bằng điểm dev của task mới và chỉ dùng điểm test để báo kết quả. Không ngoại suy hay chọn checkpoint tốt nhất theo task cũ. Với toàn chuỗi, áp dụng cùng dung sai cho tiếp thu trung bình $T^{-1}\sum_t P_t$ và báo mức tiếp thu từng task để tránh che lấp suy giảm ở một task riêng.

**Độ bất định và tái lập.** Dùng 3 seed cho pilot và tối thiểu 5 seed ghép cặp cho so sánh xác nhận chính. Báo kết quả từng seed. Ước lượng khoảng tin cậy 95% bằng bootstrap ghép cặp theo seed và ảnh gốc, lấy mẫu lại cả batch tạo hướng khi phân tích H1. Không coi các token trên cùng ảnh là quan sát độc lập.

- **H2** được ủng hộ nếu D giữ được điểm Navigation sau We-Math cao hơn B và mức mất điểm khi thay nhóm đối ứng lớn hơn khi thay nhóm có thành phần bù thấp.
- **H3** được ủng hộ nếu D giảm $F_T^{\rm avg}$ so với A ở cùng mức tiếp thu và $A_{\rm final}$ không giảm quá 1 điểm phần trăm. So sánh với CPO được báo riêng để xác định giá trị thực tiễn của phương pháp so với baseline ngoài không gian $B$.

Chỉ kết luận tích cực khi khoảng tin cậy của các hiệu số nằm về phía thỏa tiêu chí. Kết quả thiếu độ chính xác thống kê được ghi là chưa kết luận được.

Đối với CPO 4B, dùng tỷ lệ mask 2,5% mỗi tensor và hệ số phạt 100 theo bài v4. Kiểm tra log vì script 4B trong bản mã hiện có đặt 10% và launcher có thể nạp mask còn lại trong thư mục dùng chung. Tách thư mục mỗi baseline, lưu cấu hình thực thi, seed, hash dữ liệu và phiên bản thư viện. Báo hai chế độ so sánh theo số rollout RL và theo GPU-giờ, tính cả thu Fisher, tuyển chọn và giải hệ.

## 6. Kết quả có thể rút ra và giới hạn

| Quan sát | Phạm vi kết luận và quyết định nghiên cứu |
|---|---|
| Không gian $B$ không học được hoặc không xuất hiện quên | Dừng mở rộng thí nghiệm. Xác định lại năng lực biểu diễn hoặc chọn chuyển tiếp có mức quên đo được. |
| Chỉ giảm sai lệch trên mẫu ước lượng Fisher | Kiểm tra số ảnh độc lập, phổ Fisher và hệ số co trước khi tăng quy mô. |
| Bù liên nhánh ngang bù cùng nhánh hoặc phân hoạch ngẫu nhiên | Chuyển trọng tâm sang lựa chọn tập con theo độ cong tổng quát. |
| KL giảm nhưng exact match không cải thiện | Giới hạn kết luận ở ổn định phân phối. Kiểm tra riêng các quyết định nhạy với ảnh và khoảng cách logit. |
| Bộ tối ưu Full có lợi, bộ chọn Full không cho lợi ích tăng thêm | Đơn giản hóa thuật toán, bỏ tuyên bố cần tuyển nhóm đối ứng. |
| H1–H3 đều được ủng hộ ở cùng mức tiếp thu và chi phí phù hợp | Có cơ sở cho kết luận rằng chủ động dành ngân sách cho các hướng bù liên nhánh giúp bảo toàn suy luận trong phạm vi mô hình và chuỗi đã kiểm tra. |

Bộ nhớ có kích thước cố định theo số task nhưng tăng bậc hai theo $d$. Cơ sở cố định giới hạn các kỹ năng có thể học. Một hệ số co toàn khối có thể che lấp vài tương tác hữu ích hiếm gặp. Chặn tích lũy (14) có thể lỏng dần theo chiều dài chuỗi, và tỷ lệ gradient nhỏ ở đầu task có thể thay đổi trong quá trình học. Phép đo trên một họ mô hình chưa đủ để khái quát sang mọi kiến trúc. Nếu thí nghiệm chính thành công, bước xác nhận tiếp theo là lặp lại trên một quy mô Qwen3-VL khác và một thứ tự task khác, với tiêu chí đánh giá giữ nguyên.

**Tiêu chuẩn thành công của nghiên cứu** là xác định được khi nào sai lệch do học một kỹ năng mới có thể được nhánh kia bù trên ảnh chưa thấy, và liệu việc chủ động chọn các hướng đó có giữ được nhiều câu trả lời đúng hơn so với dành cùng ngân sách cho các hướng trực tiếp học task mới.
