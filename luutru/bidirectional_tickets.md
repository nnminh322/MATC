# Chọn cặp ticket Vision–Text khi giá trị của mỗi nhóm phụ thuộc nhánh còn lại

*Ghi chú phương pháp sau [phản biện V5](/Users/nnminh322/Desktop/personal/Continual/vlm/review_proposal_v5.md) · 16/12/2026. Các kết quả số là kiểm tra giải tích trên mô hình nhỏ. Chưa có kết quả huấn luyện VLM.*

## 1. Câu hỏi cần thay đổi

Nếu Text chưa đọc một hướng đặc trưng, một nhóm ViT có thể nhận gradient bằng 0. Ngược lại, khi ViT chưa đưa ra một tín hiệu hữu ích, một nhóm Text có thể chưa nhận được gradient để học cách đọc tín hiệu ấy. Ở cả hai chiều, giá trị của việc mở nhóm $j$ phụ thuộc vào **những nhóm khác đang được phép học cùng nó**.

V4 cho đầu dò tự học cách đọc. V5 cho LLM thật học trước rồi ngoại suy khi ViT còn cố định. Ở đây, đơn vị ra quyết định là **một cặp mask được huấn luyện chung từ cùng checkpoint**. Một bước thử ngắn giúp tìm các nhóm có thể bị bỏ sót. Quyết định cuối dựa trên tác động của việc thay nhóm trong chính quá trình học.

| Vấn đề | Lựa chọn thiết kế |
|---|---|
| Thông tin chỉ có ích sau khi nhánh kia thay đổi | Đo gradient của các nhóm chưa mở sau một bước thử ở nhánh đối diện, làm theo cả hai chiều |
| Một nhóm hữu ích với đối tác này có thể vô dụng với đối tác khác | Giữ cặp nhóm và bối cảnh đã tạo ra tín hiệu khi đề xuất ticket |
| Mở ViT làm thay đổi quỹ đạo học Text và ngược lại | Học lại từng cặp trên bản sao có rollout riêng, cho phép cả hai nhánh thay đổi |
| Ngân sách thưa có chi phí cơ hội | So với thay thế cùng chi phí ở từng nhánh, gồm cả lựa chọn dồn ngân sách sang một nhánh |
| Không thể thử mọi cặp trong VLM lớn | Dùng một lần lan truyền ngược để chấm nhiều nhóm nhận tín hiệu, luân phiên nhóm tạo tín hiệu và giữ một phần thử ngẫu nhiên |

## 2. Mục tiêu và phép can thiệp quyết định

Gọi $J(\theta)$ là reward kỳ vọng của VLM sinh tự do trên prompt mới của task hiện tại. Gọi $\mathcal A_H$ là $H$ bước optimizer thật, gồm lấy mẫu lại từ policy, clipping, trạng thái optimizer và cơ chế bảo vệ kiến thức cũ. Với checkpoint và trạng thái optimizer ban đầu cố định, định nghĩa

$$
U_H(V,L)=\mathbb E_\xi J\big(\mathcal A_H(\theta_0,V,L;\xi)\big),
\qquad c(V)+c(L)\le K .
\tag{1}
$$

$V,L$ là hai tập nhóm được phép cập nhật. $c$ đếm số trọng số hoặc chi phí đã chốt trước. $\xi$ bao gồm ngẫu nhiên trong huấn luyện. Muốn đo tác dụng của một nhóm, phải giữ bối cảnh các nhóm còn lại và quy tắc phân bổ ngân sách rõ ràng.

### Bốn lần học từ đầu đoạn

Giữ lõi chung $B=(B_V,B_L)$. Xét hai phương án cùng chi phí cho một vị trí Vision là $v_0,v_1$ và hai phương án cùng chi phí cho một vị trí Text là $l_0,l_1$. Mỗi ô dưới đây là **một quá trình huấn luyện độc lập từ cùng điểm xuất phát**. Có thể ghép seed và lịch prompt, nhưng mỗi policy phải sinh rollout đúng với trọng số hiện tại của nó.

| | Text $l_0$ | Text $l_1$ |
|---|---:|---:|
| Vision $v_0$ | $U_{00}$ | $U_{01}$ |
| Vision $v_1$ | $U_{10}$ | $U_{11}$ |

Trong đó $U_{ab}=U_H(B_V\cup\{v_a\},B_L\cup\{l_b\})$. Giá trị thay nhóm Vision khi dùng $l_1$ là $U_{11}-U_{01}$. Giá trị thay nhóm Text khi dùng $v_1$ là $U_{11}-U_{10}$. Tương tác giữa hai thay thế là

$$
I_H=U_{11}-U_{10}-U_{01}+U_{00}.
\tag{2}
$$

Nếu $U_{10}\le U_{00}$, $U_{01}\le U_{00}$ nhưng $U_{11}>U_{00}$, một phương pháp chỉ chịu thay từng nhánh khi thấy cải thiện ngay sẽ bỏ lỡ cặp thắng. Điều kiện $I_H>0$ riêng lẻ chưa đủ chọn cặp. Chọn theo reward tuyệt đối và kiểm tra hai chênh lệch có điều kiện. Khi muốn đo đóng góp so với đóng băng, có thể thay phương án 0 bằng nhóm rỗng, nhưng cần báo riêng vì chi phí thay đổi.

Cách đo này dựa trên nguyên lý [thiết kế thí nghiệm nhân tố](https://academic.oup.com/jrsssb/article/77/4/727/7040593). Đổi chéo trọng số sau huấn luyện chỉ đo khả năng tương thích của các trọng số đã học. Để ước lượng (2), phải thay **quyền được học** ngay từ đầu đoạn. Bản thân $I_H$ đối xứng nên cần phép thử có thứ tự thời gian ở §4 để biết chiều nào tạo ra tác động.

## 3. Tại sao nhóm có gradient bằng 0 vẫn có thể đáng mở?

### 3.1. Mệnh đề cho nhóm ban đầu không có tín hiệu

Xét một tập đang học $S$ và một nhóm $j$ chưa mở. Để phân tích riêng một chiều, có thể cho $S$ thuộc Vision và $j$ thuộc Text, rồi đổi vai. Các trọng số khác cố định. Giả sử $J$ trơn bậc ba với đạo hàm bị chặn cục bộ, dùng gradient ascent đồng thời trên reward kỳ vọng, bước $\eta$, ma trận tiền điều kiện cố định, đối xứng xác định dương và tách khối $P_S,P_j$. Đặt tọa độ ban đầu là 0, ký hiệu

$$
p_S=\nabla_S J(0),\qquad p_j=\nabla_j J(0)=0,\qquad
c_{j\leftarrow S}=\nabla^2_{jS}J(0)\,P_Sp_S .
$$

Sau một bước chỉ cập nhật $S$, nhóm $j$ nhận được gradient

$$
\nabla_jJ(\eta P_Sp_S,0)=\eta c_{j\leftarrow S}+O(\eta^2).
\tag{3}
$$

**Mệnh đề.** Với $H$ cố định khi $\eta\to0$, lợi ích sau $H$ bước học đồng thời khi thêm $j$ vào $S$ thỏa

$$
\boxed{
J(\theta_H^{S\cup j})-J(\theta_H^S)
=\frac{H(H-1)(2H-1)}{3}\,
\eta^3\,c_{j\leftarrow S}^{\top}P_jc_{j\leftarrow S}
+O_H(\eta^4).
}
\tag{4}
$$

Nếu $c_{j\leftarrow S}\ne0$ và $H\ge2$, lợi ích dương với bước đủ nhỏ. Sau đúng một bước, lợi ích bằng 0. Hệ số lần lượt bằng 2, 10, 60 cho $H=2,3,5$. Giá trị này so với **chưa mở thêm nhóm**. Chưa thể kết luận $j$ tốt hơn một nhóm khác cùng giá.

*Chứng minh.* Viết $x_k,y_k$ cho hai khối $S,j$ khi học chung, $\bar x_k$ cho quỹ đạo chỉ học $S$, $c=c_{j\leftarrow S}$ và $K_{Sj}=\nabla^2_{Sj}J(0)$. Với $k\le H$,

$$
\begin{aligned}
x_k &= k\eta P_S p_S+O_H(\eta^2),\\
y_k &= \binom{k}{2}\eta^2P_jc+O_H(\eta^3),\\
x_k-\bar x_k &= \binom{k}{3}\eta^3P_SK_{Sj}P_jc+O_H(\eta^4).
\end{aligned}
$$

Dòng hai thu được bằng cách cộng các bước $\eta P_j(k\eta c+O_H(\eta^2))$. Dòng ba thu được bằng cách trừ hai truy hồi của $S$ và cộng tác động $\eta P_SK_{Sj}y_k$ tới bậc ba. Khai triển $J$ tại $(\bar x_H,0)$, ta có $\nabla_jJ(\bar x_H,0)=H\eta c+O_H(\eta^2)$ và $\nabla_SJ(\bar x_H,0)=p_S+O_H(\eta)$. Dùng tính đối xứng của Hessian. Lợi ích do nhóm $j$ dịch chuyển có hệ số $H\binom H2$, lợi ích do $j$ tác động ngược lên $S$ có hệ số $\binom H3$. Tổng hai hệ số cho (4).

### 3.2. Hệ quả đối với cách chọn ticket

- **Tại sao rollout đầu task bỏ sót?** Khi $p_j=0$, ngay cả hạng chéo vô hướng $p_j^\top\nabla^2_{jS}J\,p_S$ cũng bằng 0. Vector $c_{j\leftarrow S}$ vẫn có thể khác 0. Nếu đo giá trị cập nhật chỉ tới bậc hai, ta có thể bỏ qua đúng hiệu ứng cần tìm.
- **Tại sao cần cả hai chiều?** Với $S=V,j\in L$, (3) đo Vision làm phát sinh gradient Text. Với $S=L,j\in V$, nó đo chiều ngược lại. Hai khối Hessian là chuyển vị của nhau nhưng nhân với hai hướng cập nhật khác nhau nên hai độ lớn không buộc bằng nhau.
- **Tại sao cần giữ bối cảnh?** Nếu lõi $B$ đã hoạt động, việc thêm $i$ làm $c_{j\leftarrow B}$ đổi thành $c_{j\leftarrow B}+c_{j\leftarrow i}$ khi tiền điều kiện tách nhóm. Hai vector có thể triệt tiêu. Xếp hạng độc lập rồi ghép hai danh sách dễ phá hỏng hiệu ứng đã tìm thấy.
- **Giới hạn.** Khi $p_j$ nhỏ nhưng khác 0, xuất hiện các hạng có dấu phụ thuộc góc giữa gradient sẵn có và gradient phát sinh. Không thay một gradient ước lượng nhiễu bằng 0 để viện dẫn (4). Không áp dụng hệ số trên cho Adam, GSPO nhiều epoch hay $H$ tăng theo $1/\eta$. Tín hiệu bậc ba còn có thể nhỏ hơn nhiều so với nhiễu lấy mẫu.

### 3.3. Khi gradient ban đầu nhỏ, liệu có thể mở nhầm nhóm?

Có. Xét chế độ $p_j=\eta b$ với $b$ bị chặn khi $\eta$ giảm và các điều kiện trơn đồng đều. Ký hiệu $\langle u,v\rangle_j=u^\top P_jv$. Đặt $c=c_{j\leftarrow S}$. Cùng khai triển cho

$$
\begin{aligned}
J(\theta_H^{S\cup j})-J(\theta_H^S)
=\eta^3\big[&H\langle b,b\rangle_j
+H(2H-1)\langle b,c\rangle_j\\
&+\tfrac{H(H-1)(2H-1)}3\langle c,c\rangle_j\big]+O_H(\eta^4).
\end{aligned}
$$

Cụ thể, $y_k$ có thêm $k\eta^2P_j b$, $x_k-\bar x_k$ có thêm $\binom{k}{2}\eta^3P_SK_{Sj}P_jb$, còn $\nabla_jJ(\bar x_H,0)=\eta(b+Hc)+O_H(\eta^2)$. Thế ba hạng này vào chứng minh trên cho công thức. Hạng chéo có thể âm.

Ví dụ, cho $J=0{,}5+x-0{,}4\eta y+xy$ gần gốc, $P_S=P_j=1$ và $H=2$. Gradient theo $y$ đổi từ $-0{,}4\eta$ sang $+0{,}6\eta$ sau bước đầu. Độ lớn tăng nhưng mở cả hai ngay từ đầu làm reward thấp hơn chỉ mở $x$ một lượng $0{,}08\eta^3+0{,}08\eta^5$. Điều này cũng cho thấy vì sao cần thử lại từ checkpoint gốc khi một nhóm được phát hiện bằng cách mở trễ.

## 4. Phép thử khả thi với optimizer thật

Không cần dựng Hessian. Dùng một checkpoint tạm và hai bước thử. Ký hiệu $S$ gồm lõi và nhóm đang được kiểm tra vai trò tạo tín hiệu.

1. Tại $\theta_0$, cập nhật các nhóm $S$ một bước bằng optimizer thật, thu $\theta_1^S$. Các nhóm ứng viên $j$ chưa được cập nhật.
2. Sinh rollout mới tại $\theta_1^S$. Lấy bước thứ hai $d_S$ của nhóm chung và đồng thời tính bước dự kiến $u_j$ cho **mọi nhóm đang xét ở nhánh kia** trong cùng lần lan truyền ngược. Tính cả trạng thái optimizer, dấu và giới hạn dịch chuyển. Chưa áp dụng $u_j$.
3. Đặt $\bar\theta_2=\theta_1^S+d_S$. Trên prompt độc lập, ước lượng điểm

$$
Q_{j\mid S}=\langle \nabla_jJ(\bar\theta_2),u_j\rangle .
\tag{5}
$$

Chấm tại $\bar\theta_2$ vì khi $j$ cập nhật, nhóm chung cũng vừa thực hiện bước thứ hai. Nếu gradient theo $j$ có hằng số Lipschitz $L_j$ trên đoạn thử,

$$
\left|J(\bar\theta_2+u_j)-J(\bar\theta_2)-Q_{j\mid S}\right|
\le \tfrac12 L_j\|u_j\|^2 .
\tag{6}
$$

Đây là cận cho **bước optimizer thực đã đề xuất**, có điều kiện theo hai batch huấn luyện. Nếu $j$ mở ngay từ đầu vẫn có bước đầu bằng 0, trạng thái optimizer của $j$ được xử lý nhất quán và việc mở $j$ không đổi bước chung, đây chính là so sánh sau hai bước đồng thời. Ở thiết lập của (4), $Q_{j\mid S}=2\eta^3 c^\top P_j c+O(\eta^4)$ và $\|u_j\|=O(\eta^2)$. Đó là lý do chọn phép đo này.

Nếu $j$ có bước đầu khác 0 hoặc moment cũ, phép thử đo việc mở trễ một bước. Dùng nó để **đề cử** rồi reset và thử cả hai nhánh ngay từ đầu như §2. Nếu clipping theo toàn mask làm đổi bước chung, dùng hệ số chung ở bước sàng lọc và khôi phục quy tắc thật khi xác nhận.

[GSPO](https://arxiv.org/html/2507.18071v2) có thể tạo bước học. Để chấm (5), dùng [policy gradient](https://proceedings.neurips.cc/paper_files/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html) trên rollout mới tại $\bar\theta_2$, với tổng log xác suất chuỗi, baseline từ các rollout khác của cùng prompt và phân phối lấy mẫu đúng với mục tiêu. Với điều kiện chính quy, $\hat Q$ không chệch cho $Q$ khi giữ $u_j$ cố định và dùng dữ liệu chấm độc lập. Gradient surrogate có clipping hoặc chuẩn hóa advantage không nghiễm nhiên là đạo hàm của reward kỳ vọng. Có thể thay phần chấm bằng đánh giá reward trực tiếp cho một số ít ứng viên.

## 5. Từ một cặp tới hàng nghìn nhóm

### 5.1. Ước lượng tác động của nhiều thay thế cùng lúc

Xét chiều Vision sang Text. Giữ cố định lõi và dành $b$ vị trí Vision để thử thay nhóm. Mỗi vị trí $i$ có hai lựa chọn rời nhau, cùng chi phí. Lấy vector dấu $a\in\{-1,1\}^b$ có các phần tử độc lập, đồng xác suất. Dấu ở vị trí $i$ chọn một trong hai nhóm. Hai cấu hình $a$ và $-a$ có cùng chi phí. Tính (5) ở cả hai cấu hình cho tất cả nhóm Text ứng viên.

Gọi $Y_j(a)$ là kỳ vọng của điểm sàng lọc theo ngẫu nhiên thử, giữ nguyên checkpoint và danh sách lựa chọn. Có đẳng thức

$$
\mathbb E_a\big[a_i\{Y_j(a)-Y_j(-a)\}\big]
=
\mathbb E[Y_j(a)\mid a_i=+1]-
\mathbb E[Y_j(a)\mid a_i=-1].
\tag{7}
$$

*Chứng minh.* $-a$ cùng phân phối với $a$, nên vế trái bằng $2\mathbb E[a_iY_j(a)]$. Tách theo hai giá trị của $a_i$ cho vế phải.

Lấy trung bình trên các lần bốc thăm để ước lượng (7). Một cặp thử cho đóng góp tới mọi cặp vị trí Vision và nhóm Text, không phải học thử riêng từng cặp. Có thể thay $Y_j$ bằng hiệu điểm giữa hai phương án Text cùng chi phí. Lặp lại theo chiều Text sang Vision, hoán đổi vai trò hai nhánh. Với $m$ lượt bốc thăm mỗi chiều có $4m$ lần chạy quy trình ngắn ở §4, chưa kể xác nhận. Mỗi lần cần hai bước train và một lượt chấm gradient. Cần báo cả chi phí rollout, sao chép trạng thái và bộ nhớ lưu điểm.

Đẳng thức (7) không đòi hỏi quan hệ tuyến tính. Nó cho tác động **trung bình theo các nhóm đi kèm** trên điểm sàng lọc. Những tương tác chỉ xuất hiện trong một cấu hình hiếm có thể bị triệt tiêu. Khi đó cần thu hẹp phạm vi thay thế, luân phiên lõi, đo lại các cặp đáng chú ý và giữ nhánh thăm dò ngẫu nhiên. Không có bảo đảm rằng một số ít phép thử sẽ tìm mọi cặp giữa hàng nghìn nhóm.

### 5.2. Quy trình chọn mask

1. **Khởi tạo.** Chia MLP thành nhóm theo số trọng số gần nhau. Dùng bộ chọn rollout hiện tại tạo mask gốc. Dành một phần vị trí ở cả hai nhánh cho các nhóm ngoài mask, lấy mẫu phân tầng theo tầng và chi phí, bao gồm nhóm có điểm ban đầu gần 0. Mỗi vòng quay lại cùng checkpoint trước khi so sánh.
2. **Sinh ứng viên.** Với chiều Vision sang Text, ưu tiên các nhóm Text có $Q_{j\mid S}$ dương và tốt hơn khi dùng một phương án Vision cụ thể. Giữ lại chính phương án Vision đó. Lặp ở chiều ngược lại. Thử các nhóm có lợi ích tuyệt đối cao và các nhóm có mức tăng có điều kiện cao. Không lấy tích hoặc yêu cầu điểm hai chiều đều lớn. Khi $p_j=0$, tín hiệu từ $j$ sang đối tác có thể bằng 0 trong khi chiều từ đối tác sang $j$ rất mạnh.
3. **Kiểm tra thay thế.** Với mỗi cặp đề xuất thay hai nhóm gốc, chạy đủ bốn cấu hình ở §2 trên bản sao trong cùng $H$ bước. Dùng optimizer, chi phí, prompt và quy tắc bảo vệ giống nhau. Các thay đổi phải thực hiện được khi cả hai mask được mở ngay từ đầu. Nếu cần thay nhiều cặp, kiểm tra lại mask ghép cuối cùng vì lợi ích từng cặp không nhất thiết cộng được.
4. **Xác nhận.** Khóa checkpoint ứng viên trước khi mở phần đánh giá độc lập của train hiện tại. Chọn checkpoint sinh tự do tốt nhất, giữ nguyên cả trạng thái optimizer để tiếp tục. Luôn giữ ứng viên từ rollout thuần. So riêng với chỉ cập nhật Text, chỉ cập nhật Vision và cho phép dùng cùng số trọng số theo tỷ lệ khác. Đánh giá lại sau một đoạn học nếu ngân sách cho phép, không dùng lại tập xác nhận cũ cho quyết định thích nghi mới.
5. **Học liên tục.** Giữ cùng giới hạn dịch chuyển theo thống kê cũ của V5 cho mọi ứng viên. Tính $d_S,u_j$ sau khi áp giới hạn. Không giữ ảnh cũ hay rollout cũ. Báo mức quên của task cũ ở cùng mức học mới bằng bộ đánh giá độc lập. Reward task hiện tại không bảo đảm bảo toàn tri thức cũ.

### 5.3. Bảo đảm có thể đưa ra một cách trung thực

Xét một thư viện mask khả thi và danh sách $M$ ứng viên đã chốt trước xác nhận. Gọi $S^*$ là mask tốt nhất trong thư viện theo $U_H$, $S_M^*$ tốt nhất trong danh sách theo $U_H$, $\hat S$ là lựa chọn thực tế. Nếu ước lượng mỗi $U_H$ bằng trung bình của $n$ lần lặp độc lập gồm cả huấn luyện và đánh giá, reward trong $[0,1]$, sai số theo xác suất ít nhất $1-\delta$ thỏa

$$
U_H(S^*)-U_H(\hat S)
\le
\underbrace{U_H(S^*)-U_H(S_M^*)}_{\text{bỏ sót ứng viên}}
+2\sqrt{\frac{\log(2M/\delta)}{2n}} .
\tag{8}
$$

Điều kiện là những lần lặp này độc lập với bước sinh ứng viên. Được phép ghép seed giữa các mask trong cùng lần lặp. Áp dụng Hoeffding hai phía và chặn hợp trên $M$ ứng viên cho hạng cuối. Nếu chỉ học một lần mỗi mask rồi chấm trên $n$ cụm ảnh độc lập, cận chỉ áp dụng cho các checkpoint đã huấn luyện, không cho kỳ vọng qua seed huấn luyện. Hạng bỏ sót không biến mất dù tập xác nhận lớn đến đâu. Ước lượng nó trên một thư viện nhỏ có thể thử hết, gồm cả nhóm bị loại, trước khi mở rộng quy mô.

## 6. Ví dụ có thể kiểm tra bằng tay

Cho ảnh có $X=\pm1$ đồng xác suất, đáp án $X$. ViT trả về $X(1,a,d)$. Nhánh Text có hai tọa độ $x,z$. Xác suất đáp án đúng trong miền thử là

$$
J(a,d,x,z)=0{,}5+0{,}04x+0{,}092d+\gamma xa+\lambda dz .
$$

Ban đầu tất cả tham số bằng 0. Theo thứ tự $(a,d,x,z)$, gradient là $(0,0{,}092,0{,}04,0)$, giống nhau ở cả ba trường hợp. Ngân sách cho một nhóm Vision và một nhóm Text. Cập nhật đồng thời hai bước theo dấu gradient, bước 0,05 cho Vision, 0,25 cho Text. Khi gradient bằng 0 thì giữ nguyên. Bảng ghi mức tăng xác suất trả lời đúng.

| $(\gamma,\lambda)$ | A và x | A và z | D và x | D và z | Cặp tốt nhất |
|---|---:|---:|---:|---:|---|
| $(0{,}08;0{,}4)$ | 0,0220 | 0 | **0,0292** | 0,0192 | D và x |
| $(0{,}50;0{,}4)$ | **0,0325** | 0 | 0,0292 | 0,0192 | A và x |
| $(0{,}08;1{,}0)$ | 0,0220 | 0 | 0,0292 | **0,0342** | D và z |

Trong hàng hai, $x$ chuyển từ 0 tới 0,25 sau bước đầu, làm $\partial_a J$ chuyển từ 0 tới 0,125. Trong hàng ba, $d$ chuyển tới 0,05, làm $\partial_z J$ tăng từ 0 tới 0,05. Cả hai đều cần bước học thứ hai để tận dụng tín hiệu. Trong hàng đầu, cả hai hướng kích hoạt đều tồn tại nhưng cặp ban đầu vẫn tốt nhất. Đó là lý do phải so chi phí cơ hội.

Trong phản ví dụ phản hồi của V5 với $x$ là phần lõi, điểm $Q_{z\mid x,D}$ ở (5) bằng $0{,}0100$, chính xác bằng phần tăng thêm do cho phép $z$ học trong mô hình tuyến tính theo $z$. Nếu D không được thử làm nhóm tạo tín hiệu thì vẫn bỏ lỡ hiệu ứng này. Đối với ví dụ phép xoay của V4, sử dụng reward thật đo được lợi ích khoảng 0,02494 của bước xoay 0,1 dù khả năng giải mã của đầu dò không đổi.

Có thể chạy [check_bidirectional_tickets.py](/Users/nnminh322/Desktop/personal/Continual/vlm/check_bidirectional_tickets.py) cùng [check_review_v5.py](/Users/nnminh322/Desktop/personal/Continual/vlm/check_review_v5.py) trong thư mục này. Script kiểm tra ba bài toán trên, trường hợp cả hai phía đứng yên, các ví dụ V4/V5, hệ số (4) bằng số hữu tỷ trên mô hình song tuyến tính và đồng nhất thức (7). Đây là kiểm tra cơ chế, không đo hiệu quả thực tế của việc sàng lọc hàng nghìn nhóm.

## 7. Giới hạn và thí nghiệm quyết định

**Điểm mù hai chiều khác với hai nhánh đều đứng yên.** Trong $J=0{,}5+\lambda dz$ tại $d=z=0$, cả hai gradient đều bằng 0, dù đạo hàm hỗn hợp khác 0. Một optimizer chỉ dùng gradient chính xác với trạng thái ban đầu bằng 0 sẽ không di chuyển dù mở đúng cặp. Khi đó cần thay đổi cơ chế học, chẳng hạn cho phép khởi động bằng nhiễu nhỏ có kiểm soát rồi giữ bước đó khi xác nhận. Phải so cùng cơ chế khởi động cho mọi đối chứng. Nếu bỏ bước thăm dò rồi reset về đúng điểm dừng, mask không tự giải quyết được vấn đề.

**Tính tổng quát.** Dùng cùng quy tắc cho mọi task có ảnh, câu hỏi, VLM khả vi và verifier. Không cần nhãn vùng ảnh, thuộc tính, lời giải trung gian hay luật xử lý đáp án bổ sung. Cần kiểm tra chuyển giao trên họ task giữ lại, đổi thứ tự task và backbone khác. Tính tổng quát của giao thức không bảo đảm mọi task đều hưởng lợi.

**Tính mới và phản chứng.** [GraSP](https://arxiv.org/abs/2002.07376) đã xét bảo toàn dòng gradient khi pruning và [RigL](https://proceedings.mlr.press/v119/evci20a.html) đã cập nhật cấu trúc thưa theo gradient. [Multiple Ticket Hypothesis](https://arxiv.org/abs/2602.01599) làm cho mask ngẫu nhiên trở thành đối chứng quan trọng. Không nên tuyên bố độ mới chỉ vì dùng gradient sau cập nhật. Cần so các phương án dưới cùng số lần thử và GPU-giờ.

- Chọn riêng từng nhánh từ rollout đầu, hiệu chuẩn muộn, hiệu chuẩn lại sau một bước học chung và thăm dò cùng nhánh với chi phí tương đương.
- Đo từng chiều riêng, đo cả hai, rồi hoán vị đối tác trong cùng tầng và chi phí nhưng giữ nguyên tần suất chọn từng nhóm. Nếu hoán vị không làm giảm hiệu năng, chưa có bằng chứng cần chọn đúng cặp.
- Cho tìm kiếm ngẫu nhiên và lựa chọn theo gradient thông thường cùng số lần học thử thật. Đo khả năng giữ lại cặp tốt nhất trên thư viện nhỏ, mức tăng reward sau $H$ bước, mức học cuối task, độ quên và chi phí. Nếu chỉ thắng khi được thử nhiều hơn, chưa chứng minh giá trị của phép đo có điều kiện.
- Dùng đối chứng thay ảnh hoặc thay phần dịch chuyển token ảnh trên ảnh tương thích để kiểm tra tác dụng có phụ thuộc nội dung thị giác hay chỉ giúp sinh định dạng được thưởng. Phép đo này phục vụ phân tích, không dùng làm nhãn cho bộ chọn.

Câu hỏi khoa học nên giữ là liệu phản ứng gradient của một nhánh trước **can thiệp có kiểm soát lên nhánh kia** có giúp tìm được cặp tham số tốt hơn trong ngân sách thử hữu hạn. Việc hai nhánh có tương tác tự nó chưa chứng minh một bộ chọn có giá trị.
