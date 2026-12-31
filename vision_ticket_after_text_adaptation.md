# Chọn ticket Vision theo lợi ích xuất hiện sau khi Text thích nghi

*Ghi chú phương pháp tiếp nối [proposal V4](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v4.md) và [phản biện V4](/Users/nnminh322/Desktop/personal/Continual/vlm/review_proposal_v4.md). Các mệnh đề dưới đây là phân tích cho thiết lập nêu rõ trong từng phần. Chưa có kết quả thực nghiệm trên VLM.*

## 1. Thay đổi câu hỏi chọn ticket

Ở V4, đầu dò được tự học cách đọc mới cho từng thay đổi ViT. Chính sách thật chỉ có thể sử dụng những thay đổi mà giao diện và LLM hiện có, hoặc LLM sau khi học, khai thác được. Hai decoder đọc hai hướng khác nhau có thể cho cùng điểm đầu dò nhưng cần hai ticket ngược nhau. Vì thế, tôi đề xuất đưa **quá trình thích nghi của chính LLM** vào phép hiệu chuẩn.

> Giữ nguyên ViT, cho Text học một đoạn ngắn. Sau đó, tìm nhóm Vision mà một bước học thật có thể làm tăng reward nhiều hơn cả bước tốt nhất cùng độ lớn ở thời điểm ban đầu.

Cần tách hai quyết định. **Phát hiện** nhóm mới trở nên hữu ích là mục tiêu khoa học. **Chọn** mask cuối cùng cần tối đa hóa lợi ích học thật dưới cùng ngân sách, kể cả khi nhóm tốt nhất đã hữu ích từ đầu. Nếu gộp hai mục tiêu, thuật toán có thể ưu tiên một hiện tượng thú vị và hi sinh hiệu năng.

### Giao thức chính

- Khi bắt đầu task, cố định ViT, projector và mọi đường đưa token ảnh vào LLM. Gọi $v=0$ là tọa độ ViT tại checkpoint đầu task. Cố định mask Text cho phép so sánh.
- Lưu trạng thái Text $l_0$. Chạy $T$ bước cập nhật Text bằng RLVR trên train hiện tại, thu $l_T$. Dùng **chính đoạn huấn luyện này** làm phần đầu của lịch học và giữ $l_T$ khi tiếp tục. Đặt trước $T$ như một tỷ lệ chung của tổng số bước, không dựa vào tên task.
- Hiệu chuẩn Vision tại cả $l_0$ và $l_T$. Mọi nhóm ViT đều được xét tại $l_T$, kể cả nhóm có gradient bằng 0 ở $l_0$. Chỉ khóa mask Vision sau đoạn học Text.

Nếu cần chốt mask trước bước huấn luyện thật đầu tiên, chạy đoạn Text trên bản sao. Khi bỏ bản sao và học lại từ $l_0$, các kết luận bên dưới chỉ đúng cho trạng thái đã thử. Cần đo lại khả năng chuyển giao giữa các quỹ đạo. Tôi ưu tiên thiết kế giữ đoạn học thật vì nó tránh giả định phải dự báo chính xác một LLM chưa xuất hiện.

## 2. Vì sao cách đọc ảnh thay đổi có thể làm một ticket trở nên có ích?

Với $t\in\{0,T\}$, định nghĩa

$$
J_t(v)=\mathbb E_{I,Q}\mathbb E_{Y\sim\pi_{l_t}(\cdot\mid Z_v(I),Q)}
[r(I,Q,Y)] .
$$

$Z_v$ gồm mọi đầu ra thị giác đi tới decoder. Dùng cùng phân phối prompt và cùng verifier ở cả hai thời điểm. Dữ liệu đáp án, nếu cần cho verifier, được hiểu là một phần của mẫu. Không huấn luyện đầu dò dự đoán đáp án.

Gọi $D_g(I)=\partial Z_v(I)/\partial v_g|_{v=0}$ và $e_t(I,Q)$ là gradient của reward kỳ vọng có điều kiện theo token ảnh $Z$, tại $Z_0(I)$. Với các điều kiện khả vi cho phép đổi đạo hàm và kỳ vọng, quy tắc dây chuyền cho

$$
p_{T,g}-p_{0,g} =
\mathbb E_{I,Q}\left[D_g(I)^\top\big(e_T(I,Q)-e_0(I,Q)\big)\right],
\qquad p_{t,g}=\nabla_{v_g}J_t(0).
\tag{1}
$$

Đây là đẳng thức chính xác. ViT giữ nguyên nên $D_g(I)$ không đổi. Một nhóm có thể tạo ra kiểu thay đổi token ảnh mà reward ban đầu hầu như không nhạy với nó. Sau khi LLM thay đổi, cùng kiểu thay đổi token có thể đi đúng hướng làm tăng xác suất sinh câu trả lời được thưởng. Quan sát trên môi trường agent của [Zhang và cộng sự](https://arxiv.org/abs/2610.23983) tạo động lực để thử cơ chế này. Chưa có kết luận rằng nó xảy ra trên mọi task.

**Điều (1) chưa nói.** $e_t$ còn thay đổi khi xác suất sinh, độ tự tin hoặc lịch sử suy luận thay đổi. Chỉ thấy gradient tăng chưa chứng minh LLM đã hiểu một thuộc tính ảnh mới. Phép can thiệp ở §5 kiểm tra trực tiếp phần phụ thuộc ảnh.

## 3. Giá trị của một nhóm trước và sau thích nghi

### 3.1. So với bước tốt nhất có thể làm trước đó

Tại $l_T$, trên một batch train $A$, cho optimizer thật đề xuất một bước Vision $d_g$ cho mỗi nhóm, đã tính cả dấu, preconditioning và giới hạn bảo vệ nếu có. Chưa ghi bước này vào checkpoint. Đặt $r_g=\|d_g\|_2$ trong cùng hệ tọa độ chuẩn hóa ở cả hai thời điểm. Với mask $S$, $d_S$ ghép các bước trên $S$ và đặt phần còn lại bằng 0.

Đặt $\mathcal C_S=\{u:u_{-S}=0,\ \|u_g\|_2\le r_g\ \forall g\in S\}$. Định nghĩa

$$
A_t(u)=J_t(u)-J_t(0),\qquad
\Psi(S)=A_T(d_S)-\max_{u\in\mathcal C_S} A_0(u).
\tag{2}
$$

Vì $0,d_S\in\mathcal C_S$, nếu $\Psi(S)>0$ thì đồng thời

$$
A_T(d_S)>0,\qquad
A_T(d_S)>A_0(d_S).
$$

Vế thứ nhất đòi hỏi lợi ích tuyệt đối sau thích nghi. Vế thứ hai đòi hỏi cùng can thiệp Vision có giá trị cao hơn sau khi Text học. So với cực đại ban đầu còn loại được trường hợp ban đầu nhóm đã rất tốt nhưng optimizer lại thử sai dấu. Đây là một tiêu chí bảo thủ cho **phần lợi ích mới xuất hiện**. Để gọi một nhóm là điểm mù ban đầu, cần thêm bằng chứng lợi ích ban đầu nhỏ, theo một ngưỡng thực tiễn đăng ký trước. Một nhóm đang tốt và trở nên tốt hơn cũng có thể có $\Psi>0$.

### 3.2. Một điểm xếp hạng tính được đồng thời cho mọi nhóm

**Mệnh đề 1.** Giả sử các nhóm rời nhau, $d_g$ không phụ thuộc các nhóm khác được chọn và gradient của $J_t$ là $L_t$-Lipschitz trong vùng thử. Đặt

$$
q_g=\langle p_{T,g},d_g\rangle,\qquad
s_g=q_g-r_g\|p_{0,g}\|_2 .
\tag{3}
$$

Khi đó

$$
\left|\Psi(S)-\sum_{g\in S}s_g\right|
\le \frac{L_T+L_0}{2}\sum_{g\in S}r_g^2 .
\tag{4}
$$

*Chứng minh.* Từ tính trơn, $|A_t(u)-\langle p_t,u\rangle|\le L_t\|u\|^2/2$. Tại $T$ áp dụng cho bước thực $d_S$. Tại 0, sai lệch giữa cực đại phi tuyến và cực đại tuyến tính bị chặn bởi sai lệch lớn nhất trên $\mathcal C_S$. Cực đại tuyến tính bằng $\sum_{g\in S}r_g\|p_{0,g}\|$ do các nhóm rời nhau và mỗi nhóm có một quả cầu riêng. Cộng hai cận cho (4).

**Hệ quả.** Với nhóm cùng chi phí và tối đa $k$ nhóm, lấy $k$ điểm $s_g$ dương cao nhất, hoặc tất cả điểm dương nếu ít hơn. Nếu vế phải (4) không quá $\varepsilon$ trên mọi mask khả thi, mask tìm được kém cực đại $\Psi$ nhiều nhất $2\varepsilon$. Lý do là nó tối ưu chính xác tổng tuyến tính, với sai số tối đa $\varepsilon$ ở mỗi trong hai mask đem so. Nếu chi phí khác nhau, tối ưu tổng điểm dưới ràng buộc ngân sách là bài toán knapsack. Xếp theo tỷ số rồi lấy lần lượt không tự có bảo đảm này.

Nếu dùng gradient ước lượng với $\|\hat p_{t,g}-p_{t,g}\|\le b_{t,g}$ đồng thời, cộng thêm $\sum_{g\in S}r_g(b_{0,g}+b_{T,g})$ vào vế phải (4). Trong VLM lớn, các cận này có thể quá rộng. Thiếu ước lượng đáng tin của độ cong hoặc nhiễu thì chỉ coi $\hat s_g$ là tiêu chí xếp hạng. Không tuyên bố đã chứng nhận $\Psi>0$ bằng dấu của $\hat s_g$.

**Trường hợp dễ diễn giải.** Nếu bước đề xuất là $d_g=\eta p_{T,g}$, thì

$$
s_g=\eta\|p_{T,g}\|\big(\|p_{T,g}\|-\|p_{0,g}\|\big).
\tag{5}
$$

Khi $p_{0,g}=0$, điểm là $\eta\|p_{T,g}\|^2$. Khi cả hai bằng 0, không có bằng chứng bậc nhất để mở nhóm. Với GSPO và Adam, sử dụng (3). Thay bước thật bằng (5) có thể đổi thứ hạng.

### 3.3. Giới hạn của kết quả

Định lý áp dụng cho một bước Vision với Text cố định ở từng điểm đo. Nếu dùng clipping theo chuẩn toàn mask, tính trước một hệ số chung cố định cho mọi ứng viên hoặc tính lại bước từng mask khi xác nhận. Nếu các nhóm có ràng buộc chéo, công thức cực đại tuyến tính phải thay đổi. Với nhiều bước đồng thích nghi, không suy ra trực tiếp thứ hạng của reward cuối từ (4).

## 4. Ước lượng mà không cần nhãn thị giác riêng

**Tách dữ liệu.** Ngay khi vào task, chia train theo cụm ảnh gốc. Dùng một phần để học Text, một phần $A$ để tạo bước thử, một phần $B$ độc lập để xếp hạng và một phần $C$ chưa mở để xác nhận. Khi cần thử thêm vài bước RL, dùng train ngoài $B,C$. Không dùng tập test, dữ liệu hay rollout của task cũ. Dùng cùng ảnh và câu hỏi ở hai đầu của phép so sánh trong $B$, nhưng lấy mẫu câu trả lời đúng theo policy ở từng đầu.

**Phân biệt gradient dùng để học và gradient dùng để chấm.** Tạo $d_g$ trên $A$ bằng [GSPO](https://arxiv.org/html/2507.18071v2) và optimizer đang dùng. Trên $B$, ước lượng đạo hàm reward kỳ vọng bằng công thức [policy gradient](https://proceedings.neurips.cc/paper_files/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)

$$
\hat p_{t,g}=\frac1n\sum_{i=1}^n
(r_i-b_i)\nabla_{v_g}\log\pi_{l_t}(Y_i\mid Z_0(I_i),Q_i).
\tag{6}
$$

Với nhiều rollout độc lập cho mỗi prompt, có thể lấy $b_i$ bằng điểm trung bình các câu trả lời khác của cùng prompt, dừng gradient qua baseline. Lấy trung bình trong prompt rồi giữa các prompt. Để (6) không chệch, phải dùng xác suất của chính phân phối lấy mẫu, hỗ trợ ổn định khi lấy đạo hàm và baseline độc lập với đáp án lấy mẫu thứ $i$ khi đã biết prompt. Dùng tổng log xác suất của chuỗi. Chuẩn hóa theo độ dài, chuẩn hóa advantage trong nhóm hoặc clipping không mặc nhiên cho cùng đạo hàm. Nếu chỉ dùng surrogate GSPO ở cả hai phía, cần đổi tuyên bố lý thuyết cho phù hợp.

**Nhiễu ở nhánh Vision.** Vì $A$ và $B$ độc lập, tích vô hướng $\langle\hat p_{T,g},d_g\rangle$ không chệch có điều kiện theo bước thử khi (6) hợp lệ. Tuy nhiên, $\|\hat p_{0,g}\|$ thường bị đẩy lên bởi nhiễu. Đây chính là rủi ro loại nhầm nhóm mù. Chia $B$ thành hai nửa độc lập theo ảnh. Tích $\langle\hat p^{(1)}_{0,g},\hat p^{(2)}_{0,g}\rangle$ ước lượng không chệch **bình phương chuẩn**. Phép lấy căn sau khi chặn dưới tại 0 vẫn có sai lệch. Báo độ ổn định theo các lần chia, dành một phần ứng viên cho vùng chưa chắc chắn và luôn có danh sách theo $q_g$ để tránh phụ thuộc hoàn toàn vào ước lượng chuẩn ban đầu.

Mỗi batch chỉ cần một lần lan truyền ngược cho mọi nhóm ở mỗi trạng thái. Có thể lưu thống kê theo nhóm tại $l_0$ thay vì lưu toàn bộ gradient. Khi đo lại các mask cuối, giữ checkpoint Text đầu task hoặc phần trọng số Text đã thay đổi cho đến hết hiệu chuẩn. Với câu trả lời dài, (6) vẫn có phương sai cao. Đổi thời điểm đo giải quyết được điểm mù do thay đổi cách đọc, không tự giải quyết mọi dạng nhiễu rollout.

## 5. Xác nhận cơ chế bằng can thiệp trên VLM

### 5.1. Bốn lần đánh giá cho cùng một bước ViT

Khóa các ứng viên và bước $d_S$ trước khi dùng ảnh xác nhận. Đo bốn kỳ vọng với chính sách sinh tự do, cùng tập prompt và cùng verifier.

| | ViT gốc | ViT cộng đúng bước $d_S$ |
|---|---:|---:|
| Text trước thích nghi | $J_0(0)$ | $J_0(d_S)$ |
| Text sau thích nghi | $J_T(0)$ | $J_T(d_S)$ |

Từ đó tính

$$
\Gamma(S)=
[J_T(d_S)-J_T(0)]-[J_0(d_S)-J_0(0)] .
\tag{7}
$$

Với $J(v,l)$ khả vi hai lần liên tục trên hình chữ nhật tham số và $\Delta l=l_T-l_0$, hai lần áp dụng định lý cơ bản của giải tích cho đẳng thức chính xác

$$
\Gamma(S)=\int_0^1\int_0^1
d_S^\top \nabla^2_{vl}J(a d_S,l_0+b\Delta l)\,\Delta l\,
\mathrm{d}a\,\mathrm{d}b .
\tag{8}
$$

Vì vậy (7) đo trực tiếp tương tác giữa hai thay đổi Vision và Text trên reward, không cần tính Hessian. Đây là tương tác hữu hạn giữa hai checkpoint. Nó không phụ thuộc việc quỹ đạo Text thực tế có thẳng hay không.

**Điều kiện diễn giải.** Cần đồng thời $A_T(d_S)>0$ và $\Gamma(S)>0$. Một bước làm hại ít hơn sau khi Text học cũng có thể có $\Gamma>0$. Ngoài ra, $\Gamma\ge\Psi$. Bốn ô không chứng minh đã thắng mọi bước ban đầu. Để kiểm tra điểm mù, thêm bước do optimizer tại $l_0$ tự đề xuất trên cùng mask, cùng độ lớn tối đa, và tăng số rollout ban đầu ở cùng ngân sách tính toán. Chỉ gọi nhóm là “bị bỏ sót bởi bộ chọn ban đầu” nếu nó nằm ngoài mask ban đầu. Chỉ gọi lợi ích ban đầu là nhỏ khi cận trên phù hợp dưới ngưỡng thực tiễn định trước. Một kết quả thiếu ý nghĩa thống kê chưa đủ.

### 5.2. Lợi ích có thật sự cần ảnh tương ứng?

Để tách thay đổi riêng theo ảnh khỏi một độ lệch chung làm decoder dễ sinh đúng định dạng hơn, tính $h_i=Z_{d_S}(I_i)-Z_0(I_i)$. Trên cùng mẫu $i$, so sánh $Z_0(I_i)+h_i$ với $Z_0(I_i)+h_j$ của một ảnh khác tương thích về số token, vị trí và các đường chiếu. Giữ nguyên ảnh nền, câu hỏi và verifier. Chỉ đổi **phần thay đổi của đặc trưng ảnh**. So chênh lệch đúng cặp và sai cặp ở cả $l_0,l_T$.

Nếu $h_i$ giống hệt nhau cho mọi ảnh, phép so này cho 0. Nếu hiệu ứng tăng rõ khi ghép đúng ảnh sau thích nghi, có thêm bằng chứng về tính đặc thù theo ảnh. Can thiệp ghép sai có thể tạo đầu vào ngoài phân phối. Đây là phép kiểm tra phụ, không phải chứng minh rằng mô hình dùng đúng thuộc tính ngữ nghĩa và cũng không phải điều kiện bắt buộc cho task không có cặp tương thích.

## 6. Chọn mask thật theo reward ở cùng ngân sách

Với mỗi kích thước Vision đã định trước, sinh một danh sách ngắn gồm các mask sau.

1. Nhóm xếp cao theo $s_g$, kể cả nhóm không có tín hiệu ban đầu.
2. Nhóm xếp cao theo $q_g$. Đây là đối chứng **chỉ hiệu chuẩn muộn**, cần có để đánh giá giá trị tăng thêm của (3).
3. Mask dựa trên rollout ở $l_0$ và mask ngẫu nhiên khớp tầng, số tham số.
4. ViT đóng băng, giữ cùng mask Text để đo giá trị biên. Thêm một phương án chuyển phần ngân sách Vision sang Text để kiểm tra chi phí cơ hội.

Khởi động mọi ứng viên từ cùng $(0,l_T)$. Trên các bản sao, chạy $H$ bước học thực với từng mask, cho phép cập nhật đồng thời cả hai nhánh như dự kiến triển khai. Dùng cùng số prompt, số rollout và quy tắc bảo vệ. Cố định toàn bộ checkpoint ứng viên trước khi đánh giá. Chọn theo reward trên $C$. Có thể giữ checkpoint được chọn để tiếp tục học. Nếu dùng phép kiểm tra §5 để sửa danh sách, phải dành một phần xác nhận cuối độc lập cho quyết định này. Khi không có lợi ích đáng tin so với đóng băng ViT, có thể giữ nguyên Vision và ghi nhận chưa đủ bằng chứng.

**Mệnh đề 2.** Giả sử $M$ checkpoint ứng viên đã cố định độc lập với $n$ đơn vị đánh giá i.i.d. ở $C$, với cùng phân phối đánh giá và reward mỗi đơn vị thuộc $[0,1]$. Gọi $\hat m$ là checkpoint tốt nhất theo trung bình mẫu. Từ bất đẳng thức Hoeffding hai phía và chặn hợp, với xác suất ít nhất $1-\delta$,

$$
J_{\rm best}-J_{\hat m}
\le 2\sqrt{\frac{\log(2M/\delta)}{2n}} .
\tag{9}
$$

Thật vậy, sai số từng trung bình đồng thời không quá một nửa vế phải. Cộng sai số ở checkpoint tốt nhất và ở checkpoint được chọn. Nếu cùng ảnh có nhiều câu hỏi hoặc rollout, dùng cụm độc lập làm đơn vị. Nếu chọn phương án kém điểm trung bình cao nhất tối đa $\tau$ để ưu tiên đóng băng ViT, cộng thêm $\tau$ vào cận. Cận có thể rộng với ít ảnh. Nó chỉ so sánh **những checkpoint cụ thể đã thử** ở bước $H$. Nó không bảo đảm tìm mask tối ưu toàn cục, không bao quát seed huấn luyện chưa thử và không bảo đảm hiệu quả khi học tới cuối task.

Trong continual learning, giữ cố định cơ chế bảo vệ lịch sử của V4 giữa các đối chứng và đo quên bằng bộ đánh giá độc lập. Chọn bằng reward task hiện tại không đảm bảo duy trì chức năng ảnh cũ. Mọi chi phí huấn luyện thử, hiệu chuẩn và đánh giá ứng viên phải tính vào so sánh cùng GPU-giờ.

## 7. Ví dụ có thể giải trực tiếp

Cho $X=\pm1$ đồng xác suất, đáp án $A=X$, ViT tạo $Z=X(1,2v_1,v_2)$, hướng đọc Text là $(l,l,c)$. Với policy nhị phân và reward đúng/sai,

$$
J(v,l)=\sigma\!\big(l(1+2v_1)+cv_2\big).
$$

Ban đầu $v=0,l_0=0$. Khi đó $\partial_{v_1}J=0$ nhưng $\partial_l J=1/4$. Text có thể học nhờ đặc trưng đầu tiên đã có sẵn trong ViT. Khi $l_T=1$, hệ số đọc đặc trưng thứ hai cũng thay đổi, cho $\partial_{v_1}J=2\sigma'(1)>0$. Đây là cơ chế mở đường qua Text ngay trong một mô hình chỉ có ba đặc trưng.

Với $c=1$, hai nhóm cùng chi phí, mỗi lần chỉ mở một nhóm và thực hiện bước $+0{,}1$ theo chiều tăng reward tại $T$.

| Nhóm | Gradient lúc đầu | Gradient sau Text | Tăng reward trước Text | Tăng reward sau Text | $\Psi$ chính xác | $s_g$ bậc nhất |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0,39322 | 0 | **0,03747** | **0,03747** | **0,03932** |
| 2 | 0,25000 | 0,19661 | 0,02498 | 0,01920 | −0,00578 | −0,00534 |

Bộ chọn theo gradient ban đầu sẽ mở nhóm 2. Sau khi Text học, nhóm 1 cho mức tăng lớn hơn. Nếu đổi $c=3$, mức tăng sau Text của nhóm 2 là **0,05478**, cao hơn nhóm 1 dù $\Psi$ của nhóm 2 âm. Khi đó nên chọn nhóm 2 nếu chỉ có một chỗ và chỉ xét lợi ích một bước. Ví dụ thứ hai giải thích tại sao vẫn phải so sánh với $q_g$ và reward thật.

### Kiểm tra lại các phản ví dụ V4

- **Hai decoder đọc hai hướng khác nhau.** Tín hiệu $q_g$ phụ thuộc decoder thật nên có thể đổi thứ hạng theo cách đọc. Nếu Text không hề thay đổi thì $\Psi\le0$ cho mọi nhóm. Thuật toán vẫn có thể chọn nhóm đã có ích dựa trên $q_g$.
- **Phép xoay giữ nguyên khả năng giải mã.** Với $J(a)=\sigma(\sin a)$, bước $a=0{,}1$ cho mức tăng khoảng 0,02494 dù điểm đầu dò học lại bằng 0. Nhóm này có mặt trong danh sách ứng viên theo lợi ích hiện tại. Không cần giả định mọi hướng đặc trưng đều được decoder sử dụng như nhau.
- **Đường ảnh luôn bị chặn.** Nếu mọi chuyển động của một nhóm đều bị projector cố định triệt tiêu trong vùng xét, cả bốn ô ở §5.1 cho hiệu ứng Vision bằng 0. Cần mở lại quyết định đóng băng giao diện nếu muốn xử lý trường hợp ấy.

## 8. Điều có thể và chưa thể tuyên bố

**Tính tổng quát của quy trình.** Đầu vào chỉ gồm ảnh, câu hỏi, policy có thể lấy gradient và verifier RLVR sẵn có. Không cần đáp án tham chiếu dạng chuỗi nếu verifier đã chấm được, không cần nhãn patch, quy tắc giải bài, bộ phát hiện đối tượng hay chuỗi suy luận chuẩn. Chỉ thay vị trí lấy các tensor thị giác theo kiến trúc. Dùng cùng quy tắc chia dữ liệu, lịch học Text, ngân sách và tiêu chí chọn giữa các task. Kiểm tra trên họ task giữ lại và backbone khác trước khi kết luận về khả năng chuyển giao thực nghiệm.

**Giới hạn quan trọng.** Nếu tất cả rollout đều nhận reward như nhau, Text không có tín hiệu để thay đổi và Vision vẫn bị chặn, phương pháp không tạo ra giám sát mới. Nếu cả ViT và LLM chỉ có thể tiến bộ khi cùng thay đổi ngay từ đầu, lịch Text trước có thể bỏ lỡ nghiệm tốt. Nếu thay đổi hữu ích chỉ xuất hiện rất muộn, một điểm đo $T$ có thể quá sớm. Có thể đo tại vài mốc chung định trước, với chi phí và ngân sách xác nhận tương ứng. Tín hiệu vẫn phụ thuộc chất lượng ước lượng reward ở đầu ra.

**Tiêu chuẩn bác bỏ.** So riêng ba phương án ở cùng lịch học và chi phí. Phương án đầu chọn từ rollout ban đầu, phương án thứ hai chọn theo $q_g$ sau đoạn Text, phương án thứ ba thêm ứng viên theo $s_g$ và xác nhận. Nếu thứ hai thắng thứ nhất nhưng thứ ba không tăng lợi ích, kết luận hữu ích là thời điểm hiệu chuẩn quan trọng. Chưa có bằng chứng cho giá trị tăng thêm của điểm tương tác. Nếu cả hai đều thua học đồng thời ngay từ đầu, cần bác bỏ giả định rằng tách giai đoạn có lợi cho họ task đó.
