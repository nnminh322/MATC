# Khi rollout bỏ sót điều ViT cần học

**Chọn ticket theo tín hiệu riêng của từng nhánh trong học liên tục cho mô hình thị giác–ngôn ngữ**  
Đề xuất nghiên cứu · Phiên bản 4 · 15/12/2026

## Tóm tắt

Một mô hình thị giác–ngôn ngữ có thể trả lời sai vì chưa phân biệt được một chi tiết trong ảnh, hoặc vì đã biểu diễn được chi tiết đó nhưng chưa dùng nó để suy luận. Trong cả hai trường hợp, gradient từ phần thưởng về bộ mã hóa ảnh có thể rất nhỏ. Nếu dùng chính gradient này để chọn nhóm tham số được phép học, mô hình có nguy cơ tiếp tục đóng băng phần cần thay đổi. Theo chiều ngược lại, thuộc tính thị giác từng hữu ích cho câu hỏi cũ có thể không còn được câu hỏi mới giám sát, dù việc sửa bộ mã hóa vẫn làm thay đổi thuộc tính ấy.

Chúng tôi nghiên cứu **độ lệch giữa thông tin mà biểu diễn ảnh có thể mang và phần thông tin mà quá trình sinh câu trả lời hiện tại cho phép bộ chọn tham số quan sát**. Từ đó, chúng tôi đề xuất hai cách hiệu chuẩn. Với nhánh ngôn ngữ, bộ chọn đo khả năng một bước học từ rollout cải thiện mục tiêu chính sách trên các prompt khác. Với nhánh thị giác, bộ chọn thử thay đổi một bản sao của ViT rồi đo xem một đầu đọc nhỏ có dự đoán đáp án trên ảnh mới tốt hơn khi đã biết câu hỏi hay không. Đầu đọc chỉ cần bộ ba ảnh, câu hỏi và đáp án chuẩn. Cách tạo bước thử, tính điểm và chọn nhóm được giữ nguyên giữa các task.

Phép đo thứ hai cung cấp một giả thuyết về **khả năng học thêm của biểu diễn thị giác**. Để kiểm chứng giả thuyết, chúng tôi sẽ thay thế có kiểm soát các nhóm bị rollout xếp thấp, đo lợi ích trên câu trả lời sinh tự do, rồi đánh giá mức quên qua nhiều task. Điểm đầu dò, hiệu năng suy luận và khả năng duy trì kiến thức là ba kết quả cần báo cáo riêng.

## 1. Vấn đề nghiên cứu

### 1.1. Một ảnh có thể phục vụ nhiều câu hỏi, một câu trả lời chỉ ràng buộc một phần ảnh

Xét cùng một ảnh với hai câu hỏi. Câu thứ nhất yêu cầu nhận dạng một đối tượng. Câu thứ hai yêu cầu xác định quan hệ giữa đối tượng đó và một chi tiết nhỏ ở xa. Mô hình có thể giải tốt câu thứ nhất bằng đặc trưng hình dạng, trong khi câu thứ hai cần thêm thông tin vị trí. Khi chỉ nhận thưởng cho câu thứ nhất, mô hình ít có cơ hội nhận phản hồi về việc nó còn phân biệt được vị trí hay không.

Ở đây, *modality mismatch* chỉ sự bất đối xứng về **độ phủ giám sát**. ViT tạo tập token ảnh dùng chung cho nhiều truy vấn. Decoder đọc các token này có điều kiện theo câu hỏi và lịch sử sinh. Phần thưởng RLVR được tính từ câu trả lời mà chính sách đã sinh. Vì vậy, đường từ ảnh tới phần thưởng đi qua hai lần chọn lọc, do câu hỏi quy định điều cần trả lời và do chính sách hiện tại quyết định bằng chứng nào thực sự được dùng.

Với ViT không nhận câu hỏi, một cập nhật $\Delta\theta_V$ làm thay đổi đầu vào thị giác của **mọi câu hỏi trên cùng ảnh** một lượng như nhau trước khi decoder đọc ảnh. Ở bậc nhất, lượng thay đổi này là $\Delta Z(I)\simeq J_V(I)\Delta\theta_V$, với $J_V(I)$ là Jacobian của ViT. Nhưng tác động lên một logit $f$ ở prefix cố định là $\nabla_Z f(I,Q)^\top\Delta Z(I)$, phụ thuộc câu hỏi. Nó có thể bằng 0 với câu hỏi mới và lớn với câu hỏi cũ. Đây là ý nghĩa cụ thể của việc ảnh chứa nhiều thông tin hơn phần được giám sát. Đếm token ảnh và token văn bản không đo được sự chênh lệch này.

Bất đối xứng này tạo hai rủi ro cho học liên tục.

- **Khi học mới**, một chi tiết cần thiết có thể chưa ảnh hưởng tới hành vi. Xếp hạng theo gradient của hành vi đó có thể bỏ sót nhóm ViT có khả năng làm chi tiết này dễ đọc hơn.
- **Khi giữ kiến thức cũ**, một chi tiết có thể không liên quan tới câu hỏi hiện tại. Cập nhật các trọng số dùng chung vẫn có thể làm mất khả năng phân biệt chi tiết ấy trên ảnh cũ.

Mức lan truyền của thay đổi ViT và khả năng thích nghi cục bộ của LLM là các giả thuyết thực nghiệm. LLM cũng có thể làm mất năng lực sử dụng ảnh khi ViT hoàn toàn cố định. Chúng tôi không gán sẵn thứ tự mức quên hay tỷ lệ ngân sách cố định cho hai nhánh.

### 1.2. Điểm mù của việc chọn ticket bằng rollout

Gọi $Z=V_{\theta_V}(I)$ là các đặc trưng ảnh, $H=P_{\theta_P}(Z)$ là đầu vào thị giác của decoder và $\pi_{\theta_L}(\cdot\mid H,Q)$ là chính sách sinh. Nếu có nhiều đường đưa đặc trưng vào decoder, $Z,H$ biểu diễn tập hợp tất cả các đường này. Gọi $A$ là đáp án chuẩn và $Y$ là câu trả lời được lấy mẫu. Với loss RL tính trên một batch rollout, gradient theo nhóm ViT $g$ có dạng

$$
\nabla_{\theta_g}\mathcal L_{\rm RL}
=J_g^\top J_P^\top d_H,\qquad
J_g=\frac{\partial Z}{\partial\theta_g},\quad
J_P=\frac{\partial H}{\partial Z},\quad
d_H=\nabla_H\mathcal L_{\rm RL}.
\tag{1}
$$

Phương trình (1) mô tả tín hiệu huấn luyện tại batch đang xét, với rollout và advantage được giữ cố định khi lấy đạo hàm. Một hướng $u_g$ có thể làm $Z$ thay đổi đáng kể nhưng gần như trực giao với tín hiệu mà decoder truyền về. Độ dài đường truyền ngược tự nó chưa chứng minh suy hao. Vấn đề là thành phần nào của thay đổi thị giác còn được quan sát tại đầu ra.

| Trường hợp | Tác động tới xếp hạng | Cách phân biệt |
|---|---|---|
| Lệch thang | Nhóm ViT bị lấn át khi gộp điểm hai nhánh | Xếp hạng riêng từng nhánh, so với chuẩn hóa trong từng tầng |
| Tín hiệu nhiễu hoặc bị pha loãng | Thứ tự các nhóm thay đổi nhiều giữa các batch | Đo độ lặp lại theo prompt và theo độ dài chuỗi, tăng số rollout ở cùng tập câu hỏi |
| Điểm mù của chính sách | Dù ước lượng gradient hiện tại chính xác, nhóm có ích khi thích nghi vẫn có thể xếp cuối | Thử thay đổi ViT qua một đường giám sát độc lập với decoder, rồi kiểm tra lợi ích trong VLM thật |

Chỉ trường hợp thứ ba trực tiếp thúc đẩy việc xây dựng một đường hiệu chuẩn mới. Nếu chuẩn hóa hoặc thu thêm rollout đã giải quyết vấn đề ở cùng chi phí, lợi ích của phương pháp đề xuất sẽ không còn rõ.

### 1.3. Một phản ví dụ cho bộ chọn chỉ nhìn gradient

Giả sử ảnh chứa hai thuộc tính $X_1,X_2$ độc lập, mỗi thuộc tính nhận giá trị $-1$ hoặc $1$ với xác suất bằng nhau. Câu hỏi yêu cầu thuộc tính thứ $i$, nên $A=X_i$. ViT cho $Z=(a_1X_1,a_2X_2)$. Tại điểm xuất phát $a_1=a_2=0$ và decoder đang bỏ qua cả hai tọa độ. Khi đó gradient từ rollout theo cả $a_1,a_2$ đều bằng 0 dù câu hỏi yêu cầu thuộc tính nào. Một bộ chọn chỉ nhận hai gradient giống nhau và chỉ được mở một tọa độ không thể luôn chọn đúng cho cả hai câu hỏi.

Nếu thử $a_j=\pm\epsilon$ với $\epsilon>0$ rồi học lại một đầu đọc tuyến tính trên các ví dụ độc lập, dấu của $Z_j$ đủ để giải mã $X_i$ khi $i=j$. Khi $i\ne j$, $Z_j$ độc lập với đáp án. Việc học lại đầu đọc rất quan trọng vì đầu đọc tối ưu ở trạng thái ban đầu có thể bỏ qua cả hai tọa độ.

Phép xếp hạng đề xuất có thể phân biệt hai nhóm trong ví dụ này. Giữ cố định câu hỏi $i$, thử cả hai tọa độ cùng lúc và học đầu đọc logistic với điều chuẩn $L_2$ trên phân phối lý tưởng. Đối xứng cho hệ số $w_j=0$ khi $j\ne i$ và $w_i a_i>0$. Dọc đường thẳng từ 0 đến trạng thái thử, toàn bộ mức giảm $\log 2-\log(1+\exp(-w_i a_i))>0$ thuộc về nhóm $i$ theo công thức (6). Hai dấu khởi tạo đều có thể cho đóng góp dương vì đầu đọc được học riêng cho từng dấu.

Phản ví dụ xác lập một giới hạn nhận diện của gradient hiện tại. Nó giả sử thông tin vẫn có trong ảnh và bộ mã hóa có một thay đổi khả dụng để làm lộ thông tin. Nếu tiền xử lý đã xóa chi tiết, nhãn không phân biệt chi tiết đó, hoặc mọi can thiệp trong ngân sách đều bất lực, phép thử cũng có thể thất bại.

### 1.4. Từ khoảng trống tới thiết kế

> **Trong học liên tục không replay, liệu có thể tìm được nhóm ViT bị rollout xếp thấp nhưng khi cho phép thích nghi lại làm tăng lượng bằng chứng thị giác hữu ích cho câu trả lời, mà không phải định nghĩa trước bằng chứng đó cho từng task?**

Từ phản ví dụ trên có thể suy ra ba yêu cầu cho tín hiệu thay thế.

1. **Phải có điều kiện theo câu hỏi.** Khi phân phối ảnh giữ nguyên và câu hỏi chuyển từ $X_1$ sang $X_2$, tiêu chí chỉ dựa vào ảnh như sai số tái tạo có cùng phân phối ở cả hai bài toán. Nó thiếu căn cứ để đổi ưu tiên giữa hai nhóm.
2. **Phải có đích gắn với điều cần trả lời.** Thông tin nào trong ảnh hữu ích được xác định qua khả năng dự đoán $A$ khi đã biết $Q$. Dùng trực tiếp chuỗi đáp án cho phép đổi nội dung câu hỏi mà không cần đặt tên thuộc tính trung gian. Đáp án được cung cấp sẵn vẫn có thể không đủ để suy ra mọi bước cảm nhận.
3. **Phải thử một thay đổi bên ngoài đường đọc hiện tại.** Ép LLM đọc đáp án đúng giúp loại nhiễu do lấy mẫu và bỏ qua văn bản dẫn dắt. Gradient về ViT vẫn đi qua $J_P$ và decoder trong (1). Gắn một đầu đọc mới trực tiếp lên ViT loại bỏ sự phụ thuộc đó. Thử thay đổi ViT rồi học lại đầu đọc cho phép phát hiện cả trường hợp đặc trưng ban đầu chưa giải mã được.

Ba yêu cầu này xác định loại tín hiệu cần đo. Đầu dò nhân quả, cách chia tập, phương pháp phân bổ đóng góp và quy tắc chọn kích thước là những lựa chọn triển khai có thể kiểm chứng riêng.

| Điều còn thiếu trong tín hiệu quan sát | Quyết định thiết kế | Dự đoán để kiểm chứng |
|---|---|---|
| Câu hỏi chỉ đòi hỏi một phần nội dung ảnh | Đo lợi ích của ảnh khi đã biết câu hỏi, với cùng đích là đáp án chuẩn | Đổi câu hỏi trên cùng ảnh có thể đổi thứ hạng ViT |
| Decoder có thể bỏ qua bằng chứng cần học | Thử cập nhật trực tiếp ViT trên bản sao và học lại đầu đọc | Một số nhóm bị rollout bỏ qua giúp tăng khả năng giải mã trên ảnh khác |
| Hai nhánh có thang điểm và chức năng khác nhau | Xếp hạng trong từng nhánh, kiểm tra các tập ViT dưới một ngân sách chung | Có task cần thêm ViT và có task nên giữ nguyên ViT |
| Task mới không đo hết chức năng thị giác cũ | Tích lũy độ nhạy biểu diễn từ ảnh cũ trước khi rời task | Ở cùng mức tiếp thu, giảm mất thông tin ảnh cũ so với chỉ dùng độ nhạy đầu ra |

Đóng góp dự kiến là phép kiểm tra khả năng học thêm **theo nhóm tham số**, cách dùng phép kiểm tra đó để phân bổ ticket, và một thí nghiệm trực tiếp đo giá trị của những nhóm mà rollout bỏ sót. Khả năng gọi tên thuộc tính cụ thể hay xác định chính xác bounding box nằm ngoài phạm vi tuyên bố.

## 2. Các công trình gần nhất và phạm vi đóng góp

**Từ bất cân bằng thông tin tới độ phủ giám sát.** [Schrodi và cộng sự](https://arxiv.org/abs/2404.07983) liên hệ bất cân bằng thông tin giữa ảnh và caption với modality gap và object bias trong VLM tương phản. Đề xuất này xét tín hiệu học trong mô hình sinh. [Zhang và cộng sự](https://arxiv.org/abs/2610.23983) quan sát trong các môi trường agent rằng RL có thể cải thiện cách LLM sử dụng đặc trưng ảnh trong khi điểm probe của vision encoder khá ổn định. Điều đó thúc đẩy đối chứng đóng băng ViT và thử riêng giao diện.

**Độ phụ thuộc ảnh và khả năng quan sát.** [VDA](https://arxiv.org/abs/2608.26095) khai thác độ phụ thuộc ảnh khác nhau giữa các token. [VEPO](https://arxiv.org/abs/2606.03937) chỉ ra rằng lọc theo entropy có thể bỏ sót token nhạy với ảnh. [MIRL](https://arxiv.org/abs/2605.01520) sử dụng mối liên hệ giữa mô tả sinh ra và ảnh để sàng lọc quỹ đạo. Các phép đo trên hành vi hiện tại rất hữu ích khi bằng chứng đã để lại dấu vết trong hành vi. Nghiên cứu này nhắm tới cả các nhóm chưa có dấu vết đủ mạnh để vượt ngưỡng chọn.

**Chọn tham số và probing.** [AIM](https://arxiv.org/abs/2604.14779) đã nghiên cứu masking bất đối xứng trong continual VQA, đặc biệt với projector. [Pre-PEFT Probing](https://arxiv.org/abs/2609.15229) đánh giá khả năng thích nghi của tầng ViT từ thống kê trọng số và độ bền trước nhiễu. Chúng tôi kế thừa tư tưởng [conditional probing](https://aclanthology.org/2021.emnlp-main.122/) và [đối chứng cho đầu dò](https://aclanthology.org/D19-1275/), rồi đo **thay đổi khả năng dự đoán đáp án sau thích nghi**. Một tầng bền trước nhiễu vẫn có thể không giúp trả lời câu hỏi đang học.

**Học liên tục với RLVR.** [CPO](https://arxiv.org/abs/2607.04364) dùng độ dịch chuyển tham số để hạn chế quên trong thiết lập không replay. [RDB-CL](https://arxiv.org/abs/2605.18903) điều chỉnh ràng buộc theo khả năng tái sử dụng hành vi suy luận. [Hidden Forgetting](https://arxiv.org/abs/2607.02020) cho thấy cần đo cả việc mô hình còn dựa vào bằng chứng nào. [Multiple Ticket Hypothesis](https://arxiv.org/abs/2602.01599) đặt ra một đối chứng mạnh cho lựa chọn tham số bằng mask ngẫu nhiên. Phần cần chứng minh ở đây là giá trị tăng thêm của tín hiệu thị giác độc lập khi giữ nguyên hạn mức, thuật toán học và cơ chế bảo toàn.

## 3. Phương pháp

Quy trình cho Vision gồm **thử học → xếp hạng nhóm → xác nhận cả ticket**. Hai bước đầu tạo giả thuyết về vị trí cần cập nhật. Bước cuối kiểm tra liệu chỉ mở những nhóm đó có đủ giúp đọc đáp án từ ảnh mới. Cả ba bước đều thực hiện được trước rollout đầu tiên của task hiện tại. Nhánh Text dùng rollout riêng. Hai nhánh gặp nhau ở giới hạn số trọng số được mở và ở bước huấn luyện VLM.

### 3.1. Thiết lập và đầu vào chung

Xét chuỗi task có ranh giới đã biết. Tại task $t$, đầu vào gồm checkpoint $\bar\theta_t$, các bộ ba $(I,Q,A)$ thuộc tập train hiện tại, bộ chấm reward có sẵn cho RLVR và thống kê độ nhạy tích lũy. Bộ chọn Vision chỉ nhận ảnh, câu hỏi và chuỗi đáp án tham chiếu. Nó không nhận tên task, reward, lời giải trung gian, tọa độ đối tượng, từ điển thuộc tính hay hàm phân tích đáp án riêng. Khi suy luận chỉ dùng một VLM, không gắn đầu dò và không cần biết task.

**Phạm vi tổng quát.** Cùng thuật toán áp dụng cho task có ảnh, câu hỏi và ít nhất một đáp án tham chiếu có thể biểu diễn thành chuỗi token. Dùng văn bản đáp án do nguồn dữ liệu cung cấp, gồm cả ký hiệu, số hoặc chuỗi lựa chọn. Nếu có nhiều tham chiếu, lấy trung bình loss cho từng tham chiếu của cùng mẫu. Nếu chỉ có bộ chấm trả về một số vô hướng và không có đáp án tham chiếu, đường giám sát Vision này chưa áp dụng được. Cách dùng đáp án trực tiếp trong calibration là một lợi thế giám sát cần kiểm soát khi so với rollout thuần túy.

**Đơn vị lựa chọn.** Ticket $S=S_V\cup S_L$ là tập nhóm trọng số được phép thay đổi trong một task. Gọi $\mathcal G_V,\mathcal G_L$ là hai tập nhóm ứng viên tương ứng. Một nhóm gồm các channel MLP cùng tầng. Mỗi channel chứa hàng chiếu vào và cột chiếu ra tương ứng, kể cả hai hàng gate và up nếu dùng gated MLP. Ghép các channel rời nhau thành nhóm có số trọng số gần nhau bằng một quy tắc cố định trước khi thấy dữ liệu. Chi phí $c_g$ là số trọng số thực trong nhóm. Các trọng số trong nhóm được học tự do. Tổng chi phí không vượt $K$,

$$
c(S_V)+c(S_L)\le K,\qquad c(S)=\sum_{g\in S}c_g.
\tag{2}
$$

Ở đây, ticket là mặt nạ cập nhật trên checkpoint đã học. Các nhóm ngoài ticket vẫn tham gia suy luận. Nghiên cứu không kiểm tra khả năng huấn luyện lại một mạng con độc lập từ khởi tạo ngẫu nhiên.

Không cố định trước tỷ lệ dành cho Vision. Giữ projector, merger, attention, embedding và các tầng chuẩn hóa cố định trong cấu hình chính. Các kết nối thị giác vẫn tham gia lan truyền thuận và ngược. Chạy đối chứng riêng cho projector để phát hiện trường hợp nút thắt nằm ngoài tập ứng viên.

**Tách dữ liệu.** Chia một phần train hiện tại theo ảnh gốc hoặc họ bài toán thành ba phần $D_1,D_2,D_3$. Dùng $D_1,D_2$ để tạo và xếp hạng các ứng viên, đổi vai hai phần để kiểm tra tính nhất quán. $D_3$ chỉ được mở sau khi cố định danh sách, trọng số thử và đầu dò của từng ứng viên. Phần này dùng đúng một lần để chọn ticket Vision và lần thử tương ứng. Kết quả khoa học được đo trên tập đánh giá khác. Sau khi khóa ticket, thuật toán được học trên train của task hiện tại như các đối chứng. Không dùng lại dữ liệu hoặc đầu dò này cho task sau.

### 3.2. Đo điều ảnh giúp dự đoán thêm khi đã biết câu hỏi

Một đầu dò nhỏ $h_\phi$ nhận token câu hỏi, prefix của đáp án chuẩn và token thị giác lấy **trước** các phép chiếu vào LLM. Với kiến trúc nhiều đường thị giác, lấy các tầng thực sự chuyển đặc trưng sang decoder, bảo toàn vị trí hai chiều và mã tầng. Dùng một phép chiếu về cùng số chiều, bộ đọc nhân quả nhỏ có cross-attention và đầu ra từ vựng chung. Phần văn bản dùng embedding có sẵn được đóng băng. Không đưa hidden state sau khi LLM đã suy luận vào đầu dò. Cho mọi task, dùng cùng tokenizer, kiến trúc, quy tắc khởi tạo và số bước fit.

Với $Z_\theta=V_{\theta_V}(I)$, định nghĩa loss theo từng ví dụ

$$
\ell(\theta,\phi;I,Q,A)
= -\frac{1}{|A|}\sum_{i=1}^{|A|}
\log h_\phi(a_i\mid a_{<i},Q,Z_\theta).
\tag{3}
$$

Đáp án có EOS và dùng causal mask. Tại vị trí $i$ đầu dò chưa được thấy $a_i$ hoặc token tương lai. Lấy trung bình theo ví dụ để chuỗi dài không tự nhận trọng số cao hơn. Đầu dò chỉ có câu hỏi dùng cùng kiến trúc nhưng thay khối token ảnh bằng một đầu vào hằng giống nhau trên mọi mẫu, không để lộ kích thước ảnh. Nó được fit riêng.

Gọi $R_Q$ là loss trung bình ngoài mẫu của đầu dò chỉ có câu hỏi, $R_0$ là loss tương ứng khi đọc thêm ViT ban đầu và $R_S$ là loss khi đọc ViT sau khi thử thích nghi nhóm $S$ trên dữ liệu khác. Hai câu hỏi khác nhau ứng với

$$
U_0=R_Q-R_0,\qquad
G(S)=(R_Q-R_S)-U_0=R_0-R_S .
\tag{4}
$$

$U_0$ đo phần lợi ích ảnh mà đầu dò khai thác được ngay. $G(S)$ đo phần lợi ích tăng thêm sau thích nghi. Một nhóm có thể hỗ trợ tốt những gì đã biết nhưng không cần thay đổi. Một nhóm khác có thể ít được sử dụng lúc đầu nhưng giúp $G(S)$ tăng mạnh.

(4) phụ thuộc họ đầu dò, cách huấn luyện và phép chuẩn hóa độ dài. Đây là chênh lệch rủi ro dự đoán ngoài mẫu, không phải ước lượng chính xác mutual information. Vì $R_Q$ triệt tiêu trong $G(S)$, chỉ trừ baseline văn bản chưa loại được shortcut. Phần 3.5 yêu cầu thêm đối chứng thay ảnh và kiểm tra $R_S<R_Q$.

### 3.3. Tạo thay đổi thị giác khi chính sách chưa sử dụng ảnh

Nếu chỉ học một đầu dò trên ViT cố định, đầu dò đó cũng có thể học cách bỏ qua những tọa độ chưa mang thông tin. Nếu chỉ đo tác động của nhiễu ngẫu nhiên, ta lại dễ nhầm khả năng học với độ cong. Thật vậy, với một loss trơn $f$ và hướng $u$ cố định,

$$
f(\theta)-\tfrac12[f(\theta+\epsilon u)+f(\theta-\epsilon u)]
=-\tfrac{\epsilon^2}{2}u^\top\nabla^2 f(\theta)u+o(\epsilon^2).
\tag{5}
$$

Hai số hạng bậc nhất triệt tiêu. Một hướng có đạo hàm cải thiện rất lớn vẫn có thể nhận điểm bằng 0. Vì vậy chúng tôi dùng nhiễu để tạo các trạng thái xuất phát khác nhau, rồi cho từng trạng thái **học có hướng** trên dữ liệu train trước khi chấm điểm.

Xét một lượt với $F=D_1$ dùng để fit và $B=D_2$ dùng để xếp hạng. Dùng bản sao tạm của ViT, không thay trọng số mô hình đang huấn luyện.

1. **Mở đường khám phá.** Đặt $s_g=\max(\|\theta^{\rm base}_g\|_2/\sqrt{c_g},s_{\min})$ là thang trọng số cố định từ checkpoint gốc, dùng chung cho mọi task và viết $\theta_g=\bar\theta_g+s_g x_g$. Với các nhóm được thử, khởi tạo ba lần ở $x=0,+\epsilon u,-\epsilon u$. Mỗi $u_g$ là hướng ngẫu nhiên có $\|u_g\|_2=\sqrt{c_g}$. Dùng cùng seed cho các so sánh ghép cặp. Các nhóm ngoài tập thử luôn có $x_g=0$. Cả nhóm có gradient RL bằng 0 cũng có cơ hội tham gia.
2. **Học cục bộ.** Fit đầu dò tại trạng thái khởi tạo trên $F$. Sau đó cập nhật đầu dò và các nhóm ViT đang thử trong vài bước để tối thiểu hóa (3) trên $F$. Sau mỗi bước chiếu về $\|x_g\|_2\le\rho_g\sqrt{c_g}$ với bán kính $\rho_g$ lấy từ lịch sử theo §3.7. Chiếu cả khởi tạo nếu vượt giới hạn. Gọi $d$ là tọa độ cuối lần thử, tính từ điểm neo $x=0$. Không truyền gradient qua projector, LLM hay reward. Chỉ các bản sao hiệu chuẩn được phép thử ngoài hạn mức của ticket cuối.
3. **Đọc lại bằng cùng một phép đo.** Bỏ đầu dò vừa đồng thích nghi. Đóng băng bản sao ViT, fit một đầu dò mới $\phi_d$ từ đầu trên $F$ với cùng khởi tạo và ngân sách như đầu dò $\phi_0$ tại điểm neo. Đánh giá cả hai trên $B$. Việc fit lại cho phép một đặc trưng mới được đọc theo cách khác và hạn chế lợi thế do đầu dò thử được học lâu hơn.

Ở lượt xếp hạng, tất cả nhóm ViT ứng viên được thử đồng thời. Ở lượt xác nhận, chạy lại đúng quy trình trên từng ticket rút gọn. Việc này xử lý một điểm yếu của cách thử toàn nhánh, vì một nhóm có ích cùng các nhóm khác chưa chắc còn có ích khi đứng trong một tập nhỏ.

### 3.4. Từ thay đổi của biểu diễn đến thứ hạng từng nhóm ViT

Một lần thử toàn ViT cho một thay đổi tổng cộng. Để biết nhóm nào đóng góp mà không phải fit lại một đầu dò cho mỗi channel, cố định đầu dò cuối $\phi_d$ và xét đường thẳng từ điểm neo tới trạng thái thử. Gọi $R_B(x,\phi)$ là trung bình (3) trên $B$ với tọa độ tương đối $x$.

Áp dụng nguyên lý [Integrated Gradients](https://proceedings.mlr.press/v70/sundararajan17a.html) trong không gian tham số. Đóng góp của nhóm $g$ dọc theo đường đi là

$$
a_g(d;B)=-\int_0^1
\left\langle\nabla_{x_g}R_B(\alpha d,\phi_d),d_g\right\rangle\,{\rm d}\alpha .
\tag{6}
$$

Đạo hàm được lấy theo tọa độ $x$ tại điểm $\alpha d$. Đầu dò, ảnh và prefix được giữ nguyên khi tích phân. Tại mỗi điểm, một lần lan truyền ngược qua đầu dò và ViT cho kết quả của tất cả nhóm. Một gradient bằng 0 tại điểm xuất phát vẫn có thể đi kèm giá trị khác 0 ở các điểm bên trong.

**Mệnh đề 1.** Nếu loss liên tục tuyệt đối dọc đường đi và quy tắc đạo hàm hàm hợp áp dụng hầu khắp nơi trên đường này, mức giảm loss khi fit lại đầu dò phân rã thành

$$
\begin{aligned}
R_B(0,\phi_0)-R_B(d,\phi_d)
&=\underbrace{R_B(0,\phi_0)-R_B(0,\phi_d)}_{\text{đổi đầu đọc tại cùng biểu diễn}}\\
&\quad+\underbrace{\sum_g a_g(d;B)}_{\text{đổi biểu diễn với đầu đọc cố định}} .
\end{aligned}
\tag{7}
$$

*Chứng minh.* Cộng rồi trừ $R_B(0,\phi_d)$. Áp dụng định lý cơ bản của giải tích cho $f(\alpha)=R_B(\alpha d,\phi_d)$ và khai triển $f'(\alpha)$ theo nhóm.

Hai hạng có thể khác dấu. Nếu đầu đọc mới chỉ hoạt động khi ViT cũng đổi, tổng đóng góp theo đường có thể lớn hơn lợi ích ròng. Vì vậy (6) chỉ dùng để **xếp hạng ứng viên**. Đó là một cách phân bổ tương tác phụ thuộc đường đi và đầu đọc, không nhận diện tác động nhân quả khi thay riêng một nhóm. Phép thử ticket đầy đủ và can thiệp thay nhóm sẽ đánh giá điều này trực tiếp.

Dùng quy tắc trung điểm với $M$ điểm để xấp xỉ (6). Báo sai số giữa tổng xấp xỉ và $R_B(0,\phi_d)-R_B(d,\phi_d)$, kiểm tra lại với $2M$ điểm khi thứ hạng không ổn định. Đổi vai $D_1,D_2$ và lặp cho các khởi tạo ở §3.3. Gọi $\bar a_g^{1\to2},\bar a_g^{2\to1}$ là các đóng góp trung bình theo khởi tạo của từng chiều. Điểm Vision là

$$
S_g^V=\frac{\min\{\bar a_g^{1\to2},\bar a_g^{2\to1}\}}{c_g}.
\tag{8}
$$

Chỉ đưa nhóm có đóng góp dương ở cả hai chiều vào danh sách, xếp giảm dần theo (8). Quy tắc bảo thủ này có thể bỏ sót nhóm chuyên biệt cho các trường hợp hiếm. Đo tỷ lệ nhóm bị loại và đối chiếu với lấy trung bình hai chiều. Không sàng lọc trước bằng attention, entropy hoặc gradient của policy.

### 3.5. Xác nhận ticket Vision và quyết định có mở ViT hay không

**Tạo danh sách ngắn.** Với mỗi tỷ lệ $\lambda$ trong một lưới cố định trước, duyệt danh sách (8) và thêm nhóm nếu còn vừa hạn mức $\lambda K$. Bỏ các tập trùng nhau và tập rỗng. Với mỗi tập còn lại, quay về checkpoint đầu task, chỉ cho phép các nhóm trong tập đó thay đổi. Chạy lại §3.3 trên $D_1\cup D_2$ cho ba khởi tạo. Mỗi cặp **tập nhóm và khởi tạo** tạo một ứng viên $m$ có trọng số thử và đầu dò riêng. Fit lại cả hai đối chứng ViT cố định và chỉ có câu hỏi trên cùng dữ liệu. Khóa toàn bộ $N$ ứng viên trước khi mở $D_3$.

**Kiểm tra ảnh có thực sự đóng góp.** Nếu một cụm chứa nhiều phiên bản của cùng bài toán, lấy ngẫu nhiên một ảnh đại diện theo seed đã khóa. Ghép ngẫu nhiên các ảnh đại diện của $D_3$ thành từng cặp rời nhau, bỏ ảnh lẻ cuối nếu có. Chấm mỗi mẫu hai lần, với ảnh đúng và với ảnh của bên kia, giữ nguyên câu hỏi, prefix và đáp án. Nếu một ảnh có nhiều câu hỏi, tính trung bình trong ảnh trước khi tính trung bình trong cặp. Ký hiệu $\widetilde R$ là loss khi thay ảnh, với đầu dò được giữ nguyên. Tính ba chênh lệch ghép cặp

$$
\begin{aligned}
G_m &= R_0-R_m,\\
U_m &= R_Q-R_m,\\
P_m &= G_m-(\widetilde R_0-\widetilde R_m)
     =(\widetilde R_m-R_m)-(\widetilde R_0-R_0).
\end{aligned}
\tag{9}
$$

- $G_m>0$ yêu cầu ViT thích nghi giúp dự đoán tốt hơn ViT ban đầu **sau khi cả hai đã được học lại đầu đọc**.
- $U_m>0$ yêu cầu mô hình có ảnh vượt đầu dò chỉ thấy văn bản.
- $P_m>0$ yêu cầu lợi ích của thích nghi lớn hơn khi ảnh và câu hỏi đi đúng cặp. Nếu chỉ học tốt hơn cách sinh định dạng đáp án, lợi ích đó có thể vẫn còn khi thay ảnh.

Đây là đối chứng về tính phụ thuộc vào cặp ảnh–câu hỏi. Ảnh thay thế có thể thiếu tự nhiên hoặc vẫn tương thích với câu hỏi. Một đầu dò cũng có thể dựa vào kiểu trình bày của ảnh. Vì vậy, cần kiểm tra thêm trên nguồn ảnh và mẫu câu hỏi mới ở §4.

**Quy tắc chọn.** Ước lượng cận dưới một phía cho ba trung bình trong (9) bằng bootstrap theo cặp ảnh, dùng cùng chỉ số lấy mẫu lại cho mọi ứng viên. Dùng mức đuôi $\delta/(3N)$ cho mỗi cận để tính đến việc thử nhiều ứng viên. Đây là quy tắc xấp xỉ, độ tin cậy phụ thuộc số cặp độc lập. Chỉ giữ ứng viên có cả ba cận dương. Gọi $m^*$ là ứng viên còn lại có $\widehat G$ cao nhất. Trong số các ứng viên đã qua cả ba kiểm tra và có $\widehat G_m\ge \widehat G_{m^*}-\widehat{\rm SE}(\widehat G_{m^*})$, chọn tập ít trọng số nhất, ưu tiên $\widehat G_m$ cao hơn khi hòa. Quy tắc một sai số chuẩn giữ lại ngân sách cho LLM khi mở thêm ViT đem lại rất ít lợi ích quan sát được.

Nếu không có ứng viên, không ước lượng được độ bất định hoặc không ứng viên nào đạt yêu cầu, đặt $S_V=\varnothing$. Kết luận khi đó là **chưa đủ bằng chứng để mở ViT trong phép thử này**. Cần báo riêng các trường hợp thiếu dữ liệu, đầu dò yếu và không có cải thiện. Không dùng điểm rollout thấp làm điều kiện loại thêm một ticket đã qua phép thử.

### 3.6. Chọn ticket Text và ghép ngân sách

Ở nhánh Text, một hành vi tốt hơn đã xuất hiện trong rollout có thể cung cấp hướng học trực tiếp. Câu hỏi cần kiểm tra là hướng này có lặp lại trên các prompt khác hay chỉ phù hợp với một nhóm câu trả lời tình cờ được thưởng.

Tại checkpoint đầu task, sinh rollout độc lập trên $D_1,D_2$, giữ toàn bộ câu trả lời của một prompt trong cùng phần. Gọi $b_g^{(i)}$ là gradient của loss chính sách theo $x_g$ trên phần $i$. Đặt $p_g^{(i)}$ là bước thử $-\eta b_g^{(i)}$ chiếu vào bán kính ở §3.7. Khai triển bậc nhất loss trên phần còn lại cho điểm

$$
S_g^L=\frac{1}{c_g}\min\left\{
-\langle b_g^{(2)},p_g^{(1)}\rangle,
-\langle b_g^{(1)},p_g^{(2)}\rangle
\right\}.
\tag{10}
$$

Duyệt các nhóm Text có điểm dương theo thứ tự giảm dần, thêm từng nhóm còn vừa $K-c(S_V)$. Khi một trong hai phần chưa có nhóm rollout nào mang advantage khác 0, lấy thêm mẫu đến trần sinh đã định trước. Nếu vẫn thiếu tín hiệu, ghi nhận phần ngân sách không dùng. Khi cả hai ticket rỗng, giữ checkpoint và ghi nhận không có cập nhật ở task này.

Cách ghép này ưu tiên tập ViT nhỏ nhất có lợi ích gần mức tốt nhất trong các phương án đã thử. Nó không so trực tiếp đơn vị loss đầu dò với đơn vị reward. Nó cũng không tối ưu đồng thời hai nhánh. Thí nghiệm với tỷ lệ cố định và với cùng số nhóm mỗi nhánh sẽ tách giá trị của **cách chia ngân sách** khỏi giá trị của **thứ hạng bên trong từng nhánh**.

### 3.7. Giữ những chức năng thị giác mà câu hỏi mới không kiểm tra

Trước khi rời task $k$, ta còn cơ hội đo tác động của thay đổi tham số lên ảnh của task đó. Nếu chỉ đo thay đổi xác suất sinh, một hướng làm biến dạng biểu diễn ảnh nhưng bị decoder bỏ qua vẫn có thể nhận độ nhạy bằng 0 theo (1). Vì vậy, bên cạnh độ nhạy hành vi cho cả hai nhánh, chúng tôi đo thêm độ nhạy trực tiếp của ViT.

Gọi $Z^*$ là tập token ở các đầu ra ViT đã chọn, chuẩn hóa từng token về chuẩn đơn vị với sàn số học, chia mỗi tầng cho căn số token và ghép các tầng với trọng số bằng nhau. Tại checkpoint cuối task, tính

$$
\begin{aligned}
w^Z_{k,g}
&=\frac{1}{c_g}\mathbb E_{I,v}
 \left\|\nabla_{x_g}\langle v,Z^*(I)\rangle\right\|_2^2,
 &&g\in\mathcal G_V,\\
w^\pi_{k,g}
&=\frac{1}{c_g}\mathbb E_{I,Q,Y,j}
 \left\|\nabla_{x_g}\log\pi_k(y_j\mid I,Q,y_{<j})\right\|_2^2,
 &&g\in\mathcal G_V\cup\mathcal G_L .
\end{aligned}
\tag{11}
$$

Các phần tử của $v$ độc lập, nhận giá trị $\pm1$ đồng xác suất. Vì $\mathbb E[vv^\top]=\mathrm{Id}$, kỳ vọng theo $v$ của bình phương chuẩn ở dòng đầu bằng bình phương chuẩn Frobenius của Jacobian biểu diễn theo nhóm. Với dòng hai, lấy $Y$ từ chính sách cuối task và chọn đều một vị trí hợp lệ trong chuỗi. Tính cho cả nhóm ngoài ticket, vì một trọng số chưa được sửa vẫn có thể nâng đỡ chức năng cũ.

Với mỗi loại độ nhạy, chia cho trung bình có trọng số $c_g$ trong từng nhánh, dùng sàn dương ở mẫu số. Lưu trung bình cộng qua các task đã kết thúc, ký hiệu $\Omega^Z_g,\Omega^\pi_g$. Đặt bằng 0 khi chưa có lịch sử hoặc khi loại độ nhạy đó không áp dụng. Trong task mới, dùng cùng một giới hạn cho bản sao thử và quá trình học thật

$$
\|x_g\|_2\le \rho_g\sqrt{c_g},\qquad
\rho_g=\frac{\rho}{\sqrt{1+\Omega^\pi_g+\mathbf 1_{\{g\in\mathcal G_V\}}\Omega^Z_g}} .
\tag{12}
$$

Giới hạn tính từ checkpoint đầu task, không đặt lại sau từng bước. Cách chọn này thu hẹp vùng thay đổi ở nhóm nhạy cảm trước khi xếp hạng, nên một nhóm chỉ có ích khi dịch chuyển quá xa sẽ khó vượt phép thử. Đây là **xấp xỉ cục bộ**. Độ nhạy cao có thể đến từ chi tiết vô ích, độ nhạy trung bình có thể che khuất một hướng hiếm và nhiều bước nhỏ qua nhiều task vẫn có thể gây trôi. Cần kiểm chứng bằng kết quả task cũ ở mức học mới tương đương.

### 3.8. Từ ticket tới cập nhật thật

Có hai câu hỏi thực nghiệm tách biệt. Bộ chọn có tìm đúng nhóm không? Sau khi mở đúng nhóm, tín hiệu RL có đủ để học hay không?

**Cấu hình chính để kiểm tra bộ chọn.** Khôi phục toàn bộ checkpoint đầu task, bỏ trọng số thử và mọi đầu dò. Chạy [GSPO](https://arxiv.org/abs/2507.18071) trên $S_V\cup S_L$, áp dụng (12) sau mỗi bước. Đảm bảo momentum và weight decay không sửa trọng số ngoài ticket. Kiểm tra trực tiếp độ lệch lớn nhất ngoài mask. Đáp án chuẩn được dùng để chọn mask, còn cập nhật được giữ lại trong mô hình chỉ dùng mục tiêu RL.

**Biến thể khởi động thị giác.** Nếu gradient RL theo một nhóm luôn bằng 0, phép nhân với mask vẫn cho 0. Để thử vượt qua trường hợp này, giữ thay đổi $s_gd_g$ của lần thử đã thắng ở §3.5 trên $S_V$, bỏ đầu dò, sinh rollout mới rồi chạy cùng GSPO. Giới hạn (12) vẫn tính từ checkpoint trước khởi động. Biến thể này đưa giám sát đáp án trực tiếp vào trọng số ViT. Chạy nó cho cả mask đề xuất và mask đối chứng với cùng ngân sách học cục bộ. Nếu decoder hoàn toàn cắt đường ảnh và không học lại cách đọc, ngay cả biến thể này cũng có thể thất bại.

**Trình tự cho một task**

1. Chốt điểm neo, tính bán kính từ lịch sử và tách ba phần hiệu chuẩn.
2. Thử ViT ở hai chiều chia dữ liệu, xếp hạng bằng (8). Độc lập với bước này, tính (10) trên rollout của checkpoint gốc.
3. Thử lại các tập ViT rút gọn, khóa ứng viên, dùng (9) trên $D_3$ đúng một lần. Ghép ticket Text bằng ngân sách còn lại.
4. Học với cấu hình đã đăng ký trước cho toàn bộ chuỗi task. Không đổi cấu hình theo kết quả từng task.
5. Đo (11), cập nhật thống kê rồi xóa dữ liệu hiệu chuẩn, rollout, đầu dò và mọi bản sao tạm. Chuyển checkpoint và các thống kê theo nhóm sang task kế tiếp.

**Chi phí.** Với ba khởi tạo và hai chiều chia, cần sáu lần thử toàn ViT và $6M$ lượt tính gradient trên phần xếp hạng, cộng tối đa ba lần thử rút gọn cho mỗi mức ngân sách dương. Mỗi lượt tính điểm đồng thời cho mọi nhóm. Có thể chạy tuần tự và lưu riêng phần thay đổi của từng ứng viên. Phải tính cả chi phí fit lại đầu dò, lưu ứng viên tạm, sinh rollout và đo lịch sử. Bộ nhớ tăng thêm tồn tại qua các task chỉ gồm một số vô hướng cho mỗi nhóm, tổng cộng $O(|\mathcal G_V|+|\mathcal G_L|)$. Không lưu ảnh, token, đặc trưng hay mẫu sinh cũ.

## 4. Thiết kế thực nghiệm

Thí nghiệm quyết định là **thay nhóm có kiểm soát trong cùng một VLM**. Nếu nhóm bị rollout xếp thấp mà đầu dò đề xuất không giúp VLM trả lời tốt hơn nhóm đối chứng cùng chi phí, điểm đầu dò cao vẫn chưa đủ để biện minh cho phương pháp. Chỉ sau khi kiểm tra mắt xích này mới đánh giá toàn chuỗi học liên tục.

### 4.1. Giao thức và cấu hình xuất phát

Dùng [Qwen3-VL-4B-Instruct](https://arxiv.org/abs/2511.21631) và [MRCL đã hiệu chỉnh](https://huggingface.co/datasets/MaolinLuo/MRCL/blob/main/README.md). Chuỗi tham chiếu gồm MedBookVQA → Navigation → We-Math2.0 → Puzzle → FinMME. Với ViT có DeepStack, đọc token ở các tầng cấp dữ liệu cho từng đường chiếu. Giữ cách chấm RLVR, giải mã và lịch học tham chiếu của [CPO, Phụ lục E](https://arxiv.org/html/2607.04364v4#A5) nhất quán giữa các bộ chọn. Các bộ chấm này chỉ phục vụ RL và đánh giá. Không gọi chúng để tạo nhãn trung gian cho Vision.

Các giá trị dưới đây là **cấu hình thử ban đầu**, chưa có kết quả huấn luyện để xác nhận.

| Thành phần | Lựa chọn dùng chung |
|---|---|
| Ticket | Mỗi nhóm gần 32.768 trọng số, ghép theo thứ tự channel trong tầng. $K$ bằng 1% tổng số trọng số MLP đủ điều kiện. Lưới tỷ lệ Vision là $\{1/8,1/4,1/2,1\}$, luôn cho phép giữ nguyên ViT |
| Hiệu chuẩn | Lấy tối đa 1.536 ảnh gốc thuộc train hiện tại, chia đều ba phần theo cụm, cố định phân hoạch cho mọi phương pháp. Cụm chứa mọi phiên bản của cùng ảnh hoặc bài toán |
| Đầu dò | Hai tầng, chiều 256, bốn attention head. Dùng phép chiếu học được tới không gian embedding đóng băng để tính logit từ vựng. Fit 64 bước cho mỗi đầu đọc, batch 16, lấy mẫu lại nếu cần |
| Thử thay đổi | Tám bước đồng thích nghi, $\rho=0{,}02$, $\epsilon=0{,}1\rho$, $M=4$ điểm tích phân. Kiểm tra $M=8$ trên cùng các đường thử |
| Kiểm tra và lặp | $\delta=0{,}05$, 20.000 lần bootstrap các giá trị loss đã lưu, tối thiểu ba seed huấn luyện ghép cặp. Báo cả kết quả theo từng seed |

Trước khi chạy xác nhận, chốt revision, tham số optimizer, sàn số học, trần sinh rollout, seed và quy tắc xử lý cụm trùng trên một pilot tách biệt. Kiểm tra đầu dò học được một quan hệ ảnh–đáp án đơn giản, GSPO có nhóm advantage khác 0 và mask giữ nguyên trọng số ngoài ticket. Khóa cấu hình cho tất cả task xác nhận. Không dùng điểm test hay kết quả task cũ để chọn checkpoint, chỉnh ngưỡng hoặc chuyển sang biến thể khởi động.

### 4.2. H1 — Độ lệch tín hiệu nằm ở đâu?

**Giả thuyết.** Có những trường hợp xếp hạng Vision theo rollout thiếu thông tin ngay cả khi đã xử lý chênh lệch thang đo và giảm nhiễu lấy mẫu.

- Đo chuẩn gradient theo tọa độ tương đối, tỷ lệ nhóm bằng 0, độ tương đồng top-$k$ và tương quan thứ hạng giữa hai tập prompt cho từng nhánh. Báo riêng prompt có và không có chênh lệch reward trong nhóm. Tăng số rollout trên cùng prompt để xem thứ hạng có ổn định hơn không.
- Giữ prefix cố định và thay ảnh, đo độ lệch phân phối token tại từng vị trí. Đối chiếu mức phụ thuộc ảnh với độ dài chuỗi, mức thưởng và độ ổn định của thứ hạng. Không gán sẵn nhãn “token thị giác” theo từ khóa. Đây là phép phân tích hành vi hiện tại, không phải điều kiện chọn ViT.
- Trên cùng ảnh, so sánh đầu dò trước và sau các đường chiếu, rồi thử riêng ViT, projector và LLM với ngân sách chung khả thi. Nếu tín hiệu đã đọc tốt trước merger, suy giảm sau merger và cập nhật riêng projector giải quyết được lỗi, đó là bằng chứng cho nút thắt ở giao diện.

Đối chứng tối thiểu gồm xếp hạng toàn mô hình theo chuẩn gradient, chuẩn hóa theo tầng, xếp hạng riêng từng nhánh bằng (10) và tăng số rollout đến cùng chi phí hiệu chuẩn. Chỉ quan sát được gradient nhỏ hoặc không ổn định chưa xác lập điểm mù. H2 kiểm tra giá trị của các nhóm bị xếp thấp.

### 4.3. H2 — Nhóm ViT bị bỏ sót có thực sự giúp VLM học?

Tại một checkpoint, xếp hạng mọi nhóm Vision bằng (8) và bằng (10) áp dụng cho ViT. Dùng các phân vị **trong cùng tầng** để tách hiệu ứng vị trí. Đăng ký trước vùng bất đồng gồm nhóm thuộc nửa dưới theo rollout, thuộc 10% cao nhất theo (8) và có điểm (8) dương. Ghi riêng nhóm có gradient rollout bằng 0 trên cả hai phần. Nếu tập bất đồng rỗng, báo tỷ lệ bao phủ bằng 0, không nới ngưỡng sau khi xem kết quả.

**Can thiệp.** Giữ nguyên checkpoint, ticket Text và phần chung của ticket Vision. Với mỗi cụm nhóm bất đồng, tạo ba phương án điền cùng số trọng số vào chỗ trống.

| Phương án | Nhóm điền vào cùng vị trí ngân sách |
|---|---|
| A | Nhóm ViT mà đầu dò xếp cao và rollout xếp thấp |
| B | Nhóm cùng tầng, cùng chi phí, gần nhất về điểm rollout và độ nhạy lịch sử, được chọn ngẫu nhiên trong tập ghép phù hợp có điểm (8) thấp |
| C | Nhóm được rollout xếp cao nhất còn khả dụng cùng tầng và chi phí |

Khóa cách ghép trước khi học, báo số nhóm không ghép được. Các phương án cùng dùng ảnh train, seed, số bước và chế độ giải mã. Khi kiểm tra biến thể khởi động, chạy lại §3.3 cho từng mask với cùng số lần thử và cùng quy tắc chọn khởi tạo, kể cả B và C. Đánh giá bằng câu trả lời **sinh tự do** trên tập riêng chưa tham gia chọn nhóm. Đo thêm $G$ trên tập này để nối kết thay đổi đầu dò với thay đổi hành vi. Không dùng $D_3$ để báo hiệu quả sau lựa chọn.

Đại lượng chính là chênh lệch mức tăng điểm task mới giữa A và B. A thắng B cho thấy tín hiệu cục bộ phân biệt được nhóm hữu ích **bên trong** vùng rollout cho điểm thấp. So A với C cho biết lợi ích thực tế của việc nhường chỗ cho những nhóm đó. Nếu A chỉ thắng B, chưa có cơ sở khẳng định nên thay nhóm đầu bảng của rollout.

Gọi $\Delta_{\rm RL}$ và $\Delta_{\rm warm}$ là chênh lệch A trừ B ở hai chế độ cập nhật. Báo cả $\Delta_{\rm warm}-\Delta_{\rm RL}$ để kiểm tra mức độ phụ thuộc của bộ chọn vào bước khởi động. Sử dụng khoảng tin cậy ghép cặp ở §4.5 cho từng so sánh đã đăng ký. Khi khoảng chứa 0, coi kết quả là chưa phân định được. Nếu lợi ích chỉ có ở biến thể khởi động, kết luận phải gắn với việc bổ sung bước học có giám sát.

**Đối chứng cho chính tín hiệu.** Lặp lại với các bộ chọn sau, cùng số trọng số mỗi nhánh.

- Dùng gradient cross-entropy của đáp án đúng qua toàn VLM. Đối chứng này nhận cùng $(I,Q,A)$ để tách lợi thế biết đáp án khỏi lợi thế có đường đọc độc lập.
- Dùng gradient của đầu dò tại ViT ban đầu, rồi lần lượt thêm bước thích nghi, khởi tạo có nhiễu và học lại đầu dò. So sánh tích phân (6) với một gradient tại điểm neo, nhiễu thuần túy và mask ngẫu nhiên cùng tầng.
- Bỏ $Q$ khỏi đầu dò hoặc hoán đổi đáp án giữa các ảnh trước khi hiệu chuẩn. Kiểm tra các bộ câu hỏi khác nhau trên cùng ảnh khi có sẵn. Nếu thứ hạng không đổi khi đổi yêu cầu, cần xem lại vai trò của điều kiện theo câu hỏi.
- Trên một tập con xác định trước, bỏ riêng một nhóm khỏi ticket, học lại từ cùng điểm neo và đo chênh lệch ngoài mẫu. So với thứ tự (8) để kiểm tra sai số do tương tác giữa các nhóm.

### 4.4. H3 — Bảo vệ biểu diễn ảnh có làm giảm quên ở cùng mức học mới?

Đầu tiên, chạy các nhánh ViT-only, projector-only và LLM-only từ cùng checkpoint, khớp số trọng số và chuẩn bước tương đối trong phạm vi khả thi. Đo mức thay đổi token ảnh cũ, thay đổi phân phối đầu ra và mức giảm điểm theo từng loại câu hỏi trên ảnh cũ. So sánh ở **cùng mức tiến bộ trên task mới** bằng đường cong theo ngân sách cập nhật. Nếu các đường không có miền chồng nhau, báo riêng thay vì ngoại suy. ViT cố định hiển nhiên giữ nguyên token ảnh, nhưng điều đó chưa đo được việc LLM còn sử dụng chúng hay không.

Sau đó chạy chuỗi đầy đủ. So sánh GSPO không giới hạn nhóm, CPO theo cấu hình tham chiếu, LLM-only, mask ngẫu nhiên và mask rollout với cùng ngân sách, cùng quy tắc bảo vệ. Với bộ chọn đề xuất, lần lượt dùng bán kính chung, bán kính theo $\Omega^\pi$ và đầy đủ (12). Thêm đối chứng thu nhỏ đồng đều sao cho chuẩn dịch chuyển thực gần bằng cấu hình đầy đủ. Điều này kiểm tra liệu chọn đúng nhóm cần bảo vệ có tốt hơn giảm đồng loạt bước học.

Gọi $a_{t,j}$ là điểm test task $j$ sau task $t$, $a_{0,j}$ là điểm ban đầu. Với $T$ task, báo

$$
\mathrm{Final}=\frac1T\sum_{j=1}^T a_{T,j},\qquad
\mathrm{Learn}=\frac1T\sum_{j=1}^T(a_{j,j}-a_{j-1,j}),\qquad
\mathrm{Forget}=\frac1{T-1}\sum_{j<T}(a_{j,j}-a_{T,j}).
\tag{13}
$$

Giữ dấu âm khi có chuyển giao ngược tích cực. Báo cả ma trận $a_{t,j}$ để phân biệt quên ít với học được ít. Một bộ đánh giá độc lập có thể lưu đầu dò và đặc trưng trên tập đánh giá cũ để đo mức trôi, khả năng đọc bằng đầu dò cũ và mức hồi phục sau khi học lại đầu dò trên phần đánh giá tách riêng. Không chuyển các đại lượng này về thuật toán học. Nếu đầu dò cũ giảm nhưng học lại phục hồi và điểm hành vi ổn định, chưa có cơ sở kết luận thông tin thị giác đã mất.

### 4.5. Kiểm chứng tính tổng quát và chi phí

**Cùng quy tắc trên task mới.** Giữ nguyên toàn bộ hàm nhận $(I,Q,A)$, cách lấy token ảnh, lưới ngân sách, giới hạn cập nhật và phép kiểm tra (9). Đổi tên và thứ tự các task không được đổi đường chạy của bộ chọn khi đầu vào, lịch sử và seed được giữ nguyên. Có thể thay đổi ticket sau khi hiệu chuẩn trên train của task mới. Đây là chuyển giao **quy tắc chọn**, không đòi hỏi một mask cố định dùng tốt cho mọi task.

**Ba phép thử ngoài điều kiện phát triển.** Tách ảnh gốc và họ mẫu câu hỏi giữa hiệu chuẩn và đánh giá. Giữ lại trọn một họ task khỏi mọi lựa chọn siêu tham số, chỉ mở train khi đến lượt học. Sau đó lặp chuỗi theo thứ tự đảo và kiểm tra thêm một bộ VQA độc lập có dạng đáp án khác. Lặp lại trên một backbone có giao diện thị giác khác để tách ảnh hưởng của kiến trúc khỏi ảnh hưởng của miền dữ liệu. Chỉ thay ánh xạ tới các tensor thực sự đi vào decoder và tokenizer gốc của backbone. Báo riêng từng họ, kể cả trường hợp phương pháp luôn chọn ViT rỗng.

**Công bằng về tài nguyên.** Báo hai chế độ so sánh, một chế độ khớp số bước RL và số tham số thực sự mở, chế độ còn lại khớp tổng GPU-giờ kể cả hiệu chuẩn. Cho phép đối chứng rollout dùng chi phí dư để lấy thêm mẫu. Báo thời gian, bộ nhớ đỉnh, số token sinh, số lượt lan truyền qua ViT, tỷ lệ task mở ViT và ngân sách thực mỗi nhánh. Không suy ra tiết kiệm tính toán chỉ từ số trọng số được cập nhật.

**Độ bất định.** Ghép kết quả theo cùng seed, checkpoint và ảnh đánh giá. Báo khoảng tin cậy 95% cho chênh lệch ghép cặp, lấy mẫu lại theo seed và cụm ảnh, trình bày cả từng lần chạy khi số seed nhỏ. Tách hiệu ứng theo từng task và thứ tự học. Khoảng tin cậy trên ảnh trong một benchmark không bảo đảm hiệu quả trên một họ task chưa quan sát.

## 5. Điều kiện để chấp nhận hoặc thu hẹp kết luận

| Quan sát | Kết luận có thể bảo vệ |
|---|---|
| Chuẩn hóa hoặc tăng rollout đạt cùng hiệu quả với cùng chi phí | Bằng chứng chủ yếu ủng hộ vấn đề thang đo hoặc phương sai. Chưa cần một đường hiệu chuẩn mới |
| $G_m$ tăng nhưng VLM sinh tự do không tiến bộ sau thay nhóm | Đặc trưng dễ đọc hơn với đầu dò. Chưa chứng minh giá trị của ticket đối với chính sách |
| A thắng B và C dưới GSPO thuần, lặp lại trên họ task giữ lại | Có bằng chứng bộ chọn tìm được nhóm hữu ích bị rollout bỏ sót, với lợi ích thực ở ngân sách cố định |
| A chỉ thắng khi giữ bước khởi động thị giác | Cần cả lựa chọn và cập nhật cục bộ trong điều kiện đã thử. Không quy toàn bộ hiệu quả cho mask |
| Thêm $\Omega^Z$ chỉ giảm trôi embedding, hoặc chỉ giảm quên khi học mới kém đi | Chưa chứng minh bảo toàn tốt hơn ở cùng mức tiếp thu |
| Hiệu quả biến mất khi đổi mẫu câu hỏi, nguồn ảnh hoặc backbone | Thu hẹp tuyên bố vào điều kiện đã kiểm chứng, kiểm tra shortcut và khả năng của đầu dò |

**Giới hạn nhận diện.** Hai đặc trưng luôn đồng xuất hiện với cùng đáp án có thể cho kết quả bằng nhau ở mọi phép thử trên phân phối hiện có. Nếu màu nền luôn đi cùng ký hiệu cần đọc, thay toàn ảnh có thể làm mất cả hai. (9) khi đó chưa cho biết mô hình đã học màu nền hay ký hiệu. Muốn phân biệt, cần đánh giá trên những ảnh mà hai yếu tố thay đổi độc lập. Tương tự, một đáp án đòi hỏi suy luận vượt khả năng của đầu dò có thể làm một cải thiện cảm nhận thật sự không hiện lên trong loss. Việc chọn ticket rỗng có thể là âm tính giả.

**Kết luận nghiên cứu.** Điểm cần chứng minh là có thể phát hiện một phần năng lực thị giác đáng cập nhật **trước khi hành vi sinh văn bản hiện tại cho thấy mô hình đang sử dụng năng lực ấy**. Cùng sự bất đối xứng về độ phủ giám sát cũng giải thích vì sao cần kiểm tra trực tiếp rủi ro đối với biểu diễn ảnh cũ. Hai tuyên bố được kiểm chứng riêng bằng can thiệp thay nhóm và phép so sánh mức quên ở cùng độ tiếp thu. Không tuyên bố một bộ chọn có thể nhận diện mọi đặc trưng từ đáp án cuối hoặc ViT luôn gây quên nhiều hơn LLM.
