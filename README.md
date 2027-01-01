# Kịch bản trình bày Paper MATC (Modality-Aware Ticket Calibration)

[Hướng dẫn chạy từ A đến Z](guide/run_guide.md)

---

## 1. Bối cảnh & Research Gap: Bất đối xứng trong Continual VLM RLVR

Trong Continual Learning (CL) không lưu dữ liệu cũ (*replay-free*) cho VLM dưới RLVR, một thực hành rất phổ biến là **đóng băng (freeze) toàn bộ ViT** và chỉ huấn luyện LLM, bởi vì mở ViT theo cách thông thường có thể gây quên (*catastrophic forgetting*) nặng hơn so với chỉ cập nhật LLM.

Tuy nhiên, dù phần Vision đã được pretrain và align tốt với ngôn ngữ, khi gặp task mới chứa những **chi tiết thị giác đặc trưng cục bộ** mà ViT gốc phân biệt chưa tốt (như ký hiệu hình học tinh vi, chữ nhỏ trong ảnh, đặc trưng ảnh y khoa hay thuộc tính tổ hợp mới), việc đóng băng ViT có thể tạo ra một **trần thích nghi cứng**. Chẳng hạn, nếu ViT mã hóa hai ký hiệu khác nhau thành cùng một biểu diễn ảnh thì dù có mở toàn bộ LLM, với cùng một câu hỏi, LLM cũng không có cách nào phân biệt được hai ký hiệu đó.

Đi sâu vào bài toán này thì có một nghịch lý rất thú vị.
* **Nhánh Vision cần chọn lọc tham số khắt khe nhất:** Một bức ảnh chứa mật độ thông tin rất dày đặc (đồng thời vật thể, chữ viết, màu sắc, hình học, bố cục không gian), và ViT vốn **đã được pretrain tương đối tốt** để mã hóa toàn bộ thông tin đó *độc lập với câu hỏi* thành biểu diễn dùng chung cho mọi task. Trong khi đó, câu hỏi ở task mới chỉ giám sát một lát cắt rất nhỏ. Vì phần lớn năng lực thị giác nền đã tốt sẵn và được chia sẻ chung, mọi cập nhật thiếu chọn lọc rất dễ làm xê dịch các chiều biểu diễn không được hỏi tới ($\Pi_\perp$), phá vỡ kiến thức nền đã pretrain và gây quên dây chuyền sang toàn bộ các task cũ. Chính vì vậy, nhánh Vision đòi hỏi sự **chọn lọc thông tin và tham số cực kỳ khắt khe** (chỉ tinh chỉnh đúng lát cắt cục bộ đang thiếu).
* **Nhưng nhánh Vision lại nhận tín hiệu học kém tin cậy nhất:** Trong RLVR, toàn bộ chuỗi suy luận (CoT) và phần thưởng đều nằm ở đầu Text, kéo theo hai tầng suy biến của tín hiệu trước khi chạm tới ViT:
  1. *Lan truyền ngược xa và suy hao tín hiệu:* Để quay về ViT, gradient phải truyền ngược qua các tầng giải mã của LLM và khối chiếu (projector). Đến được ViT thì gradient có thể đã rất nhỏ, lệch thang đo và nhiễu hơn so với gradient ở các trọng số nằm sát đầu ra Text.
  2. *Bất đối xứng thông tin ở cấp token:* Trong một chuỗi CoT dài hàng trăm token, có khi **chỉ một số ít text token thực sự truy cập vào không gian biểu diễn ảnh** (tại những bước đọc hình, đọc chữ hay đối chiếu chi tiết thị giác). Phần lớn các token còn lại là lập luận ngôn ngữ hoặc biến đổi ký hiệu thuần văn bản. Nếu cộng dồn gradient từ hàng trăm token ít phụ thuộc vào ảnh, phần nhiễu từ các token này có thể **pha loãng tín hiệu thật** từ đúng vài token đọc ảnh, kéo tụt tỷ số tín hiệu trên nhiễu (SNR).
* **Hệ quả dưới bộ tối ưu Adam:** Khi tỷ số tín hiệu trên nhiễu (SNR $\rho$) rất thấp, gradient trung bình có thể gần bằng $0$, nhưng sau khi Adam chuẩn hóa, bước nhảy ở từng batch vẫn có thể lớn. Thành ra mô hình có thể **học mới chẳng được bao nhiêu nhưng lại đẩy trôi biểu diễn ảnh cũ** — tệ hơn cả việc đóng băng ViT.
* **Điểm mù ở đầu task mới:** Gradient ở đầu task còn bị lọc qua cách đọc ảnh *cũ* của LLM. Do đó, các kênh đang giữ đặc trưng của task cũ (không bị hỏi tới) lẫn các kênh tiềm ẩn cần cho task mới (nhưng LLM chưa biết chú ý tới) đều có thể cho gradient gần bằng $0$. Nếu chỉ rollout một lượt ở đầu task để chọn ticket thì rất dễ bỏ sót cả **kênh cần học** lẫn **kênh cần bảo vệ**.

---

## 2. Phương pháp đề xuất — MATC (Modality-Aware Ticket Calibration)

![MATC lấy mẫu rollout, xác định token nhạy với ảnh, lan truyền ngược về ViT rồi xếp hạng các kênh và kiểm định ticket](paper/assets/matc/overview.png)

Nếu LLM chưa biết cách đọc những gì ViT đã nhìn thấy thì cứ để LLM học trước. Trong 15% số bước đầu mỗi task, ta khóa ViT và train toàn bộ LLM trên cả ảnh lẫn câu hỏi. Đây là các bước train thật của task.

Đến đây mới có ba việc cần giải quyết. **Mở kênh nào của ViT thì có lợi cho task mới? Mở những kênh đó dễ làm quên cái gì? Và nếu cứ tiếp tục train LLM thì liệu có đạt được mức cải thiện tương tự hay không?**

### 2.1. Đóng góp 1 — Từ rollout, xác định kênh nào của ViT đáng cập nhật

Ta muốn chọn đúng một số ít tham số của ViT để tinh chỉnh. Khó ở chỗ sau mỗi rollout, ta chỉ có điểm của cả câu trả lời. Từ một con số đó, làm sao lần ngược về đúng hàng trong ma trận MLP của ViT?

**Đầu tiên, rollout trên model vừa học xong 15% số bước đầu.** Với mỗi ảnh và câu hỏi trong tập calibration, ta cho model sinh $G=8$ câu trả lời. Câu thứ $s$ nhận reward $r_s$. So với các câu còn lại của cùng câu hỏi, nó tốt hơn hay kém hơn bao nhiêu?

$$
A_s=\frac{r_s-\bar r}{\operatorname{sd}(r)+10^{-4}}
$$

Trong cùng một câu, tất cả token đều nhận chung advantage $A_s$. Nhưng mức độ cần nhìn ảnh ở từng token lại rất khác nhau.

**Đến token nào thì LLM còn cần nhìn ảnh?** Quay lại hình overview, để đọc được góc B là $70^\circ$, góc C là $30^\circ$, LLM phải nhìn vào hình. Nhưng một khi đã viết ra cả hai số rồi thì đến bước cộng, LLM có thể chỉ cần đọc lại phần text vừa sinh.

Ta giữ nguyên câu hỏi và phần trả lời đã sinh trước token đang xét. Chấm lại chính token đó với biểu diễn ảnh thật $Z$, rồi chạy thêm một lượt forward sau khi thay các vector ảnh bằng vector trung bình theo không gian $\bar Z$. Xác suất sinh token thay đổi càng nhiều thì ta càng có cơ sở cho rằng LLM vẫn đang dựa vào chi tiết ảnh ở vị trí này.

$$
\delta_{sk}=\left|\log p_{sk}(Z)-\log p_{sk}(\bar Z)\right|
$$

Ở đây $s$ là câu trả lời, $k$ là vị trí trong câu. Có câu đọc góc B trước, có câu đọc góc C trước. Thậm chí cùng một con số, lần đầu LLM phải nhìn ảnh để đọc, lần sau chỉ việc chép lại. Vì vậy **mỗi vị trí trong mỗi câu có một độ nhạy riêng**.

Ta dùng trọng số mềm. Gọi $T_s$ là độ dài câu thứ $s$, $N=\sum_s T_s$ là tổng số token trong nhóm 8 câu. Đặt $d_{sk}=\min(\delta_{sk},5)$ để chặn ảnh hưởng của những giá trị quá lớn rồi chuẩn hóa trên cả nhóm.

$$
w_{sk}^{\mathrm{raw}}=1,\qquad
 w_{sk}^{\mathrm{vis}}=\frac{N d_{sk}}{10^{-8}+\sum_{s',k'}d_{s'k'}}
$$

Ta vẫn giữ cách chấm đều trên mọi token (raw) vì sau khi làm phẳng ảnh, một số thông tin thị giác có thể vẫn còn.

**Từ token nhạy với ảnh, lần ngược về kênh nào của ViT?** Xét một lớp MLP trong ViT. Hàng thứ $i$ của $W_{\rm in}$ cùng bias quyết định kênh đó kích hoạt mạnh đến đâu. Cột thứ $i$ của $W_{\rm out}$ quyết định nó ghi gì trở lại biểu diễn ảnh. Ta gom cả ba thành một kênh.

$$
v_i=\big(W_{\rm in}[i,:],\,b_{{\rm in},i},\,W_{\rm out}[:,i]\big)
$$

Bây giờ xét riêng kênh $i$. Dù câu trả lời dài hay ngắn, đọc góc nào trước, ta đều tính được thay đổi kênh này ảnh hưởng thế nào đến xác suất sinh từng token. Đó là lý do ta gộp được tín hiệu từ cả 8 câu dù các token nhạy với ảnh nằm ở những vị trí khác nhau.

$$
g_i^q=-\frac1G\sum_{s=1}^G\frac{A_s}{T_s}
 \sum_{k=1}^{T_s}w_{sk}^q\nabla_{v_i}\log p_{sk}(Z)
$$

Giữ cố định advantage và trọng số token rồi backward trên ảnh thật, qua LLM và projector về ViT. Với $q=\mathrm{raw}$ ta chấm đều, với $q=\mathrm{vis}$ ta nhấn mạnh các token nhạy với ảnh. **Đến đây ta mới có hai gradient để chấm kênh. ViT vẫn chưa đổi trọng số.**

**Một kênh có gradient lớn trên nhóm ảnh này thì sang nhóm ảnh khác có còn giúp được không?** Ta chia tập ảnh calibration thành hai nửa $A,B$. Trên $A$, dùng gradient thông thường để ước lượng bước nhảy Adam của kênh $i$. Đem bước nhảy đó sang $B$ để chấm mức giảm loss dự kiến. Đổi vai hai nửa rồi lấy trung bình.

$$
S_i^q=-\frac{
 \langle\bar g^q_{i,A},\bar u_{i,B}\rangle+
 \langle\bar g^q_{i,B},\bar u_{i,A}\rangle}{2c_i}
$$

$\bar u$ là bước nhảy dự kiến trung bình, $\bar g$ là gradient trung bình và $c_i$ là số tham số của kênh. Điểm mấu chốt là **cùng một bước nhảy, ta chấm hai lần**. Kênh nào giúp nhiều ở đúng những vị trí nhạy với ảnh có thể được đẩy lên trong bảng xếp hạng vis.

### 2.2. Đóng góp 2 — Chọn ticket sao cho ít ảnh hưởng đến kiến thức cũ

Giờ ta đã ước lượng được mở kênh nào thì có lợi cho task mới. Nhưng nếu một kênh đang giữ đặc trưng quan trọng của task cũ, làm sao biết được khi trong tay đã hết ảnh và câu hỏi cũ?

**Trước khi bỏ dữ liệu của mỗi task**, ta lưu lại hai đại lượng trên Vision.

* $\Omega^\pi_{ij}$ đo độ nhạy của các câu trả lời cũ với tham số $j$ trong kênh $i$, ước lượng từ bình phương gradient log-xác suất của cả câu. Nếu các câu hỏi trước đây ít khi hỏi tới một chi tiết thì đại lượng này có thể rất nhỏ.
* $\Omega^Z_i$ đo trực tiếp việc thay đổi kênh $i$ có thể làm dịch chuyển biểu diễn ảnh đã chuẩn hóa bao nhiêu. Ta ước lượng độ nhạy Jacobian bằng phép chiếu ngẫu nhiên Rademacher, chỉ lưu một số cho mỗi kênh. Ngay từ task đầu, ta đã có thể đo đại lượng này trên model pretrained với ảnh train của task đầu tiên.

Một kênh rất nhạy nhưng bước nhảy dự kiến rất nhỏ thì ảnh hưởng cũng có thể nhỏ. Vì vậy ta nhân từng độ nhạy với trung bình bình phương bước nhảy dự kiến rồi mới cộng lại.

$$
C_i=\frac{1}{2c_i}\sum_{j=1}^{c_i}
  (\Omega^\pi_{ij}+\Omega^Z_i)\,\overline{u_{ij}^2}
$$

**Vậy cuối cùng lấy những hàng nào?** Chuẩn hóa riêng Gain và Cost theo trung vị các giá trị dương. Chỉ xét các kênh có Gain dương rồi xếp hạng theo

$$
H_i^q=\widetilde S_i^q-\widetilde C_i,\qquad S_i^q>0
$$

Trong từng layer ta lấy từ trên xuống cho đến khi hết hạn mức. Trên backbone 4B, tổng ngân sách cho mỗi ticket vào khoảng 14,46 triệu tham số MLP của ViT. Ta có tối đa hai ticket khác nhau, một từ raw, một từ vis.

### 2.3. Đóng góp 3 — Quyết định có đáng mở Vision hay không

Giả sử sau 4 bước train chung, độ chính xác tăng 2 điểm phần trăm. Nhưng nếu chỉ train tiếp LLM cũng tăng được 2 điểm thì mở ViT để làm gì?

**Cho các nhánh xuất phát từ cùng checkpoint**, cùng trạng thái Adam của LLM và cùng 4 batch đã rollout sẵn. Một nhánh tiếp tục train Full Text. Mỗi ticket được đề xuất có một nhánh train toàn bộ LLM cùng ticket đó. Tất cả đều dùng loss GSPO thông thường.

Sau 4 bước, cho từng nhánh sinh câu trả lời mới trên cùng tập ảnh giữ riêng. Với ảnh $b$, gọi $d_b$ là điểm trung bình của nhánh mở ticket trừ điểm của nhánh Full Text. Ta muốn biết lợi thế này có lặp lại trên nhiều ảnh hay chỉ đến từ một vài ảnh.

$$
E=\tfrac14\sum_{\beta\in\{1/4,1/2,3/4,1\}}
                      \prod_{b=1}^{n}(1+\beta d_b)
$$

Ảnh nào hai nhánh hòa nhau thì thừa số bằng 1. Ảnh nào mở Vision có lợi thì thừa số lớn hơn 1, thua thì nhỏ hơn 1. Với $M$ ticket khác nhau, điều kiện để qua gate là $E\ge M/0.05$ và mức tăng trung bình trên 0,5 điểm phần trăm. Trong số các ticket qua gate và cách mức tăng tốt nhất tối đa 0,5 điểm, ta ưu tiên ticket có tổng Cost thấp nhất.

**Chọn xong thì train thế nào?** Giữ luôn trọng số và trạng thái optimizer sau 4 bước của nhánh được chọn. Đưa ảnh calibration và gate trở lại tập train. Toàn bộ LLM tiếp tục học. Ở ViT, optimizer chỉ cập nhật đúng các hàng, bias và cột thuộc ticket đã qua gate. Các kênh còn lại vẫn chạy forward nhưng bị khóa khi cập nhật. Nếu không ticket nào qua gate thì ViT đóng băng đến hết task. Sang task mới ta chọn lại.

Gate chỉ thấy lợi ích sau 4 bước.

---

## 3. Chốt lại 3 đóng góp cốt lõi của paper

1. Từ những token nhạy với ảnh trong từng rollout, lần ngược về các kênh ViT có khả năng giúp học task mới trên nhiều ảnh.
2. Dùng độ nhạy của câu trả lời cũ và của chính biểu diễn ảnh để chọn ticket khi không còn dữ liệu cũ.
3. Đo xem mở ticket đó giúp thêm được bao nhiêu so với dùng cùng số bước để train tiếp toàn bộ LLM.

## 4. Thực nghiệm — [MRCL trên Qwen3-VL-4B (%)](https://github.com/MaolinLuo/CPO/blob/3f1b69fe3dc1610b29c4413cca39813384a07f9c/assets/qwen3-vl-4b-mrcl.png)

| Method | MedBook | Navigation | We-Math2 | Puzzle | FinMME | MFT ↑ | MFN ↑ | MTA ↑ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-shot¹ | 57.39 | 3.31 | 35.38 | 36.00 | 41.60 | – | – | 34.74 |
| Full SFT | 52.12 | 5.70 | 37.37 | 71.75 | 34.55 | 62.77 | 40.30 | 50.20 |
| Zero-shot² | 48.73 | 20.77 | 39.06 | 24.75 | 38.95 | – | – | 34.45 |
| GRPO* | 58.23 | 32.72 | 62.20 | 60.25 | 47.35 | 58.67 | 52.15 | 55.06 |
| GRPO | 60.61 | 15.26 | 56.21 | 66.50 | 43.70 | 59.34 | 48.46 | 51.85 |
| Dr.GRPO | 54.84 | 11.03 | 56.03 | 58.75 | 42.85 | 55.29 | 44.70 | 50.07 |
| GSPO | 58.40 | 43.20 | 48.82 | 83.25 | 46.00 | 70.07 | 55.93 | 61.82 |
| CPO | 68.93 | 73.71 | 65.66 | 78.50 | 49.80 | 69.73 | 67.32 | 67.69 |
| Ours | – | – | – | – | – | – | – | – |
