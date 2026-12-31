# Phản biện V6 theo tiêu chí ICML — Mở trễ có dự báo được cặp học chung tốt?

*Đối tượng đánh giá là [proposal V6](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md). Các kết quả toán học dưới đây được suy ra từ mô hình trong proposal. Các ví dụ số dùng gradient kỳ vọng chính xác.*

## 1. Nhận định của reviewer

**Ý tưởng cốt lõi đã đủ tốt để làm thí nghiệm. Tôi sẽ giữ hướng nghiên cứu này.** V6 xác định đúng một giới hạn của rollout calibration. Khi LLM chưa biết sử dụng một đặc trưng ảnh, gradient nhỏ ở ViT có thể phản ánh cách LLM đang đọc ảnh. Khi ViT chưa tạo được đặc trưng đó, gradient của nhóm Text tương ứng cũng có thể ít thông tin. Việc chủ động thay đối tác ngoài mask tạo ra quan sát mà hiệu chuẩn lặp lại trên cùng quỹ đạo có thể thiếu. Đây là đóng góp tiềm năng đáng kiểm chứng.

**Điểm còn thiếu quan trọng nhất là khả năng giữ lại cặp tốt qua vòng đề cử.** V6 yêu cầu ứng viên trả lời hai câu hỏi khác nhau.

- Khi Text thay đổi trước một bước, nhóm Vision nào trở nên đáng mở hơn so với nhóm gốc?
- Nếu Vision được cập nhật từ đầu và có thể tác động ngược lại Text, cặp nào mang lại reward cao nhất sau $H$ bước?

[Phương trình (6)](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L114) giải thích vì sao một nhóm đang im lặng có thể trở nên hữu ích. [Phương trình (11)](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L234) dùng phản ứng đó để so các cặp. [Bốn lượt xác nhận](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L265) chỉ xem xét một cặp được đề cử cùng ba phương án đối chứng. Nếu đề cử sai, dù xác nhận bằng reward kỳ vọng chính xác cũng có thể bỏ lỡ cặp tốt nhất.

V6 đã thừa nhận giới hạn này. Điều cần bổ sung là một điều kiện cho biết khi nào nên kỳ vọng hai thứ hạng gần nhau và một phép thử trực tiếp xem điều kiện ấy có giá trị thực nghiệm không.

## 2. Khi nào mở trễ có cơ sở?

**Trường hợp mạnh nhất.** Nếu nhóm Vision nhận tín hiệu có bước cập nhật đầu đúng bằng 0 dù được mở, việc giữ nó đóng băng ở bước đầu không thay đổi trọng số. Với cùng trạng thái optimizer và cùng bước ở các nhóm khác, hai quỹ đạo trùng nhau qua bước hai. Lúc này sai khác giữa $Q$ và lợi ích thêm nhóm chỉ còn phần dư Taylor ở (9). Để suy ra kết luận cho tương tác bốn ô, phải kiểm tra cả nhóm Vision gốc dùng làm đối chứng. Gradient bằng 0 của riêng ứng viên chưa đủ. Với rollout nhiễu, gradient kỳ vọng bằng 0 cũng chưa chắc cho bước optimizer thực bằng 0.

**Trường hợp đáng quan tâm hơn.** Gradient Vision có thể nhỏ nhưng đã có hướng. Khi học đồng thời, ngay bước đầu nhóm Vision có thể hỗ trợ hoặc cản trở hướng mà Text sắp làm lộ ra. Mở trễ bỏ qua bước này. Lịch học dài hơn còn cho Vision nhiều cơ hội thay đổi cách Text học. Hai hiệu ứng ấy không nhất thiết giữ nguyên tỷ lệ.

Có thể lượng hóa trực giác này ngay từ (7) của V6. Xét chiều Text → Vision, với cùng giả thiết gradient ascent xác định, bước nhỏ, tiền điều kiện cố định tách khối và $H$ cố định. Gọi $S_i$ là phần chung cộng lựa chọn Text $i$, còn $j$ là lựa chọn Vision. Giả sử cả lựa chọn Vision gốc và thay thế đều thỏa $p_j=\eta b_j$, với $b_j$ bị chặn. Đặt

$$
c_{j|i}=K_{jS_i}P_{S_i}p_{S_i},\qquad
\Delta f=f_{1|1}-f_{0|1}-f_{1|0}+f_{0|0}.
$$

Dùng $\langle u,v\rangle_j=u^\top P_jv$ và đặt

$$
A=\Delta\langle b_j,c_{j|i}\rangle_j,\qquad
D=\Delta\|c_{j|i}\|_j^2.
$$

$A$ đo sự thay đổi về độ cùng hướng giữa tín hiệu sẵn có và tín hiệu mới. $D$ đo sự thay đổi về cường độ bình phương của tín hiệu mới. Cả hai là hiệu số trên bốn ô nên đều có thể âm.

Với ký hiệu này, tôi thu được

$$
\begin{aligned}
R^{T\to V}
&=\eta^3(3A+2D)+O(\eta^4),\\
I_H
&=\frac{H(2H-1)}{3}\eta^3\big[3A+(H-1)D\big]+O_H(\eta^4).
\end{aligned}
$$

*Kiểm tra.* Khi Vision bị giữ lại ở bước đầu, bước Vision dự kiến ở bước hai là $\eta^2P_j(b_j+c_{j|i})+O(\eta^3)$. Gradient dùng để chấm tại điểm sau hai bước của $S_i$ là $\eta(b_j+2c_{j|i})+O(\eta^2)$. Nhân hai biểu thức trong (8) rồi lấy $\Delta$ cho dòng đầu. Với học chung từ đầu, áp dụng (7) cho từng ô rồi lấy $\Delta$. Giá trị khi chỉ học $S_i$ và hạng chỉ phụ thuộc $b_j$ đều triệt tiêu, cho dòng hai.

Ba hệ quả liên quan trực tiếp tới V6.

- **Nếu tín hiệu Vision ban đầu bằng 0 ở cả hai lựa chọn**, $A=0$. Khi đó $I_H$ tỷ lệ thuận với điểm theo chiều Text → Vision ở bậc dẫn đầu với $H\ge2$. Thứ hạng tương tác được giữ khi khoảng cách đủ lớn so với phần dư.
- **Nếu tín hiệu chỉ gần 0**, điểm mở trễ đặt trọng số 2 cho $D$, còn học chung đặt trọng số $H-1$. Sau hai bước, điểm mở trễ có thể coi trọng quá mức cường độ tín hiệu vừa xuất hiện. Ở $H=4$ của pilot, nó có thể đánh giá thấp thành phần này. Sai khác cùng bậc với tín hiệu cần tìm.
- **Ở $H=3$**, $I_3=5R^{T\to V}+O(\eta^4)$ trong miền giả thiết này. Đây là một dự đoán có thể kiểm tra từ checkpoint trung gian. Không có lý do suy ra ba bước là tối ưu trên VLM thực.

Kết quả có thể đổi vai hai nhánh khi các giả thiết tương ứng thỏa mãn. Nó chưa bảo đảm cho phép lấy cực đại hai chiều, cho GSPO với Adam, hay cho thứ hạng reward khi các cặp hy sinh lợi ích khác nhau. Đặc biệt, nếu nhóm gốc có gradient mạnh, điều kiện gần 0 trên cả hai lựa chọn nhận tín hiệu cần được xem lại.

## 3. Một phản ví dụ loại được các giải thích cạnh tranh

Giữ một lựa chọn Text mới và ba lựa chọn Vision A, B, C. Ba lựa chọn Vision có cùng gradient ban đầu, cùng số tham số và cùng chi phí bỏ nhóm gốc. Dùng gradient kỳ vọng chính xác. Reward là hàm affine theo từng nhánh khi giữ cố định nhánh kia, nên phép chấm (8) **chính xác** cho lợi ích mở trễ tại bước hai. Lấy điểm lớn nhất giữa hai chiều đúng như V6.

| Cặp với cùng Text mới | Điểm mở trễ lớn nhất | $I_2$ | Lợi ích ròng sau 2 bước | $I_4$ | Lợi ích ròng sau 4 bước |
|---|---:|---:|---:|---:|---:|
| A | 5,00 | **8,01** | **+1,01** | 56,32 | +42,31 |
| B | **6,48** | 6,48 | −0,52 | 91,46 | +77,46 |
| C | 5,92 | −0,09 | −7,09 | **111,56** | **+97,56** |

Tất cả số trong bảng được chia cho $\eta^3$ để dễ đọc, với $\eta=0{,}05$. Lợi ích ròng đo so với cặp gốc. Cả hai thay thế riêng lẻ đều thua cặp gốc.

**Tại $H=2$**, hai lịch dùng cùng số bước. Bộ chọn đề cử B, vòng xác nhận giữ cặp gốc, trong khi A thực sự cải thiện. Sai lệch này xuất hiện ngay khi thay đổi thời điểm mở Vision, dù không có nhiễu, sai số Taylor hay chênh lệch chi phí giữa các đề cử. **Tại $H=4$**, B có ích nhưng vẫn bỏ lỡ C. Cách diễn giải hợp lý là điểm mở trễ có thể giúp tìm ứng viên hữu ích mà không luôn tìm được ứng viên tốt nhất.

**Vì sao 64 cấu hình ở §6 của V6 vẫn đúng?** Trong mỗi cấu hình, chỉ một cặp ngoài mask có tương tác và một phía của cặp ấy bắt đầu với gradient 0. Thay vị trí cặp, đổi chiều và đổi độ mạnh kiểm tra xem có phát hiện được tín hiệu ẩn hay không. Thí nghiệm đó chưa bắt bộ chọn phân biệt nhiều đối tác cùng tạo tín hiệu nhưng có phản hồi khác nhau khi học chung.

### Cách tái lập

Gọi $x_0,x$ là hai lựa chọn Text, $y_0,y_A,y_B,y_C\in\mathbb R^2$ là các lựa chọn Vision. Mở một lựa chọn mỗi nhánh từ gốc 0. Dùng cùng cấu trúc phân loại ảnh nhị phân như §6 của V6 với reward kỳ vọng cục bộ

$$
J=\tfrac12+(1+\eta^2/4)x_0+x+2\eta(y_0)_1+
\sum_{j\in\{A,B,C\}}\left[\eta(y_j)_1+x\,k_j^\top y_j\right],
$$

với $k_A=(1,0)$, $k_B=(0,1.8)$ và $k_C=(-2,1.4)$. Tất cả xác suất trên các quỹ đạo đã kiểm tra đều hợp lệ. Ở mỗi giá trị $\eta$, cùng một hàm $J$ được dùng giữa mọi mask và mọi lịch. Thay $\eta$ cũng thay bài toán để duy trì chế độ gradient nhỏ ở (7).

[Mã kiểm tra bằng số hữu tỉ](/Users/nnminh322/Desktop/personal/Continual/vlm/check_review_v6.py) đối chiếu hai chiều, tám mask, ba chân trời và ba giá trị $\eta$. Thứ tự cặp thắng khi học chung là A, B, C lần lượt ở $H=2,3,4$. Đây là phản ví dụ cho bảo đảm phổ quát. Nó không ước lượng tần suất đảo hạng trong VLM.

## 4. Đề nghị trước khi mở rộng

**Giữ nguyên phương pháp cho pilot.** Trên thư viện 25 mask mà V6 đã đề xuất, bổ sung một phép đo trước vòng xác nhận. Dùng các checkpoint ở $H=2,3,4$ từ cùng lượt học, chấm độc lập và đối chiếu điểm mở trễ với cả $I_H$ lẫn lợi ích ròng. Mốc 2 loại khác biệt về số bước, mốc 3 kiểm tra dự đoán cục bộ, mốc 4 trả lời câu hỏi chính của proposal. Báo riêng những trường hợp gradient Vision nhỏ ở đầu task và thay đối tác Text làm phản ứng Vision thay đổi rõ, rồi làm ngược lại.

Tiêu chí quyết định là **phần reward bị bỏ lỡ trước xác nhận** so với hiệu chuẩn lại sau học chung và thử cặp ngẫu nhiên ở cùng chi phí. Báo thêm tỷ lệ giữ lại cặp cải thiện mà cả hai thay thế riêng đều thua. Dùng phép hoán vị đối tác và kiểm tra phụ thuộc ảnh có sẵn trong V6 để xác định liệu lợi ích có thực sự gắn với cách LLM dùng thông tin ảnh.

**Kết luận.** Nếu phải xét như bài ICML hoàn chỉnh, hiện chưa đủ bằng chứng thực nghiệm để đề nghị nhận. Nếu xét như một hướng nghiên cứu, tôi đánh giá tích cực và sẽ chuyển sang pilot. Không cần đòi hỏi điểm mở trễ luôn xếp đúng mọi cặp. Điều đáng chứng minh là nó giúp tìm lại các cặp Vision–Text bị rollout bỏ sót thường xuyên hơn và với chi phí hợp lý.
