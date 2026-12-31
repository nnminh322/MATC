# Phản biện V6 theo hai research gap ban đầu

[Proposal V6](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md) · [Pilot](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L512) · [Quy tắc quyết định](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L720)

**Khuyến nghị chạy pilot và giữ V6.** E1–E3 đủ để quyết định nên đầu tư tiếp vào câu hỏi nào nếu hiệu ứng rõ. Muốn kết luận rollout bỏ sót ticket hữu ích vì cách Text đọc ảnh, cần đọc E2 cùng H2–H3. Muốn kết luận về continual learning, cần xem cả Learn và Forget ở cuối task. Đây là đánh giá thiết kế, chưa có kết quả pilot trên VLM.

## 1. E1 kiểm tra được bất đối xứng đến đâu?

[E1](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L552) tách đúng hai câu hỏi. Phân bổ một phần ngân sách cho Vision có giúp mô hình học tốt hơn hoặc giữ kiến thức tốt hơn không? Khi học mới ngang nhau, Vision có gây quên nhiều hơn Text không? So sánh cùng ngân sách và phép khóa đúng phần Vision trên cùng mask Text trả lời hai câu hỏi bổ trợ nhau.

**Điều cần sửa trong cách ra quyết định là tránh loại Vision quá sớm.** Ba nhánh MLP chính dùng chính quy tắc chọn sớm mà gap thứ hai nghi ngờ. Nếu quy tắc ấy bỏ sót Vision, E1 có thể cho thấy chỉ Text thắng ngay trong trường hợp đáng nghiên cứu nhất. V6 đã giảm rủi ro này bằng cách thử thêm cặp do V6 chọn. Nhưng cả hai bộ chọn vẫn có thể cùng bỏ sót. Trước khi hạ ưu tiên Vision, hãy đối chiếu thêm với các phương án trong bảng E3 theo cách ở mục 3 dưới đây.

Về cơ chế, hai chuyển tiếp đều bắt đầu từ MedBookVQA. Nếu thay ViT cũ về làm phục hồi điểm cũ, ta biết trạng thái ViT có đóng góp vào suy giảm. Vẫn có thể do chuyển miền. Để kiểm tra trực giác về thông tin ảnh dùng chung, tận dụng phép thử nhiều câu hỏi trên cùng ảnh đã gợi ý ở H3. Nếu dữ liệu cho phép, dành riêng một tập ảnh có câu hỏi phụ, so mức suy giảm trên câu hỏi dùng cùng chi tiết với câu hỏi được học và câu hỏi cần chi tiết khác, giữa hai nhánh Vision và Text ở cùng Learn. Chỉ dùng câu hỏi phụ để đánh giá. Đây là phép kiểm tra cơ chế bổ sung, không thay cho Forget trên task cũ.

## 2. E2 cần H2 và H3 để xác định điểm mù

[E2](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L571) có đối chứng hợp lý cho lệch thang, nhiễu và pha loãng theo token. Kết quả đáng tin nhất sẽ nối được ba quan sát trên **cùng một cặp ticket**.

1. Rollout ban đầu xếp thấp bó Vision. Đánh giá độc lập cho thấy tín hiệu yếu hoặc thiếu thông tin để xếp đúng, kể cả sau chuẩn hóa và tăng rollout trong ngân sách.
2. Đổi đúng đối tác Text làm lợi ích của bó Vision tăng. Khi khôi phục checkpoint và mở cả hai từ đầu, cặp đó thực sự học tốt hơn. [H2](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L641) cho biết V6 tìm lại được bao nhiêu so với hiệu chuẩn lại sau hai bước học chung. Báo riêng chiều ngược lại để biết có cần thăm dò hai chiều.
3. [H3](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L677) cho thấy một phần lợi ích phụ thuộc thay đổi đặc trưng của đúng ảnh. [E3](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L602) cho biết cặp được chọn phải trả giá bao nhiêu trên task cũ.

Nếu gradient đổi ở cặp A, reward tăng ở B và hiệu ứng đúng ảnh chỉ xuất hiện ở C, ba kết quả dương vẫn chưa giải thích được vì sao V6 thắng. Nên trình bày các quan sát trên theo từng cặp được H3 kiểm tra, để trống phần chưa đo. Nếu hiệu chuẩn lại cũng tìm được các cặp này với chi phí thấp hơn, điểm mù ban đầu vẫn có thể tồn tại nhưng chưa có lý do dùng bộ chọn phức tạp hơn.

## 3. E3 là phép thử quyết định nên sửa phần nào của phương pháp

H2 đã đo mức bỏ sót theo reward. E3 đã có mặt phẳng Learn–Forget và hai quy tắc chọn. Tôi đề nghị ghép chúng thành **một phép phân tích trên hai trục**, dùng lại các checkpoint đã có.

Ví dụ, lấy chỉ Text làm mốc. Trong số các phương án học mới không kém mốc quá dung sai đã khóa, mức quên thấp nhất có thể đạt được là bao nhiêu? Đặt câu hỏi đối xứng cho Learn khi giới hạn Forget. So ba phạm vi sau và lặp với hiệu chuẩn lại làm mốc.

| Phạm vi đánh giá | Nếu lợi ích biến mất tại đây |
|---|---|
| Toàn bộ 25 mask | Chưa thấy cơ hội cải thiện trong thư viện này ở bước 4 |
| Bốn mask được đề cử | Khâu sàng lọc đã bỏ sót phương án tốt trên hai trục |
| Checkpoint thực sự được chọn | Cần xem lại bước xác nhận bằng reward hoặc cách dùng chỉ dấu rủi ro |

Đây là phân tích hậu kiểm. Chọn tham chiếu bằng một phần ảnh và seed, kiểm tra lại bằng phần độc lập như §7.6. Giữ điểm cũ hoàn toàn ngoài bộ chọn. Khi chưa xác nhận được điều kiện tương đương hoặc không kém hơn, ghi chưa phân định được.

Điểm đáng chú ý là **ticket giúp giảm quên ở cùng Learn có thể bị loại ngay khi đề cử theo lợi ích học mới**. Lúc đó chỉ dấu rủi ro hoàn hảo ở vòng cuối cũng không cứu được. Đây là lý do cần biết cơ hội bị mất ở đâu trước khi thay công thức dự báo rủi ro.

## 4. Quyết định sau pilot

- Nếu có lợi ích phụ thuộc đúng đối tác và đúng ảnh, V6 thắng hiệu chuẩn lại ở cùng chi phí và giữ được lợi ích cuối task mà không làm quên quá mức, tiếp tục hướng đồng thích nghi.
- Nếu Learn tương đương nhưng Forget khác nhau, ưu tiên stability. Kiểm tra liệu thông tin lịch sử Vision có cải thiện lựa chọn ngoài độ nhạy hành vi. Nếu nó dự báo kém, câu hỏi bảo toàn vẫn còn giá trị.
- Nếu chỉ Text đã đủ ngay cả khi so với các phương án hỗn hợp tốt được kiểm tra độc lập, hạ ưu tiên chọn Vision trong miền đó. Nếu Vision hữu ích mà không quên nhiều hơn Text, giữ hướng học Vision và thu hẹp phát biểu về bất đối xứng.
- Nếu kết quả phẳng hoặc quá nhiễu, kiểm tra độ phân giải và độ phủ trước khi loại hướng. Mỗi mask chỉ thay khoảng 1/8 ngân sách từng nhánh, mỗi task có một thư viện. Dùng tập con học dài đã khóa để xem kết luận bước 4 có đảo chiều. Chỉ mở rộng phần gây bất định.

**Kết luận của reviewer.** Chưa cần thêm E4 hay viết lại phương pháp. Ưu tiên nối kết quả trên cùng ticket và xác định ở bước nào phương án tốt về cả học mới lẫn giữ kiến thức bị loại. Hai việc này làm cho pilot đủ sức định hướng mà vẫn giữ đúng bài toán đa phương thức.
