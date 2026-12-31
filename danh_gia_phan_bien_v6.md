# Đánh giá bốn bản phản biện V6 theo mục tiêu nghiên cứu ban đầu

**Kết luận.** Nên giữ câu hỏi về điểm mù khi Vision và Text cùng thích nghi. Nên đưa phép đo quên vào pilot sớm hơn. Các phản biện chưa cung cấp đủ bằng chứng để chuyển đề tài sang tìm cặp khối bất kỳ, hoặc để thay tiêu chí học mới bằng một tỷ số đo rủi ro Vision.

## 1. Đề tài đã dịch chuyển ở đâu?

Có hai quyết định khó khi dùng rollout của task hiện tại để chọn ticket trong continual RLVR không replay.

- **Học mới.** Một hướng biến đổi ảnh có thể hữu ích cho câu hỏi hiện tại, nhưng LLM chưa biết khai thác nó. Cập nhật Text có thể làm tín hiệu Vision xuất hiện. Cập nhật Vision cũng có thể thay đổi nhóm Text đáng học.
- **Giữ kiến thức cũ.** Một hướng khác có thể cần cho câu hỏi cũ mà task hiện tại không giám sát. Ngay cả sau khi hai nhánh thích nghi tốt trên task mới, reward hiện tại vẫn có thể không cho biết hướng đó quan trọng với nhiệm vụ trước.

[V6 §1.1](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L23) chủ động ưu tiên quyết định đầu. [§5.8](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L368) dùng độ nhạy lịch sử để giới hạn bước cập nhật của cả ứng viên lẫn phương án gốc. Cơ chế này ảnh hưởng đến điểm sàng lọc qua bước sau khi chiếu. Tuy nhiên, [vòng xác nhận](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L332) vẫn chọn theo reward task mới và [thử nghiệm giữ kiến thức cũ](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L580) nằm sau pilot.

Đây là chỗ V6 **lệch về trọng số giữa hai mục tiêu**. Phần thăm dò hai chiều bám sát yêu cầu chọn ticket hữu ích khi cả Vision và Text cùng thích nghi. Tính bất đối xứng của kiến trúc và tính hai chiều của phản hồi gradient hoàn toàn có thể cùng tồn tại. Chúng không đòi hỏi ngân sách hai nhánh bằng nhau, hai điểm số đáng tin như nhau hoặc cả hai chiều đều cần thiết với mọi task.

## 2. Giá trị từng tài liệu

| Tài liệu | Nên tiếp thu | Cần giữ khoảng cách |
|---|---|---|
| [Golden standard](/Users/nnminh322/Desktop/personal/Continual/vlm/golden_standard.md#L29) | Dùng để hỏi mỗi thành phần giải thích được cơ chế nào, đối chứng nào có thể bác bỏ nó | Đây là khung tự phản biện. [Hướng dẫn ICML 2026](https://icml.cc/Conferences/2026/ReviewerInstructions) đánh giá tính vững chắc, cách trình bày, tầm quan trọng và tính mới. Không có yêu cầu mọi thành phần đều phải suy ra duy nhất từ một định lý |
| [Strict 1](/Users/nnminh322/Desktop/personal/Continual/vlm/review_proposal_v6_strict_1.md#L47) | W2, W5, W6, W7 nêu đúng các điểm yếu về optimizer, đóng góp đa phương thức, tiêu chí đề cử và độ lớn hiệu ứng | W1 kết luận quá rộng. [Khung A](/Users/nnminh322/Desktop/personal/Continual/vlm/review_proposal_v6_strict_1.md#L109) đổi câu hỏi sang tối ưu thưa chung. Bản anchored đã rút lại khuyến nghị đó |
| [Review V6 số 2](/Users/nnminh322/Desktop/personal/Continual/vlm/review_proposal_v6_2.md#L56) | Hữu ích nhất để sửa pilot. Phân biệt không được giám sát với chưa được đọc, đo độ trải giữa mask và yêu cầu so với thử trực tiếp | Tỷ lệ phủ $4\cdot10^{-5}$ dựa trên giả định chưa xác minh. Chưa có lý do kết luận tương tác dày đặc sẽ mất danh tính đối tác hay phép thử dấu ngẫu nhiên khôi phục được mọi ma trận |
| [Anchored gaps](/Users/nnminh322/Desktop/personal/Continual/vlm/review_proposal_v6_anchored_gaps.md#L31) | Sát nhất với hai vấn đề ban đầu. Có giá trị khi yêu cầu phân biệt lệch thang, hướng gradient và nguy cơ quên | [Tỷ số hai độ nhạy](/Users/nnminh322/Desktop/personal/Continual/vlm/review_proposal_v6_anchored_gaps.md#L49) chưa đo được quên. Hạ chiều Vision → Text xuống vai trò phụ trước khi kiểm tra sẽ bỏ qua câu hỏi phát sinh từ phản ví dụ V5 |
| [Review ở tầng ý tưởng](/Users/nnminh322/Desktop/personal/Continual/vlm/review_idea_proposal_v6.md#L74) | Có đề xuất thực nghiệm đáng lấy nhất là so độ trải của Learn và Forget giữa các ticket, kèm đối chứng đóng băng ViT | [Chọn theo rủi ro trong số ticket đủ học](/Users/nnminh322/Desktop/personal/Continual/vlm/review_idea_proposal_v6.md#L42) là một giả thuyết mới. Nó chưa phải nội dung mặc định trong yêu cầu ban đầu |

Các điểm 3/10 và 4/10 dùng tiêu chí khác nhau. Bản anchored còn tự nhận là phần bổ sung cho phản biện trước. Không nên cộng điểm hoặc đếm đây là các lá phiếu độc lập.

## 3. Những điểm làm thay đổi quyết định nghiên cứu

### 3.1. Hướng reward hiện tại không thấy có thể quan trọng với task cũ, nhưng cũng có thể vô hại

Giả sử reward mới chỉ phụ thuộc tọa độ $z_1$ của biểu diễn ảnh. Hai nhóm tạo ra thay đổi cùng độ lớn $\delta z_A=(u,v,0)$ và $\delta z_B=(u,0,v)$ với $v\ne0$. Cả hai có cùng tác động lên reward mới, cùng chuẩn dịch chuyển, cùng độ lớn phần không được đọc. Nếu chất lượng cũ tại gốc là $1-z_2^2$, A gây quên còn B vô hại. Nếu chất lượng cũ là $1-z_3^2$, thứ tự đảo ngược.

Ví dụ này vẫn đúng khi đo được **dịch chuyển thực**, vốn chứa nhiều thông tin hơn chuẩn Jacobian của một nhóm. Vì vậy độ nhạy $w^Z$ và tỷ số độ nhạy có thể là biến dự báo cần thử. Muốn dùng để chọn ticket, cần chứng minh chúng dự báo được mức quên trên dữ liệu cũ độc lập, tốt hơn các đại lượng đơn giản hơn. Tác động lên hướng reward hiện tại nhìn thấy cũng có thể gây quên nếu task cũ và mới yêu cầu thay đổi trái chiều.

Tương tự, lọc token theo độ nhạy với ảnh có thể làm đổi hướng ước lượng. Hai gradient khác nhau chưa cho biết hướng nào tốt hơn. Cần so trên cùng chi phí bằng reward độc lập sau bước cập nhật và độ lặp lại qua batch. [VEPO](https://arxiv.org/abs/2606.03937) tạo động lực cho đối chứng này, nhưng không xác lập tính đúng của phép lọc đối với việc chọn ticket Vision trong học liên tục.

### 3.2. Điều kiện toán học thực sự cần giữ

**Chi phí cơ hội.** [W1](/Users/nnminh322/Desktop/personal/Continual/vlm/review_proposal_v6_strict_1.md#L47) đúng nếu $C_H$ dương bậc $\eta$ còn $I_H$ chỉ bậc $\eta^3$ với $H$ cố định. Điều kiện cần kiểm tra là chênh lệch lợi ích giữa bó bị thay và bó được đưa vào. Hai bó có gradient lớn gần ngang nhau vẫn có thể triệt tiêu phần bậc nhất. Trong [ví dụ B ở §6.3](/Users/nnminh322/Desktop/personal/Continual/vlm/check_review_v6.py#L20), hai gradient Text là $1+\eta^2/4$ và $1$. Với $H=3$, $C_3/\eta^3\to10{,}5$ còn $I_3/\eta^3\to32{,}4$. Thay cả cặp vẫn có lợi trong miền bước nhỏ của họ ví dụ này. Mật độ tình huống như vậy trên VLM chưa biết.

**Optimizer.** [§5.5 của V6](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L330) đã nói rõ giới hạn. Phê bình hợp lý là phép đo trên AdamW chưa phân biệt được lý thuyết thất bại với optimizer khác giả thiết. Ở bước đầu với trạng thái mới, phần thích nghi sau hiệu chỉnh bias của [AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html) tỷ lệ với $g/(|g|+\epsilon)$, còn có weight decay riêng. Dạng theo dấu chỉ là xấp xỉ khi $|g|\gg\epsilon$. Kiểm tra hệ số 5 trên cùng động lực gradient xác định ở cả thăm dò và học chung. Với AdamW, ưu tiên đo thứ hạng, lợi ích ròng và mức bỏ sót. Chỉ đổi optimizer lúc thăm dò vẫn để lại khoảng cách giữa hai quỹ đạo.

**Thứ hạng.** $R$ nhằm phát hiện tương tác, còn giá trị đổi cặp là $G_H=I_H-C_H$. Bảng $Q$ chấm bước mở trễ chưa đủ để suy ra mọi $U_{ab}$ của quỹ đạo học thật. Không được lấy dữ liệu chẩn đoán sau khi khóa danh sách để đề cử lại rồi báo kết quả như cùng một pilot. Nên thử một đối chứng ước lượng chi phí từ dữ liệu sàng lọc, cùng ngân sách với V6.

**Hessian.** Tích Hessian–vector tại điểm đầu là đối chứng hữu ích cho phản ứng cục bộ. Một HVP của surrogate trên rollout cố định không tự cho Hessian của reward kỳ vọng khi lấy mẫu từ policy thay đổi. [DiCE](https://arxiv.org/abs/1802.05098) giải thích vì sao vi phân lại một ước lượng bậc nhất có thể thiếu hạng. Đối chứng này không đòi hỏi đổi đóng góp chính thành thuật toán tính Hessian.

### 3.3. Ba khẳng định định lượng cần đọc có điều kiện

- Với ví dụ cập nhật theo dấu ở [V6 §6.2](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L413), tôi xác nhận tỷ số $I_H/R$ lần lượt là 1, 3 và 6 tại $H=2,3,4$. Chúng phụ thuộc vào cấu trúc ví dụ. Các số liệu Adam trên 200 mô hình trong [review số 2](/Users/nnminh322/Desktop/personal/Continual/vlm/review_proposal_v6_2.md#L28) chưa được tái lập vì không thấy hai tệp kiểm tra mà review nhắc trong thư mục dự án.
- [Khẳng định mở rộng hệ số 5](/Users/nnminh322/Desktop/personal/Continual/vlm/review_proposal_v6_2.md#L36) cần điều kiện hạng dẫn không triệt tiêu. Chẳng hạn, lấy $J=1/2+x_0+x+y_0+y+x^2y$ gần gốc, mỗi nhánh chọn một trong hai tọa độ, hai nhóm gốc là $x_0,y_0$. Dùng gradient ascent đồng thời, mọi gradient đầu bằng 1. Ở chiều $x\to y$, $R=\eta[(1+\eta^2)(1+4\eta^2)-1]=5\eta^3+O(\eta^5)$. Chiều ngược có điểm 0. Với cặp mới, $x_{t+1}=x_t+\eta(1+2x_ty_t)$ và $y_{t+1}=y_t+\eta(1+x_t^2)$. Sau ba bước, $I_3=42\eta^3+O(\eta^5)$ nên tỷ số tiến tới 8,4. Ví dụ này nằm ngoài giả thiết gradient nhận nhỏ của V6 và chỉ bác cách mở rộng vô điều kiện.
- [Con số 1.537 cụm](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L577) là ví dụ với độ lệch chuẩn 0,1 và nửa độ rộng mong muốn 0,005, không phải số cụm tối thiểu đã đo cho V6. Tương tự, phương sai của hiệu bốn ô phụ thuộc cả hiệp phương sai khi ghép seed và prompt. Nên đo trực tiếp độ lặp lại của thứ hạng trước khi gọi tín hiệu là quá yếu.

## 4. Thay đổi nhỏ nhất giúp pilot trả lời đúng câu hỏi

**Đầu tiên, kiểm tra nhu cầu mở Vision.** So chỉ Text, chỉ Vision và Vision + Text cùng ngân sách khi khả thi. Trong cấu hình chỉ MLP của V6, chỉ Text đã là đóng băng ViT. Thêm một đối chứng mở riêng giao diện nếu cần phân biệt nút thắt ở projector. [Seeing is Not Necessary, Bảng 1](https://arxiv.org/html/2612.06700v1) ghi nhận đóng băng Vision có ảnh hưởng nhỏ hơn đóng băng LLM trong thiết lập của họ. [AIM](https://arxiv.org/abs/2604.14779) ghi nhận bất đối xứng đáng chú ý tại lớp chiếu. Cả hai đều khiến đối chứng này cần thiết. Chưa thể suy ra ViT luôn gây quên mạnh hơn hoặc luôn có thể đóng băng trên MRCL.

**Tiếp theo, dùng cùng thư viện 25 mask để đo hai kết quả.** Với từng đối tác Text cố định, thay Vision và đo cả Learn lẫn Forget trên các cụm đánh giá độc lập. Làm ngược lại với Vision cố định. Chỉ cho bộ đánh giá bên ngoài truy cập task cũ sau khi khóa quyết định. So chênh lệch giữa mask với độ dao động qua seed. Lặp thêm ở cuối task cho một tập mask chọn trước, vì bốn bước đầu khó đại diện cho mức quên dài hạn. Phép đo này tận dụng checkpoint đã có nhưng vẫn tốn suy luận và cần lặp huấn luyện để đo dài hạn.

[Multiple Ticket Hypothesis](https://arxiv.org/html/2602.01599v1) cho động lực kiểm tra mask ngẫu nhiên trên ba mô hình ngôn ngữ và hai miền suy luận. Kết quả đó chưa xác lập rằng ticket ViT có lợi ích bằng nhau hoặc khác nhau chủ yếu ở mức quên. Hơn nữa, tổng độ trải giữa mask chưa chứng minh giá trị của **đúng đối tác**. Giữ [phép hoán vị và thử đúng ảnh của H3](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md#L559), đối chiếu một chiều, hai chiều và hiệu chuẩn lại sau học chung.

| Quan sát lặp lại được | Quyết định có cơ sở |
|---|---|
| Mở Vision không đem lại lợi ích đáng kể và chỉ Text giữ kiến thức tương đương hoặc tốt hơn | Bằng chứng cho chọn ticket Vision yếu trong thiết lập đó. Kiểm tra thêm miền cần học thị giác trước khi khái quát |
| Các mask học ngang nhau trong dung sai đủ hẹp, nhưng mức quên khác nhau và dự báo được | Ưu tiên chọn theo rủi ro trong số mask đủ khả năng học |
| Lợi ích phụ thuộc cặp, thay sai đối tác hoặc tráo bằng chứng ảnh làm mất lợi thế | Tiếp tục hướng đồng thích nghi V6, so thêm chi phí với thăm dò ngẫu nhiên và hiệu chuẩn muộn |
| Có cả khác biệt về học mới và về quên | So các cặp ở cùng mức Learn, giữ hai tiêu chí riêng cho đến khi có bằng chứng về đánh đổi |
| Chênh lệch giữa mask nhỏ hơn nhiễu đo | Chưa đủ cơ sở chọn hướng. Tăng độ chính xác trước khi diễn giải là các mask tương đương |

Câu hỏi xuyên suốt nên là **khi nào rollout hiện tại đánh giá sai một thay đổi Vision vì cách Text sử dụng ảnh, và việc sửa sai đó có giúp học task mới mà vẫn giữ năng lực cũ khi không replay không?** Hai chiều thăm dò, độ nhạy lịch sử và thí nghiệm theo ảnh là những cách kiểm tra các phần khác nhau của câu hỏi này.
