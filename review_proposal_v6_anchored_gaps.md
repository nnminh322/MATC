# Phản biện V6, neo vào hai research gap gốc

*Bổ sung cho `review_proposal_v6_strict.md`. Bản trước chấm V6 như một bài độc lập, và ở W5 đã khuyên chuyển sang khung "cặp khối chung chung". Khuyến nghị đó đi ngược trục nghiên cứu của bạn. Bản này rút lại khuyến nghị ấy và đánh giá lại V6 theo đúng hai gap bạn đặt ra.*

---

## 0. Hai gap gốc, phát biểu lại theo ngôn ngữ reviewer

**Gap 1 (Forgetting mismatch).** Ảnh mang nhiều thông tin hơn phần mà câu hỏi hiện tại giám sát. Khi cập nhật ViT, biểu diễn ảnh thay đổi cho **mọi** câu hỏi, kể cả những câu hỏi cũ không còn được hỏi. Vì vậy drift ở đầu Vision có thể gây quên mạnh hơn và khó kiểm soát hơn so với đầu Text.

**Gap 2 (Mâu thuẫn khi chọn ticket).** Lottery ticket cho RLVR cần một tín hiệu calibration để chọn vùng cập nhật. Tín hiệu đó đến từ rollout, tức được định nghĩa ở đầu Text. Gradient truyền ngược về ViT thì (a) nhỏ và nhiễu vì bị pha loãng qua chuỗi dài, và (b) chỉ phản ánh những gì LLM hiện tại đang đọc, nên bị chính mismatch ở Gap 1 bóp méo.

Hai gap này thực ra là **một nguyên nhân với hai hệ quả**: tín hiệu reward chỉ "nhìn thấy" một không gian con nhỏ của những thay đổi biểu diễn ảnh. Phần nhìn thấy được thì quá yếu để chọn ticket học mới (Gap 2). Phần không nhìn thấy được lại chính là nơi xảy ra quên (Gap 1). Đây là structural gap tốt nhất mà đề tài đang có, và nó mạnh hơn mọi phiên bản đã viết ra.

---

## 1. V6 xử lý hai gap tới đâu?

| Gap | V6 xử lý? | Nhận xét |
|---|---|---|
| **Gap 1: Vision drift nhanh hơn, quên mạnh hơn** | **Gần như không** | §1.1 nói rõ *"Đề xuất tập trung vào hệ quả thứ hai"* và *"Không giả định ViT luôn gây quên mạnh hơn LLM"*. Bảo vệ kiến thức cũ (§5.8) chỉ là cơ chế dùng chung cho mọi bộ chọn, tự nhận là không có bảo đảm và không phải đóng góp. Gap 1 đã bị hạ xuống thành điều kiện đánh giá ở §8. |
| **Gap 2a: Gradient về ViT nhỏ và nhiễu** | **Không, còn làm nặng thêm** | §1.2 gạt riêng trường hợp "lệch thang và nhiễu lấy mẫu" sang một bên ("tăng rollout có thể giải quyết"). Nhưng phép đo (8), (10) của V6 vẫn là policy gradient truyền ngược qua toàn bộ LLM về ViT. Tệ hơn, V6 cần **hiệu của hiệu** của gradient đó (11), là tín hiệu bậc cao, nên SNR còn thấp hơn gradient gốc. Chính §7.5 ước tính cần khoảng 1.537 cụm, trong khi pilot có 128. |
| **Gap 2b: Gradient Vision phụ thuộc cách LLM đang đọc** | **Có, và đây là phần V6 làm tốt nhất** | Ý "nhóm Vision chỉ có giá trị khi Text đổi cách đọc" chính là Gap 2b. Mệnh đề 3 chứng minh gọn rằng bộ chọn bậc nhất trên quỹ đạo gốc mù với hiện tượng này. Tuy vậy, V6 đã mở rộng thành bài toán **hai chiều đối xứng**, trong khi Gap 2b của bạn vốn **bất đối xứng** (Vision bị mù vì Text). Chiều Vision → Text làm chi phí tăng gấp đôi mà không phục vụ gap gốc. |

**Kết luận neo theo gap:** V6 giải quyết khoảng một phần ba bài toán của bạn (Gap 2b), bỏ Gap 1 và đi ngược Gap 2a. Nếu nộp với tiêu đề và động lực hiện tại, reviewer sẽ thấy đúng điều bạn cảm nhận: phần mở đầu hứa hẹn bài về Vision–Text mismatch trong continual learning, phần method lại là bài tìm kiếm cặp tham số trong 4 bước đầu task.

**Điểm neo theo hai gap gốc: 3/10.** Thấp hơn điểm 4/10 khi chấm độc lập, vì độ lệch so với mục tiêu nghiên cứu là lỗi lớn nhất của bản này.

---

## 2. Bản thân hai gap có vững trước reviewer không?

Trước khi chọn hướng, cần thẳng thắn về hai điểm yếu nằm ở chính phát biểu gap.

**Gap 1 hiện là giả thuyết, chưa phải sự thật đã xác lập.** "Vision drift nhanh hơn nên quên mạnh hơn" là một khẳng định thực nghiệm. V4 và V6 đều tự lùi lại ("không giả định thứ tự mức quên"), chứng tỏ chính bạn cũng chưa có bằng chứng chắc chắn. CPO Phụ lục G cho thấy có quên trong chuỗi, AIM cho thấy có bất đối xứng giữa các thành phần, nhưng chưa cái nào cho thấy *Vision drift là nguyên nhân chính*. Reviewer ICML sẽ yêu cầu một **thí nghiệm chẩn đoán** trước mọi method:

- Cùng ngân sách và cùng mức Learn, so mức quên khi chỉ cập nhật Vision và khi chỉ cập nhật Text.
- Đo drift biểu diễn ảnh cũ $\|Z_{v'}(I_{\rm old}) - Z_v(I_{\rm old})\|$ và tương quan với mức rơi điểm task cũ.
- Tách phần drift mà reward task mới "nhìn thấy" và phần không nhìn thấy (xem §3), rồi chỉ ra quên tương quan với phần không nhìn thấy.

Thí nghiệm này rẻ (không cần thuật toán mới) và có tính quyết định. Nếu kết quả ủng hộ, Gap 1 trở thành phát hiện thực nghiệm có giá trị riêng. Nếu không, bạn biết sớm để đổi trục.

**Gap 2a cần tách khỏi một cách sửa hiển nhiên.** Reviewer sẽ hỏi: "gradient nhỏ thì chuẩn hóa theo nhánh hoặc chia ngân sách riêng cho Vision là xong?". V6 §1.2 đã thừa nhận điều này. Để Gap 2a đứng vững, phải chỉ ra rằng vấn đề không phải **độ lớn** mà là **chất lượng hướng**: gradient về ViT bị pha bởi các token không phụ thuộc ảnh, nên sau khi chuẩn hóa nó vẫn chỉ hướng sai. Đây là phát biểu kiểm chứng được (so hướng gradient ViT khi dùng mọi token với khi chỉ dùng token phụ thuộc ảnh).

---

## 3. Đề xuất: một insight thống nhất cả hai gap

**Insight.** Với ViT không nhận câu hỏi, mỗi nhóm Vision $i$ có Jacobian biểu diễn $D_i = \partial Z / \partial v_i$ (phương trình (2) của V6). Reward chỉ quan sát hình chiếu $D_i^\top e_l$ lên hướng mà LLM hiện đang đọc. Phần còn lại của $D_i$ (thay đổi biểu diễn mà reward **không thấy**) không mang tín hiệu học cho task mới, nhưng chính là kênh gây quên cho các câu hỏi cũ.

Từ đó, mỗi nhóm Vision có hai đại lượng, cả hai đều tính được mà không cần mạng phụ:

| Đại lượng | Ý nghĩa | Cách đo | Phục vụ gap nào |
|---|---|---|---|
| **Độ nhạy biểu diễn** $\|D_i\|_F^2$ | Mức nhóm làm drift token ảnh, với mọi câu hỏi | Không cần reward. V6 đã có công cụ: $w^Z$ ở (14) với vector Rademacher | Gap 1 (rủi ro quên) |
| **Độ nhạy reward** $\|D_i^\top e_l\|$ | Phần drift mà task hiện tại thực sự dùng | Policy gradient, nhưng chỉ trên token phụ thuộc ảnh (xem dưới) | Gap 2 (giá trị học) |

**Tỷ số giữa hai đại lượng** cho biết bao nhiêu phần drift của nhóm là "vô ích cho task mới nhưng có hại cho task cũ". Chọn ticket Vision theo hiệu quả (độ nhạy reward cao so với độ nhạy biểu diễn), và bảo vệ phần không nhìn thấy, là một method suy ra trực tiếp từ một nguyên lý, đúng tinh thần trụ cột 4–5 của rubric. Không còn hai module rời cho "học" và "giữ" như V4–V6.

**Xử lý Gap 2a (gradient loãng).** Thay vì truyền advantage của cả chuỗi về ViT, chỉ dùng các token mà log-prob nhạy với ảnh, đo bằng chênh lệch log-prob giữa ảnh thật và ảnh trung tính (ý tưởng gần với VEPO đã trích). Điều này giảm phương sai đúng ở chỗ bạn lo: các token suy luận thuần văn bản không còn đóng góp nhiễu vào gradient Vision.

**Xử lý Gap 2b (LLM chưa biết đọc).** Lúc này mới cần đến cơ chế "để Text thích nghi trước". Cách rẻ nhất là Text-first ở `vision_ticket_after_text_adaptation.md`. Phép thăm dò hai chiều của V6 nên lùi xuống vai trò ablation hoặc phần mở rộng, không phải lõi.

**Acid test cho hướng này.**
1. *Rút gọn:* bỏ Text-first, phần lõi (tách drift nhìn thấy / không nhìn thấy) vẫn đứng được và vẫn nói về cả hai gap.
2. *Devil's advocate:* điểm yếu nhất là liệu quên có thực sự nằm ở phần drift không nhìn thấy. Đây là câu hỏi thực nghiệm kiểm chứng được bằng thí nghiệm chẩn đoán ở §2, không phải lỗ hổng logic.
3. *Giá trị lâu dài:* mọi VLM có encoder ảnh không phụ thuộc câu hỏi đều có cấu trúc này, nên insight sống qua đổi backbone.

---

## 4. Trả lời câu hỏi: giữ hướng nào?

Bạn hỏi giữa V4 (mini-decoder) và Text-first (`vision_ticket_after_text_adaptation.md`), giới hạn nào chấp nhận được hơn, hay giữ trục Continual Vision–Text Mismatch mà tránh cả hai bẫy.

**Khuyến nghị: giữ trục Continual Vision–Text Mismatch, theo khung ở §3.** Lý do với từng phương án:

| Hướng | Giới hạn | Có sửa được không? |
|---|---|---|
| **V4 (mini-decoder)** | Đầu dò học lại có thể đọc hướng mà LLM thật không khai thác. Đây là lỗi **về tính hợp lệ** của tín hiệu, reviewer V4 đã chỉ ra và V5, V6 đều bỏ hướng này vì nó. | Khó. Mọi cách vá đều phải chứng minh đầu dò ≈ LLM, tức là quay lại dùng LLM thật. |
| **Text-first** | Trượt mất nửa Continual Learning và vẫn dùng gradient RL qua LLM. Đây là lỗi **về phạm vi**, không phải về tính hợp lệ. | Được. Ghép thêm nửa forgetting (độ nhạy biểu diễn) và lọc token phụ thuộc ảnh như §3. |
| **V6 (thăm dò hai chiều)** | Như trên: bỏ Gap 1, đi ngược Gap 2a, chi phí cao, lý thuyết bậc $\eta^3$. | Giữ làm phần mở rộng. Không nên làm lõi. |

Nói gọn: **giới hạn của Text-first chấp nhận được hơn**, vì nó là phần thiếu, bù được, còn giới hạn của V4 là lỗi nền móng. Nhưng Text-first chỉ nên là **cơ chế phụ cho Gap 2b**. Lõi của bài nên là sự tách đôi "drift reward nhìn thấy / drift reward không thấy", vì nó là điểm duy nhất nối được cả hai gap bằng một nguyên lý.

### Thứ tự làm đề xuất

1. **Thí nghiệm chẩn đoán Gap 1** (§2). Không cần method mới, cho câu trả lời có/không cho trục chính.
2. **Kiểm tra Gap 2a**: so hướng gradient ViT với mọi token và với token phụ thuộc ảnh. Nếu khác biệt rõ, đó là bằng chứng cho phần "tín hiệu loãng".
3. Nếu cả hai có bằng chứng, viết proposal V7 quanh insight §3, dùng Text-first cho Gap 2b, đưa V6 vào phần ablation.

---

## 5. Những điểm trong bản phản biện trước vẫn còn hiệu lực

- **W2 (AdamW bước đầu là sign descent)**, **W3 (phép thử là HVP sai phân hữu hạn)**, **W6 (đề cử theo $I_H$ thay vì $G_H$)**: vẫn đúng nếu giữ V6 dưới bất kỳ hình thức nào.
- **W1 (lợi ích bậc $\eta^3$ so với chi phí bậc $\eta$)**: đây là thêm một lý do để không đặt thăm dò hai chiều làm lõi.
- **W5**: chẩn đoán vẫn đúng (động lực và method rời nhau). Cách sửa được đổi từ "khung A chung chung" sang "khung B neo modality", cụ thể như §3.
