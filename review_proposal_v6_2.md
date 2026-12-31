Tôi sẽ đọc kỹ proposal theo 6 trụ cột của golden standard, kiểm tra lại các phần toán chính bằng tính toán ký hiệu, rà phần related work trên web, rồi viết bản review.

# Review: Proposal V6, chọn cặp ticket Vision–Text trong RLVR không replay

## Tóm tắt và kết luận

**Proposal muốn làm gì.** Khi chọn mask thưa cho RLVR trên VLM, các tiêu chí bậc nhất (gradient hoặc rollout tại checkpoint) bỏ sót những nhóm chỉ có giá trị khi một nhóm cụ thể ở nhánh kia được học. V6 xử lý bằng cách thay thử đối tác trong một bước trên bản sao, đo phản ứng của nhánh nhận, xếp hạng cặp bằng hiệu bốn ô R, rồi xác nhận bằng thí nghiệm 2×2 học chung. Phần lý thuyết là: dưới gradient ascent, I₃ = 5R.

**Kết luận.** Quy trình khoa học tốt hơn hẳn mặt bằng chung:
- dữ liệu được chia để chống rò rỉ,
- mất mát được tách thành Δ_miss và Δ_select,
- có bảng tiêu chí bác bỏ,
- tác giả tự đưa ra phản ví dụ.

Tuy vậy, nếu nộp ICML với framing hiện tại, ở tầng ý tưởng tôi chấm **borderline, nghiêng weak reject**. Lý do không phải toán sai. Tôi đã tính lại và các mệnh đề đều đúng. Vấn đề nằm ở ba chỗ:
1. Cầu nối lý thuyết không áp dụng cho optimizer mà pilot dùng.
2. Không gian tìm kiếm quá nhỏ so với hiện tượng muốn bắt, nên tầm quan trọng (significance) chưa được lập luận.
3. Câu chuyện modality mismatch không gánh phần lập luận nào.

## Những gì tôi đã kiểm tra lại

- **Mệnh đề 1, (7), Mệnh đề 2, (11c)–(11d):** tính ký hiệu độc lập trên mô hình trơn 5 biến (một lõi, hai lựa chọn gửi, hai lựa chọn nhận, có hạng bậc ba). Kết quả khớp: hệ số 1/5/14 khi gradient nhánh nhận bằng 0, và I₃ = 5R với phần dư O(η⁴) khi gradient là O(η).
- **Các con số khác đều khớp:** bảng §6.2 (cả 4 hàng), phản ví dụ §4.2 (−0,08η³ − 0,08η⁵), cách đếm chi phí ở §5.6 và §7.1, cỡ mẫu 1.537 cụm.
- **§6.3 tôi chưa kiểm tra được** vì mô hình nằm trong file ngoài.

Có hai phát hiện mới, một xấu và một tốt.

**Xấu.** Hệ số 5 chỉ đúng với GD tuyến tính. Ngay trên ví dụ đồ chơi §6.2 của proposal, cập nhật theo dấu cho I₂ = R, I₃ = 3R, I₄ = 6R. Tổng quát, I_H/R = H(H−1)/2, khác với H(H−1)(2H−1)/6 của GD. Mô phỏng Adam (β = 0,9/0,999) trên ví dụ đó cho I₃/R ≈ 3,04. Trên 200 mô hình trơn ngẫu nhiên dùng Adam:

| Chế độ gradient nhánh nhận | Trung vị I₃/R | Ghi chú |
|---|---|---|
| Bằng 0 | ≈ 3,2 | |
| O(η) | ≈ 5,2 | IQR [1,8; 6,1], chỉ 82% cùng dấu |
| O(1) | ≈ 6,2 | |

**Tốt, và tác giả đang đánh giá thấp nó.** Dưới GD, I₃/R = 5 ở bậc dẫn đầu trong **cả ba chế độ**, kể cả khi gradient nhánh nhận là O(1). Khi đó bậc dẫn đầu là η² và I_H/R = α_H. Lý do: α_H(H−1)/2 = α_H khi và chỉ khi H = 3. Vậy H = 3 là chân trời mà R dự báo I_H bất kể độ lớn gradient. Câu trong abstract "ngoài trường hợp này, thứ hạng có thể đảo" là quá thận trọng nếu dùng GD.

## Điểm mạnh nên giữ

- Phân tích nhân tố (4) cùng đẳng thức U₁₁ − U₀₀ = I_H − C_H. Đây là cách nói gọn và đúng vì sao "tương tác mạnh" chưa đủ để quyết định thay cặp.
- Phân rã (13) thành Δ_miss + Δ_select đúng là mục tiêu đánh giá cần có.
- Bảng §9 và các phản ví dụ tự đưa ra (§4.2, §6.3) thỏa tiêu chí falsifiability ở mức hiếm thấy.
- Đối chứng mạnh "hiệu chuẩn lại sau học chung" có được đưa vào, chứ không phải strawman.

## Đánh giá theo 6 trụ cột

| Trụ cột | Mức | Lý do chính |
|---|---|---|
| 1. Motivation và chẩn đoán gốc | Khá | Có cơ chế thật: gradient bằng 0 có điều kiện, sinh ra từ cross-Hessian K. Lập luận "thêm rollout không giúp" thuyết phục. Nhưng §1.1 gộp hai cơ chế khác nhau (xem vấn đề 4). Cách sửa ngây thơ quan trọng nhất (thăm dò ngẫu nhiên rồi hiệu chuẩn lại) chỉ được bác bằng thực nghiệm, không bằng lập luận. |
| 2. Related work và gap | Trung bình | Gap có dạng cấu trúc: mọi bộ chọn bậc nhất đều chung một giả định. Nhưng thiếu ba mảng sát nhất (xem vấn đề 4). MTH có được trích nhưng chưa được đối diện như một mối đe dọa tới significance. |
| 3. Core insight | Khá | Có một insight trung tâm. Tính tổng quát cao vì không phụ thuộc modality, nhưng chính điều đó làm framing VLM yếu đi. Cảm giác "aha" ở mức vừa: về bản chất đây là một phép đo mixed-Hessian bằng sai phân hữu hạn. |
| 4. Chuỗi Gap → Method | Trung bình–yếu | Quy tắc đề cử (max R) lệch khỏi mục tiêu quyết định (G_H). §5.8 tách rời khỏi phần lõi. Chưa chứng minh rằng modality mismatch tạo ra tương tác khu trú theo từng cặp. |
| 5. Có nguyên lý | Khá ở lõi, yếu ở rìa | Q đến từ khai triển Taylor, R từ thiết kế nhân tố, nên có cơ sở. Phần rìa thì tùy ý: bó bằng 1/8 ngân sách, luật max hai chiều, công thức (15), tỷ lệ phân tầng. |
| 6. Toán học | Đúng nhưng có "bước nhảy niềm tin" | Chứng minh cho GD nhưng dùng GSPO + AdamW. Mệnh đề 3 gần như hiển nhiên. Cận (12) vô nghĩa ở quy mô pilot. |

## Các vấn đề chính, theo thứ tự ưu tiên

**1. Bước nhảy từ GD sang AdamW làm H1 gần như chắc chắn thất bại, vì lý do không liên quan đến cơ chế.**
- Vài bước đầu của Adam gần như là sign descent. Bước đầu tiên đúng bằng lr·sign(g), bất kể |g| lớn hay nhỏ. Vì vậy cấu trúc "η³" và các hệ số α_H không còn đúng.
- §7.2 kiểm tra Î₃ theo R̂ với hệ số 5 cố định. Theo kết quả ở trên, dưới Adam hệ số đó khoảng 3 đến 6 tùy chế độ. Thứ hạng có thể đảo khi trộn các cặp thuộc chế độ khác nhau, vì hệ số chênh tới khoảng 2 lần.

Đề xuất, chọn một hoặc cả hai:
- Suy dẫn cầu nối cho sign descent hoặc giai đoạn đầu của Adam. Việc này làm được: ví dụ đồ chơi đã cho I_H/R = H(H−1)/2.
- Thêm một nhánh "trung thành với lý thuyết" dùng SGD hoặc tiền điều kiện cố định để kiểm tra cơ chế, tách khỏi nhánh AdamW thực dụng. Hệ số cho Adam nên được đăng ký trước, lấy từ mô phỏng.

**2. Độ phủ của không gian tìm kiếm tạo ra một thế lưỡng nan về significance.**
- Theo (5), một nhóm bị đóng băng vẫn nhận gradient ηc khi đối tác của nó nằm trong mask. Nghĩa là hiệu chuẩn lại sau học chung đã thấy được nó. Phần giá trị riêng của V6 vì thế chỉ nằm ở những cặp mà **cả hai** thành viên đều ở ngoài mask.
- Theo con số của chính proposal, mỗi bó bằng 1/8 ngân sách nhánh và có 4 bó. Vậy thư viện ở mỗi nhánh phủ khoảng f/2 số nhóm của nhánh đó, với f là tỷ lệ ngân sách của nhánh.
- Giả sử MLP của ViT chiếm khoảng 10–15% trọng số MLP đủ điều kiện (tôi chưa kiểm tra con số này cho Qwen3-VL-4B). Khi đó thư viện phủ khoảng 1% nhóm Vision nhân 0,4% nhóm Text, tức cỡ **4·10⁻⁵ không gian cặp**.
- Lập luận của Mệnh đề 3 áp dụng nguyên vẹn cho bước dựng thư viện. Thư viện được bốc phân tầng theo độ sâu và điểm bậc nhất, đúng là những thông tin không phân biệt được cặp ẩn.
- Thế lưỡng nan:
  - Nếu cặp ẩn hiếm, thư viện gần như chắc chắn bỏ sót chúng.
  - Nếu cặp ẩn dày đặc, tương tác ở cấp bó (vài chục nhóm mỗi bó) sẽ bị trung bình hóa, danh tính đối tác mất ý nghĩa, và thăm dò ngẫu nhiên là đủ.
- Bối cảnh làm vấn đề này nặng hơn. Theo MTH, 20 mask ngẫu nhiên 1% khác nhau đều đạt hiệu năng tương đương dù chỉ chia sẻ dưới 0,5% tham số. Theo một nghiên cứu khác, RL tự nhiên chỉ cập nhật một mạng con chiếm 5–30% tham số. Cả hai cho thấy lựa chọn mask có thể ít quan trọng.

Đề xuất:
- Thêm cổng go/no-go: trước mọi phân tích khác, đo độ trải của U₄ trên 25 mask so với nhiễu giữa các seed. Dữ liệu này đã có sẵn trong thiết kế.
- Biến biến thể ±1 ở §5.4 thành phương pháp chính. Đây thực chất là group testing hoặc sketching ma trận cross-Hessian, và là con đường duy nhất để mở rộng lên hàng nghìn nhóm.

**3. Quy tắc đề cử không khớp với lý thuyết quyết định của chính proposal.**
- §3.2 và dự đoán 3 ở §5.5 đã chỉ ra rằng xếp hạng theo I_H có thể chọn sai vì C_H. Vậy mà §5.4 vẫn đề cử theo max R.
- Bảng thăm dò đã có đủ dữ liệu để làm tốt hơn. Gradient tại θ₀ cho b, còn d_{a|b} ở §7.2 cho c. Dưới GD có thể thay b và c vào (7) để **dự báo cả bốn ô U_ab** rồi đề cử theo Ĝ_H, không tốn thêm chi phí.
- Làm vậy là dùng lý thuyết để *suy ra* quy tắc, không chỉ để biện minh cho nó. Điều này đáp ứng đúng trụ cột 5.

**4. Câu chuyện modality chưa gánh phần lập luận nào, và đang gộp hai cơ chế.**
- Cơ chế (a), độ phủ giám sát: task không bao giờ thưởng một hướng d. Gradient bằng 0 vĩnh viễn và không đối tác nào cứu được.
- Cơ chế (b), readout gating: task cần d nhưng LLM chưa đọc được nó. Gradient bằng 0 cho tới khi Text thích nghi.
- Chỉ (b) là động lực cho V6. Toán học thì hoàn toàn không phụ thuộc modality: ví dụ đồ chơi chỉ là một hạng song tuyến tính κvl.
- Thiếu ba mảng liên quan:
  - **Modality competition / greedy learner:** Huang và cộng sự (ICML 2022) chứng minh rằng trong huấn luyện chung, các modality "thua" không được khám phá và đó là nguồn gốc của nghiệm dưới tối ưu.
  - **Lý thuyết unimodal bias:** Zhang, Latham và Saxe tính được thời gian của pha đơn modality như một hàm của độ sâu tại đó các modality được hợp nhất. Kết quả này có thể cho một *tiên nghiệm có nguyên lý* về vị trí khu trú của cross-Hessian, thay cho cách bốc thư viện phân tầng ngẫu nhiên. Đây là cơ hội để biến câu chuyện modality thành một phần tất yếu.
  - **Second-order saliency (OBD/OBS) và interaction screening:** đây là tiền thân tự nhiên của R.
- Có bằng chứng đi ngược chiều cần đối diện: một nghiên cứu tháng 12/2026 thấy rằng trong RLVR, đóng băng vision tower ảnh hưởng tới hiệu năng ít hơn đáng kể so với đóng băng LLM.

**5. Sức mạnh thống kê.**
- Cận (12) với M = 4, n = 64 cụm, δ = 0,05 cho **≈ 0,40 đơn vị reward**. Con số này vô nghĩa khi ngưỡng cải thiện là τ = 0,01.
- Proposal tự tính rằng cần khoảng 1.537 cụm, trong khi pilot có 64–128.
- Thêm vào đó, tín hiệu thăm dò ở bậc η³, nhỏ hơn rất nhiều so với nhiễu của policy gradient.

Đề xuất:
- Dùng kiểm định ghép cặp có tính phương sai (các checkpoint dùng chung prompt), ví dụ empirical Bernstein trên hiệu số.
- Phân tích tỷ lệ tín hiệu trên nhiễu (SNR) của Q̂ trước khi chạy.
- Thêm một thí nghiệm có tương tác cài sẵn ở quy mô nhỏ (ViT nhỏ + LM nhỏ, task tổng hợp mà LM ban đầu không đọc được một đặc trưng ảnh). Ở đó cặp đúng được biết nhờ duyệt hết, nên kiểm được năng lực phát hiện trước khi chạy Qwen3-VL-4B.

**6. Độ phức tạp và một baseline ngây thơ còn thiếu.**
- §5.8 (bán kính bảo vệ với Ω^π + Ω^Z) trực giao với insight chính, và công thức (15) không được suy dẫn. Nên chuyển nó thành hạ tầng chung cho mọi bộ chọn và không nhận là đóng góp.
- Baseline thiếu là successive halving hoặc racing trên chính thư viện. Racing cần tối thiểu H = 2, vì theo Mệnh đề 1 lợi ích bằng 0 khi H = 1. Duyệt hết 25 mask × 2 bước = 50 bước, so với 36 bước của V6. Vậy ở thư viện 5×5, V6 chỉ tiết kiệm khoảng 1,4 lần trong khi đo một đại lượng thay thế thay vì đo trực tiếp U₂.
- Lợi thế thật của V6 nằm ở **tỷ lệ tăng chi phí**: n_V + n_L lượt thăm dò để có bảng n_V × n_L, so với n_V·n_L lượt chạy của racing. Với thư viện 16×16, V6 cần khoảng 68 bước còn racing cần khoảng 578. Pilot nên được thiết kế ở quy mô mà khác biệt tuyến tính và bậc hai này hiện ra rõ.

**Vấn đề nhỏ:**
- Mệnh đề 3 loại trừ đúng lớp phương pháp chứa V6 và các đối thủ tự nhiên của nó, nên chỉ có giá trị minh họa.
- Luật max hai chiều chưa có cơ sở.
- Ký hiệu i, j được dùng cho prompt, nhóm và cặp ẩn cùng lúc.
- §6.3 dựa vào file ngoài, và các link dạng /Users/... người đọc không mở được.

## Ba bài test thử lửa

1. **Bài test rút gọn: đạt.** Bỏ §5.8, chiều thứ hai, phân tầng và cross-fitting thì lõi (thăm dò + cầu nối + xác nhận) vẫn đứng được. Nhưng điều đó cũng có nghĩa các phần kia nên rút khỏi danh sách đóng góp.
2. **Bài test ngược (bác bài trong 3 câu):**
   - Hiện tượng nhắm tới (cặp cả hai thành viên ngoài mask, chỉ có giá trị khi cùng mở) chưa được chứng minh là phổ biến. Thư viện 4×4 bó chỉ phủ khoảng 10⁻⁵ không gian cặp.
   - Cầu nối I₃ = 5R dựa trên GD, trong khi thuật toán dùng AdamW. Ngay trên ví dụ của tác giả, cập nhật theo dấu cho I₃ = 3R.
   - Câu chuyện modality không gánh phần lập luận nào, và thay một bó 1/8 ngân sách một lần ở đầu task khó tạo hiệu ứng vượt ngưỡng phân giải mà chính proposal tính ra.
3. **Bài test giá trị lâu dài: đạt một nửa.** Insight độc lập với backbone, nhưng hệ số định lượng phụ thuộc optimizer.

## Gợi ý cách viết lại đóng góp cho V7 (theo dạng "cơ chế X → giới hạn Y → thiết kế Z → bảo đảm W")

> **X:** Khi hai khối cùng học, lợi ích H bước của một nhóm chứa thành phần c = K·P·p, tức phản ứng gradient trước chuyển động của đối tác. Thành phần này vô hình với mọi tiêu chí bậc nhất trên quỹ đạo của mask gốc.
> **Y:** Vì vậy bộ chọn dựa trên gradient bỏ sót những cặp mà cả hai thành viên đều ngoài mask.
> **Z:** Một lần thăm dò ở nhánh gửi đo được phản ứng của *toàn bộ* nhánh nhận chỉ bằng một lần backward. Kết hợp với thiết kế ±1 kiểu group testing, ta khôi phục được ma trận tương tác n_V×n_L bằng O(n_V + n_L) lượt thăm dò.
> **W:** Dưới GD, I₃ = 5R ở bậc dẫn đầu với mọi chế độ gradient. Kèm theo đó là phiên bản tương ứng cho sign descent hoặc Adam.

Theo tôi, đây là phiên bản V6 có cơ hội được accept nhất. Nó chuyển trọng tâm từ "tìm cặp trong thư viện nhỏ" sang "đo tương tác với chi phí tuyến tính", vốn là điểm mạnh thật mà hiện đang bị chôn ở §5.4.

Tôi đã gửi kèm hai file: `bridge_check.py` kiểm tra lại Mệnh đề 1–2, còn `optimizer_check.py` cho các con số I₃/R dưới Adam và sign. Nếu cần, tôi có thể lưu bản review này thành doc giống `review_proposal_v6.md` để bạn theo dõi khi sửa sang V7.