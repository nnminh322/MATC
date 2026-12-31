Tôi kiểm tra nhanh hai công trình gần nhất với giả thuyết bất đối xứng Vision–Text của bạn (CPO và AIM), vì độ mới của paradigm phụ thuộc vào chúng. Sau đó tôi đánh giá lại ở tầng paradigm.

# Đánh giá lại V6 ở tầng paradigm

Bạn nói đúng. Review trước chấm V6 theo câu hỏi do chính V6 đặt ra ("tìm lại cặp ticket mà rollout bỏ sót") và đi sâu vào việc câu hỏi đó được chứng minh chặt đến đâu. Tôi đã bỏ qua câu hỏi quan trọng hơn: paradigm của bạn có đứng được không, và V6 có còn phục vụ nó không. Ý "câu chuyện modality không chịu lực" trong review trước thực ra chính là triệu chứng của vấn đề này, nhưng tôi lại xếp nó ở mục 4, sau phần toán.

**Trả lời ngắn:**
- **Paradigm của bạn đứng được, tôi xác nhận.** Nó chỉ ra một structural gap thật, không phải delta gap. Có hai mắt xích logic cần gia cố trước khi xây method.
- **V6 đã trượt khỏi paradigm ở cả hai trục.** Chẩn đoán trong đoạn phân tích bạn dán (về `vision_ticket_after_text_adaptation.md`) áp dụng cho V6 còn rõ hơn. Tôi chỉ đọc bản tóm tắt đó, chưa mở file gốc và V4.

## 1. Paradigm của bạn ở dạng sắc nhất

Hai gap của bạn thực ra là hai mặt của **một** cơ chế. Rollout calibration ở đầu text đánh giá tầm quan trọng của tham số Vision **qua bộ lọc là cách LLM hiện đang đọc ảnh**. Với nhánh Vision, bộ lọc này làm hỏng cả hai quyết định mà việc chọn ticket phải đưa ra:

- **Quyết định học (plasticity):** tín hiệu nhỏ và nhiễu, có lúc bằng 0 chỉ vì LLM chưa đọc hướng đó.
- **Quyết định bảo toàn (stability):** những hướng biểu diễn mà task cũ đọc còn task mới thì không, hoàn toàn vô hình với reward của task mới. Vì không replay nên cũng không còn kênh nào khác để thấy chúng.

Phần mà bộ lọc che mất (những hướng ảnh không được đọc) cũng chính là nơi Vision bị quên. Vậy "vision quên mạnh hơn" (gap 1) và "tín hiệu chọn ticket nằm ở đầu text" (gap 2) không phải hai vấn đề rời nhau. Cái thứ hai giải thích vì sao cái thứ nhất không được phát hiện và ngăn chặn.

**Vì sao đây là structural gap.** Mọi bộ chọn ticket dựa trên gradient hoặc rollout trong RLVR đều ngầm giả định "tầm quan trọng = độ nhạy của reward task hiện tại". Với tham số Text, giả định này tạm ổn vì đầu ra được quan sát trực tiếp. Với tham số Vision, nó hỏng về mặt cấu trúc.

**Phân biệt với hai công trình gần nhất.** Đây là phần bắt buộc phải viết rõ:
- **CPO:** quy quên về sự lệch mục tiêu: KL được tính trên dữ liệu task hiện tại, trong khi quên đến từ việc hành vi trôi trên phân phối của task cũ. Theo abstract, CPO không đề cập việc xử lý tham số vision encoder và LLM khác nhau. Lệch của bạn là lệch **qua readout**, tồn tại ngay cả bên trong task hiện tại và đặc thù cho Vision. Hai cái trực giao nhau, nên bạn có thể xây trên CPO thay vì cạnh tranh với nó.
- **AIM:** đây là mối đe dọa lớn hơn về tính mới. Bài này đã khẳng định VLM có các phần huấn luyện bất đối xứng, regularization toàn cục thiên về decoder ngôn ngữ lớn và để các lớp chiếu thị giác nhỏ hơn bị can nhiễu, rồi dùng mask theo độ nhạy riêng từng modality. Lý do bất đối xứng của AIM là **quy mô tham số**. Lý do của bạn phải là **khả năng quan sát qua tín hiệu reward, trong RLVR không nhãn**. Nếu không nói rõ điều này, reviewer sẽ viết "AIM đã làm asymmetric masking".

## 2. Hai mắt xích cần gia cố

**(a) Đọc theo nghĩa đen, gap 1 và gap 2 đang mâu thuẫn nhau.** Gap 2 nói gradient về Vision "rất nhỏ", gap 1 nói embedding Vision "drift nhanh hơn". Với SGD, gradient nhỏ thì drift chậm. Paradigm cần chỉ ra cơ chế nối hai điều này. Có ba ứng viên, đều kiểm chứng được:

1. **Optimizer thích nghi.** Adam chuẩn hóa theo từng tọa độ, nên gradient nhỏ và nhiễu vẫn tạo ra bước cập nhật đáng kể theo hướng gần ngẫu nhiên. Kết quả là Vision dịch chuyển mà không học được gì.
2. **Khuếch đại do lan tỏa.** Một thay đổi nhỏ ở ViT làm thay đổi mọi token ảnh, nên ảnh hưởng tới mọi câu hỏi về ảnh đó.
3. **Tự do không bị quan sát.** RL's Razor cho thấy RL on-policy ngầm ưu tiên các nghiệm có KL nhỏ nhất so với chính sách gốc. Nhưng KL đó chỉ được đo trên đầu ra của input hiện tại. Thay đổi Vision theo hướng không được đọc không bị phạt gì.

Tôi đề nghị thay phát biểu "vision chứa nhiều thông tin hơn, drift nhanh hơn" bằng **"nhánh Vision có tín hiệu yếu và có phần thay đổi không được quan sát lớn hơn"** (gộp ứng viên 1 và 3). Như vậy "drift nhanh" trở thành "drift không được giám sát". Phát biểu này chính xác hơn, dễ bảo vệ hơn, và nối được hai gap theo quan hệ nhân quả.

**(b) Cách sửa ngây thơ cho gap 1 là đóng băng ViT.** Nếu đóng băng ViT gần như không làm mất khả năng học trên MRCL, gap 1 tan biến với lời giải đơn giản nhất. Bằng chứng hiện có đang nghiêng về phía này:
- Một nghiên cứu tháng 12/2026 thấy đóng băng vision tower ảnh hưởng tới RLVR ít hơn đáng kể so với đóng băng LLM.
- Bài mà chính V6 trích cũng ghi nhận độ chính xác probe của vision encoder khá ổn định suốt quá trình RL.

Paradigm phải chỉ ra một trade-off thật: có ít nhất vài task (ví dụ ảnh y khoa, biểu đồ tài chính) cần Vision thay đổi mới học được.

**(c) MTH nên được dùng làm điểm tựa chứ không phải mối đe dọa.** Thử 20 mask ngẫu nhiên 1% khác nhau, tất cả đều đạt hiệu năng tương đương dù gần như không chia sẻ tham số. Nếu điều này cũng đúng với ticket Vision, thì xếp hạng theo lợi ích học (việc rollout calibration đang làm) là xếp hạng một đại lượng gần phẳng và nhiễu. Thứ thực sự khác nhau giữa các ticket là **rủi ro quên**, mà với Vision lại vô hình từ đầu text.

Từ đó paradigm có được cảm giác "Aha" nhưng tất yếu: **với Vision, hãy chọn ticket theo rủi ro trong số các ticket đã đủ khả năng học, thay vì chọn theo lợi ích.**

## 3. V6 nằm ở đâu so với paradigm này

| Trục | Paradigm của bạn | V6 |
|---|---|---|
| Bất đối xứng quên | Là trung tâm | Bỏ tường minh ("Không giả định ViT luôn gây quên mạnh hơn LLM"). Quên chỉ còn là ràng buộc chung (§5.8) và tiêu chí đánh giá (§8) |
| Tín hiệu nằm ở đầu text | Là mâu thuẫn cần gỡ | Giữ policy gradient của reward làm trọng tài duy nhất. Đổi "nhỏ" thành "bằng 0 có điều kiện". Coi lệch thang và nhiễu là dễ sửa (§1.2) |
| Vai trò của Vision | Nhánh đặc biệt | Bị đối xứng hóa: điểm mù hai chiều, thử cả V→T lẫn T→V |
| Tiêu chí chọn | Rủi ro, kèm điều kiện đủ học | Lợi ích học ngắn hạn U_H |
| Độ mạnh tín hiệu | Tín hiệu yếu chính là vấn đề | Đo hiệu số bốn ô của *thay đổi* gradient, tức tín hiệu còn yếu hơn gradient gốc |

V6 là một câu trả lời được xây cẩn thận cho **câu hỏi khác**: điểm mù đồng thích nghi khi học thưa trong RL đa phương thức. Về bản chất nó là một bài về plasticity.

Điều trớ trêu là phần trung thành nhất với paradigm của bạn trong V6 lại là **w^Z ở §5.8**. Đó là độ nhạy của biểu diễn Z được đo trực tiếp, "kể cả hướng LLM hiện ít đọc", tức một tín hiệu thuần Vision không đi qua rollout. Hiện nó chỉ là heuristic phụ dùng chung cho mọi bộ chọn và không được nhận là đóng góp.

**Về câu hỏi cuối trong đoạn bạn dán** (mini-decoder của V4 hay "train Text trước"): cả hai đều tìm cách lấy **tín hiệu học** tốt hơn cho Vision, một bên qua bộ đọc giả, một bên bằng cách chờ bộ đọc thật thích nghi. Theo paradigm trên, đây là một lưỡng nan giả. Quyết định quan trọng với Vision là rủi ro, và rủi ro nằm trong không gian biểu diễn Z: nó không cần decoder phụ, cũng không cần gradient RL truyền ngược qua LLM. Reward ở đầu text chỉ cần xác nhận rằng ticket "đủ học", và MTH gợi ý rằng điều đó dễ đạt.

## 4. Chuỗi Gap → Insight → Method → Contribution nếu bám paradigm

- **Gap:** mọi bộ chọn ticket trong RLVR đo tầm quan trọng của Vision qua readout hiện tại của đầu text. Tín hiệu này yếu cho việc học và mù với rủi ro quên, mà phần bị che lại đúng là nơi Vision quên.
- **Insight:** với nhánh Vision, lợi ích học và rủi ro quên nằm ở hai phần khác nhau của không gian biểu diễn. Lợi ích nằm ở phần readout đang đọc. Rủi ro nằm ở phần thay đổi phụ kéo theo, ngoài phần được đọc. Rollout chỉ thấy phần thứ nhất.
- **Method (ở tầng paradigm):**
  - Ticket Text chọn bằng rollout như cũ, vì đó là tín hiệu tự nhiên của nhánh này.
  - Ticket Vision chọn theo **tính chọn lọc**: trên ảnh của task hiện tại (không replay), đo xem cập nhật của từng nhóm tác động lên Z bao nhiêu ở phần được đọc so với phần không được đọc. Chọn nhóm có tính chọn lọc cao trong số các nhóm đủ khả năng học.
  - Tích lũy thống kê rủi ro theo nhóm qua các task, tái sử dụng bộ máy §5.8.
  - Probe thay đối tác của V6 có thể giữ làm module phụ cho plasticity, nhưng không còn là trung tâm.
- **Contribution:** chỉ ra cơ chế (tín hiệu bị lọc qua readout) gây ra giới hạn (rollout calibration mù với rủi ro của Vision khi không replay), từ đó thiết kế tiêu chí chọn ticket Vision trong không gian biểu diễn. Tính chất: không cần replay, không cần mạng phụ, không phụ thuộc độ lớn gradient RL về ViT.
- **Điều kiện biên có thể bác bỏ:** giả định rằng drift trên ảnh task hiện tại đại diện được cho drift trên ảnh task cũ, tức hai task dùng chung đặc trưng. Nếu miền ảnh khác hẳn nhau (y khoa so với bản đồ), giả định này có thể vỡ, và đó là chỗ phải kiểm tra.

## 5. Xác nhận cần có trước khi viết method

Ba thí nghiệm go/no-go, xếp theo thứ tự:

1. **E1: Bất đối xứng có thật không?** Ở cùng mức Learn trên task mới, so ba cấu hình: chỉ mở ticket Vision, chỉ mở ticket Text, và đóng băng ViT. Đo Forget trên task cũ.
   - Đi tiếp nếu: Vision gây quên nhiều hơn trên mỗi đơn vị học, **và** đóng băng ViT làm mất học rõ rệt ở ít nhất một task.
   - Nếu vế sau không xảy ra, gap 1 không còn đứng được.
2. **E2: Cơ chế drift là gì?** Tách dịch chuyển của Z trên ảnh task hiện tại thành phần được đọc và phần không được đọc. Kiểm tra xem phần không được đọc có dự báo mức quên tốt hơn độ lớn dịch chuyển tham số và tốt hơn điểm rollout hay không. Đo thêm độ khớp giữa bước cập nhật ViT thực tế và gradient ước lượng trên một batch độc lập, cho cả Adam và SGD, để kiểm chứng mắt xích "tín hiệu yếu dẫn tới drift không học".
3. **E3: Nên chọn ticket theo lợi ích hay theo rủi ro?** Với nhiều ticket Vision ngẫu nhiên cùng ngân sách, so độ trải của lợi ích học với độ trải của mức quên.
   - Lợi ích phẳng, mức quên trải rộng: paradigm của bạn đúng, chọn theo rủi ro.
   - Lợi ích trải rộng: đó là thế giới của V6.

E3 gần như miễn phí. Bảng 25 mask trong pilot V6 đã có sẵn, chỉ cần thêm phần đánh giá quên trên MedBookVQA cho cùng các checkpoint. Kết quả này sẽ quyết định hướng đi tiếp theo.

Nếu bạn muốn, tôi có thể viết lại phần Động lực và Research gap của V7 theo khung này, ở tầng ý tưởng và chưa đưa toán vào.