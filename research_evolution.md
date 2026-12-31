# Từ bảo toàn quan hệ ảnh–ngôn ngữ đến chọn cặp tham số có thể học cùng nhau

*Lịch sử phát triển đề tài · 16/12/2026 · Đọc tiếp [proposal V6](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md)*

## 1. Nhìn lại câu hỏi gốc

Một ảnh có thể chứa cả vật thể, chữ và quan hệ không gian. Câu hỏi hiện tại chỉ đòi hỏi một phần thông tin ấy. Phần thưởng còn phụ thuộc vào những gì mô hình thực sự đã dùng để sinh câu trả lời. Nếu một nhóm Vision nhận gradient gần 0, có ít nhất ba cách giải thích.

1. Nhóm đó đã làm tốt việc cần làm.
2. Nhóm đó quan trọng đối với một câu hỏi cũ mà hiện tại không ai hỏi.
3. Nhóm đó có thể học được điều hữu ích, nhưng LLM chưa biết đọc tín hiệu mà nó tạo ra.

Cùng một quan sát dẫn tới ba quyết định khác nhau. Có thể để nguyên, cần bảo vệ, hoặc cần cho học cùng nhóm ở nhánh kia. Đây là lý do một bảng xếp hạng gradient ở một thời điểm khó giải quyết trọn vẹn bài toán.

**Đánh giá hiện tại.** Trực giác bền vững nhất của đề tài là khoảng cách giữa nội dung ảnh, nội dung được hỏi và nội dung mà rollout thực sự giám sát. Qua các phiên bản, đối tượng cần dự đoán đã thay đổi hai lần. Trước hết là rủi ro đánh mất chức năng cũ. Tiếp theo là khả năng học được chức năng mới. V6 biến câu hỏi thứ hai thành một phép thử trên cặp tham số, giữ câu hỏi thứ nhất làm điều kiện đánh giá riêng của continual learning. 

### Toàn cảnh các lần sửa đổi

| Chặng | Căn cứ dự kiến để mở một nhóm | Phản biện quyết định | Kết quả sau sửa đổi |
|---|---|---|---|
| [Bản đầu](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal.md) | Ít làm trôi quan hệ ảnh–ngôn ngữ | Tương tự biểu diễn chỉ là chỉ dấu của hành vi | Chuyển sang đo thay đổi phân phối đầu ra |
| [V2](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v2.md) | Nhóm có thể bù sai lệch cho nhánh kia theo Fisher chéo | Có thể bù rất đẹp trên mẫu fit nhưng làm hại ảnh độc lập. Bộ chọn và optimizer còn dùng các đại lượng khác nhau | Kiểm tra ngoài mẫu, xét cả cặp và thống nhất bài toán tối ưu |
| [V3](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v3.md) | Cặp giảm chi phí bảo toàn trong miền bước khả thi | Cơ chế bù không giải quyết việc rollout chưa cho biết cần học gì từ ảnh | Tách tín hiệu **cần học** và **cần giữ** |
| [Thử giám sát cục bộ](/Users/nnminh322/Desktop/personal/Continual/vlm/research_gap_vision_ticket.md) | Dùng một sự kiện thị giác suy ra từ nhãn | Quy tắc phụ thuộc vào cấu trúc riêng của Navigation | Chuyển sang ảnh, câu hỏi và đáp án chung |
| [V4](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v4.md) | Sau khi sửa ViT, đầu dò đọc đáp án tốt hơn | LLM có thể bỏ qua đúng hướng đầu dò khai thác, hoặc cần một phép xoay mà đầu dò không nhận ra | Đo bằng chính sách thật và reward |
| [V5](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v5.md) | Xu hướng giá trị Vision khi Text học trước | Mở ViT làm đổi gradient của cả hai nhánh. Dự báo có thể sai ngay khi xu hướng chỉ học Text hoàn toàn tuyến tính | Thử hai chiều và cho hai nhánh học chung từ cùng điểm đầu |
| [V6](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md) | Nhóm trở nên có ích với một đối tác xác định, vượt lựa chọn thay thế cùng chi phí | Thăm dò có thể bỏ lỡ cặp hiếm. Hiệu ứng có thể chìm trong nhiễu RL | Đo riêng độ phủ ứng viên, khả năng chọn đúng, chi phí và mức quên |

Ba bản phản biện mô phỏng theo tiêu chí ICML cho V2, V4 và V5 đều nghiêng về Reject nếu nộp ngay. Mỗi lần, lý do chính nằm ở một phép suy luận khác nhau. V2 chuyển từ khả năng bù lý tưởng sang bước học thực. V4 chuyển từ khả năng đọc của đầu dò sang lợi ích của policy. V5 chuyển từ quỹ đạo chỉ Text sang quỹ đạo hai nhánh. Cả ba đều khuyến nghị kiểm chứng cơ chế ở quy mô nhỏ. Với các bản đầu và V3, đây là tổng hợp hồi cứu từ bản thảo và các quyết định đổi hướng. Những ví dụ số trong tài liệu này là kiểm tra toán học, trừ khi ghi rõ là kết quả từ công trình khác.

## 2. Chặng đầu — Cần bảo vệ cái gì?

Các bản lưu cho thấy ba cách đặt vấn đề nối tiếp nhau. [Bản ngày 16/10](/Users/nnminh322/Desktop/personal/Continual/vlm/archive/proposal-before-three-section-rewrite-20261021.md) xem độ nhạy lịch sử và việc neo giao diện là căn cứ để định hướng cập nhật. [Bản ngày 21/10](/Users/nnminh322/Desktop/personal/Continual/vlm/archive/proposal-before-heterogeneity-rewrite-20261023.md) đưa nhóm channel MLP vào quyết định nơi được học. [Bản ngày 23/10](/Users/nnminh322/Desktop/personal/Continual/vlm/archive/proposal-before-alignment-restructure-20261102.md) đặt rõ sự chênh lệch giữa đóng góp học mới và khả năng làm trôi chức năng khác.

[Bản gốc hiện tại](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal.md) đi thêm một bước. Nếu cả hai nhánh cùng thay đổi nhưng vẫn phối hợp tốt, phạt riêng từng nhánh có thể quá chặt. Vì vậy bản này theo dõi cấu trúc tương tự giữa trạng thái ảnh và trạng thái dùng để dự đoán đáp án trong decoder, rồi dùng độ nhạy của cấu trúc đó để chọn vùng cập nhật.

**Điểm cần phản biện.** Hai tập trạng thái có thể cùng quay và giữ nguyên tích vô hướng, trong khi đầu ra đọc theo một hướng cố định lại thay đổi. Ngược lại, một thay đổi ở tọa độ mà đầu ra không dùng có thể làm cấu trúc tương tự biến động mạnh. Giữ quan hệ trên ảnh mới cũng chưa cho biết quan hệ trên ảnh cũ còn nguyên vẹn.

**Điều giữ lại.** Đo hai phía trong cùng ngữ cảnh ảnh và câu hỏi. Dùng nhóm MLP làm đơn vị có thể can thiệp. Luôn đi tới câu trả lời sinh tự do trước khi kết luận đã bảo toàn một năng lực.

## 3. V2 → V3 — Một nhóm ít tự cải thiện task mới vẫn có thể đáng mở

### Giả thuyết bù

**Bằng chứng ban đầu.** [Phản biện V2](/Users/nnminh322/Desktop/personal/Continual/vlm/review_proposal_v2.md) dẫn kết quả từ [CPO, Phụ lục G](https://arxiv.org/html/2607.04364v4#A7) về mức giảm điểm Navigation sau khi học We-Math2.0. Kết quả xác lập hiện tượng quên trong chuỗi đó. Muốn quy nguyên nhân cho việc bỏ qua tương tác giữa hai nhánh, cần giữ cố định không gian cập nhật, điểm neo và optimizer rồi so Fisher đầy đủ với Fisher chỉ còn các khối trên đường chéo. Chỉ đưa thêm khối chéo vào một khai triển KL đã biết cũng chưa đủ tạo đóng góp mới.

[V2](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v2.md) xét một thay đổi Vision $a$ và thay đổi Text $b$. Xấp xỉ chi phí làm lệch phân phối cũ bằng dạng toàn phương

$$
a^\top F_{VV}a+2a^\top F_{VL}b+b^\top F_{LL}b.
$$

Khi hạng chéo âm đủ lớn, một bước Text có gradient task mới gần 0 vẫn có thể giúp bảo toàn hành vi cũ. Đây là lần đầu giá trị của một nhóm được đặt rõ trong quan hệ với nhóm khác.

### [Phản biện V2](/Users/nnminh322/Desktop/personal/Continual/vlm/review_proposal_v2.md) đã làm thay đổi điều gì?

| Phản biện | Bằng chứng hoặc hậu quả | Sửa đổi đi vào V3 |
|---|---|---|
| Hai nhánh đều nhạy chưa đủ để bù được nhau | Cần sai lệch của hai phía có phần dự báo được lẫn nhau trên ảnh độc lập | Diễn giải bù như hồi quy thay đổi log xác suất. Tách lợi ích lý tưởng khỏi sai số ước lượng |
| Khối chéo mẫu có thể chỉ phản ánh nhiễu | Trong ví dụ Fisher chéo thật bằng 0, tỷ lệ drift sau/trước bù là **0,501 trên mẫu fit** nhưng **1,934 trên quần thể** | Đánh giá trên tập khác, co khối chéo và kiểm tra chất lượng bước bù |
| Xóa từng phần tử trái dấu có thể làm mất tính bán xác định dương | Hai ma trận đầu vào đều có trị riêng nhỏ nhất dương. Sau lọc có trị riêng khoảng **−0,096** | Dùng phép co bảo toàn tính bán xác định dương |
| Phần bù Schur, lợi ích tối ưu và bước thực không luôn đồng nhất | Có nhiều điểm neo, chi phí khác nhau hoặc ràng buộc chuẩn thì thứ hạng có thể đổi. Co bước trên một tia có thể đứng yên dù còn hướng tốt | Dùng chung bài toán có ràng buộc. Tách vai trò sàng lọc của công thức gần đúng khỏi quyết định cuối |
| Chọn tham lam từng nhóm có thể bỏ lỡ cặp đúng | Ví dụ ba tọa độ cho điểm $Q=2{,}21$ khi chọn đơn, trong khi cặp bổ trợ đạt $50{,}25$ | Đề xuất cả nhóm đơn và cặp, rồi thử hoán đổi |
| Fisher hoặc KL nhỏ chưa bảo toàn quyết định | Hai xác suất 0,501 và 0,499 đổi chỗ làm đổi argmax dù KL rất nhỏ | Báo cả phân phối, biên quyết định và đáp án sinh tự do |
| Không gian tọa độ có thể làm sai cách tính ngân sách | Một hệ số học được có thể làm đổi hàng nghìn trọng số. Cách chuẩn hóa cơ sở ảnh hưởng thứ hạng | Tách số bậc tự do, số trọng số, bộ nhớ, số lượt truyền ngược và GPU-giờ |
| Chưa cô lập đóng góp đa phương thức | Phép bù khả dụng giữa nhiều loại khối bất kỳ | So bù cùng nhánh, khác nhánh, phân hoạch ngẫu nhiên. Tách ảnh hưởng bộ chọn khỏi optimizer |

Các số 0,501, 1,934 và −0,096 đã được tính lại từ [ví dụ gốc](/Users/nnminh322/Desktop/personal/Continual/vlm/review_proposal_v2.md#L60). Chúng là phản ví dụ toán học về rủi ro ước lượng.

### Vì sao V3 chặt chẽ hơn mà vẫn lệch trọng tâm?

[V3](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v3.md) làm rõ bài toán bảo toàn nhiều điểm neo, kiểm tra năng lực của không gian cập nhật và yêu cầu đo lợi ích ngoài mẫu. Tuy nhiên, ngay cả một ma trận Fisher cũ hoàn hảo cũng chưa cho biết nhóm nào có thể học một chi tiết mới mà chính sách chưa sử dụng.

Đây là bước ngoặt chính. **Bù sai lệch cũ** và **làm phát sinh khả năng học mới** đều có thể khiến một nhóm gradient nhỏ đáng mở, nhưng lý do và phép kiểm chứng khác nhau. Fisher chéo của phân phối cũ và Hessian chéo của reward mới là hai đối tượng khác nhau. V6 không đồng nhất chúng.

## 4. Từ nhãn thị giác thủ công tới V4 — Làm sao nhận diện bằng chứng cần học?

[Ghi chú sau V3](/Users/nnminh322/Desktop/personal/Continual/vlm/research_gap_vision_ticket.md) chia một lỗi thành ba vị trí có thể xảy ra. ViT chưa biểu diễn được chi tiết, giao diện không truyền được nó, hoặc LLM chưa dùng nó. Với giả thiết đường đi ngắn nhất duy nhất trên lưới bốn hướng và hố là vật cản duy nhất, có thể suy ra một số vị trí hố từ góc rẽ trong đáp án. [Mã tạo bằng chứng Navigation](/Users/nnminh322/Desktop/personal/Continual/vlm/navigation_evidence.py) minh họa phép kiểm tra này.

**Phản biện về tính tổng quát.** Quan hệ giữa góc rẽ và hố phụ thuộc luật của thế giới trên lưới. Chuyển sang tài liệu, biểu đồ hay hình học buộc tác giả phát minh lại cách tạo nhãn. Có thể giữ nó như một phép đánh giá cục bộ trên một task.

**Cách sửa ở [V4](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v4.md).** Dùng chung bộ ba ảnh, câu hỏi, đáp án. Cho bản sao ViT thử học rồi fit lại đầu dò trước merger. Xếp hạng nhóm theo đóng góp dọc đường thay đổi, sau đó kiểm tra lại cả ticket trên ảnh độc lập. Đổi ảnh giúp kiểm tra một phần shortcut. V4 cũng tách học thuần RL sau reset khỏi giữ bước khởi động có giám sát.

### [Phản biện V4](/Users/nnminh322/Desktop/personal/Continual/vlm/review_proposal_v4.md) — Cùng đầu dò, khác giá trị RL

Trong ví dụ hai nhóm $Z=X(2v_1,v_2)$, đầu dò được phép tự chọn hướng đọc mới. LLM thật đọc theo $(0{,}1,1)$. Cả ba kiểm tra của đầu dò đều ưu tiên nhóm 1.

| Nhóm | Mức giảm loss đầu dò | Mức tăng reward sau một bước gradient chính xác |
|---|---:|---:|
| 1 | **0,39116** | 0,00250 |
| 2 | 0,18056 | **0,06218** |

Nhóm 2 giúp reward tăng gần 25 lần nhóm 1 trong phép tính này. Ở chiều ngược lại, phép xoay $Z=X(\cos a,\sin a)$ giữ nguyên khả năng giải mã của đầu dò học lại, nhưng giúp một decoder chỉ đọc tọa độ thứ hai. Cả dương tính giả và âm tính giả đều có thể xảy ra.

Còn ba đứt đoạn khác. Phân bổ tác động trên đường thay đổi toàn ViT chưa đo tác động khi thay riêng một nhóm. Giảm log-loss của đáp án chuẩn chưa bảo đảm tăng reward lấy mẫu hay điểm greedy. Mở mask cũng không tạo ra cập nhật nếu gradient RL vẫn luôn bằng 0. Điều kiện đối xứng quay của hướng đọc tương lai có thể cứu thứ hạng trong mô hình đơn giản, nhưng chính giả thuyết về độ phủ không đều khiến điều kiện này đáng nghi ngờ.

**Các yếu tố có thể làm sai kết luận.** V4 vừa chọn nhóm trong nhánh vừa cân nhắc cấp bao nhiêu tham số cho Vision. Cần giữ ngân sách mỗi nhánh cố định khi đánh giá thứ hạng, sau đó so riêng với cấp toàn bộ cho Text. Bán kính lịch sử cũng có thể làm một nhóm xếp thấp chỉ vì được phép dịch chuyển ít. Cuối cùng, sáu lượt học thử ViT và tối đa 12 ứng viên xác nhận cần được tính vào chi phí. Với 512 ảnh tạo tối đa 256 cặp độc lập, tăng số lần bootstrap không tạo thêm bằng chứng độc lập cho quyết định mở ViT.

**Điều giữ lại.** Đo ngoài mẫu, thay một nhóm với chi phí tương đương, cho chính VLM sinh tự do, và kiểm tra thêm lợi ích của việc mở ViT so với giữ nguyên ViT. [Demo chữ số](/Users/nnminh322/Desktop/personal/Continual/vlm/vision_calibration_demo.py) chỉ cho biết phép thử có thể phát hiện tín hiệu trong mô hình giả lập.

## 5. Từ V4 tới V5 — Đo ở thời điểm nào?

[Ghi chú sau V4](/Users/nnminh322/Desktop/personal/Continual/vlm/vision_ticket_after_text_adaptation.md) thay đầu dò bằng chính LLM sau một đoạn học thật. Nếu LLM biết dùng ảnh tốt hơn, nhóm ViT ban đầu không nhận gradient có thể có ích ở thời điểm $T$. Phép làm này lấy được phản hồi của chính sách thật và dùng lại verifier, không đòi hỏi suy ra nhãn ảnh mới.

**Phản biện đầu tiên.** Nếu chỉ cần đợi Text thích nghi thì hiệu chuẩn lại ở $T$ đã giải quyết phần lớn vấn đề. Giá trị mới xuất hiện cũng chưa chắc là giá trị lớn nhất. [V5](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v5.md) vì thế giữ cả điểm muộn $q_g$, điểm lợi ích mới $s_g$ và dự báo $f_g=q_g+(H/T)s_g$. Giả thuyết bổ sung là xu hướng thay đổi trong cách đọc ảnh có thể dự báo nhóm nào vượt lên trong $H$ bước tiếp theo.

**Điều V5 làm được.** [Ví dụ ba quỹ đạo](/Users/nnminh322/Desktop/personal/Continual/vlm/check_proposal_v5.py) cho cùng bảng điểm muộn nhưng có trường hợp A vượt B, có trường hợp B tiếp tục dẫn. Khi xu hướng bão hòa, hai mốc có thể giống hệt trường hợp tăng và dự báo vẫn sai. Phải phân biệt lợi ích của đợi Text học, dùng lịch sử và thử thêm mask.

### [Phản biện V5](/Users/nnminh322/Desktop/personal/Continual/vlm/review_proposal_v5.md) — Mở Vision làm thay đổi chính điều đang dự báo

Tất cả 48 kiểm tra của V5 đều qua. Trong mô hình minh họa ấy, bước Text luôn có độ lớn và hướng giống nhau giữa các mask. Vì vậy số kiểm tra đã qua chưa nói lên điều gì về trường hợp mở Vision làm Text đổi quỹ đạo.

[Hai phản ví dụ bổ sung](/Users/nnminh322/Desktop/personal/Continual/vlm/check_review_v5.py) giữ nguyên toàn bộ lịch sử gradient khi ViT đóng băng. Ở phản ví dụ độ cong, gradient của A trên quỹ đạo chỉ học Text tăng từ 0,08 lên 0,12, còn khi học chung giảm xuống 0,04. Ở phản ví dụ phản hồi, thêm hạng $0{,}4zv_D$. Trước khi mở Vision, cả $z$ và $v_D$ bằng 0. Một bước của D làm $z$ nhận gradient và trở thành một hướng Text đáng cập nhật.

| Mô hình | Tốt nhất trong danh sách V5 | Tốt nhất trong danh sách muộn |
|---|---:|---:|
| Ví dụ gốc | A · 0,0120 | B · 0,0100 |
| Thêm độ cong Vision | B · 0,0085 | D · 0,0092 |
| Thêm tác động từ Vision sang Text | A · 0,0120 | D · 0,0192 |

Đây là mức tăng reward kỳ vọng trong ví dụ nhỏ khi chọn hoàn hảo trong mỗi danh sách. D bị loại trước khi V5 học thử, nên đánh giá chính xác hơn trong danh sách cũng không tìm lại được D.

Cận của V5 vẫn đúng, nhưng chứa các đại lượng chưa biết ở thời điểm chọn, bao gồm độ cong tương lai và khoảng cách giữa hai quỹ đạo Text. Trong gradient ascent lý tưởng, khai triển bậc hai cho hệ số tương tác $2H-1$ thay vì $H$ của dự báo và thêm hạng cong nội bộ Vision. Sai số có thể cùng bậc với chính phần lợi ích muốn khai thác. Với các nhóm có gradient đầu bằng 0, $f_g=(1+H/T)q_g$ nên lịch sử cũng không đổi thứ hạng bên trong tập ấy.

**Điều kiện để giữ được dự báo.** Phần tăng dự kiến phải lớn hơn tổng sai số do cong trên quỹ đạo chỉ Text, dịch chuyển trực tiếp của Vision và sai lệch của Text do Vision phản hồi. Thu nhỏ bước học có thể làm cả tín hiệu lẫn sai số cùng giảm. Hơn nữa, ngay cả khi xu hướng của một hướng chiếu được giữ, optimizer vẫn có thể đổi hướng cập nhật. Ghép seed cũng không đảm bảo hai policy sinh cùng chuỗi.

**Điều giữ lại.** Đo phản ứng thật của nhánh kia, giữ đối chứng hiệu chuẩn muộn và thử cùng ngân sách. Cần để Vision thay đổi được cả cách Text học ngay trong thí nghiệm xác nhận.

## 6. V6 — Một cặp tốt có thể gồm hai thay thế đều thua nếu thử riêng

[Ghi chú hai chiều](/Users/nnminh322/Desktop/personal/Continual/vlm/bidirectional_tickets.md) đặt câu hỏi về giá trị của nhóm $j$ khi tập $S$ cùng học. Nếu $j$ có gradient bằng 0, sau một bước ở $S$ nó có thể nhận tín hiệu qua đạo hàm hỗn hợp. Trong gradient ascent đồng thời lý tưởng, lợi ích so với chưa mở thêm $j$ có thể xuất hiện ở bậc ba theo bước học. Đây là cơ sở cho phép sàng lọc hai bước. Nó chưa nói rằng thay một nhóm đang có ích bằng $j$ sẽ có lợi.

**Phản biện cần đặt với chính V6.** Nếu chỉ hiệu chuẩn lại sau một bước joint training trên mask gốc, ta vẫn chỉ thấy phản ứng đối với những nhóm đã mở. Nếu chỉ thay một nhánh mỗi lần và giữ thay đổi có lợi, ta có thể bỏ qua cặp mà hai thay thế riêng đều thua. Nếu thử mọi cặp rồi chọn tốt nhất, chi phí có thể làm phương pháp mất giá trị thực tiễn.

Vì vậy [V6](/Users/nnminh322/Desktop/personal/Continual/vlm/proposal_v6.md) thử thay có kiểm soát nhóm ở cả hai chiều rồi giữ nguyên đối tác khi lập danh sách. Trong ví dụ mới, gọi nhóm gốc là $V_0,L_0$ và hai lựa chọn thay thế là $V_1,L_1$.

| | Giữ Text $L_0$ | Đổi Text sang $L_1$ |
|---|---:|---:|
| Giữ Vision $V_0$ | 0,018 | 0,016 |
| Đổi Vision sang $V_1$ | 0,008 | **0,024** |

Nếu thử từng thay thế rồi lập tức loại phương án thua, ta dừng ở 0,018. Khi thử cả cặp từ cùng điểm đầu, ta thấy phương án 0,024. Hai lần thay riêng mất tổng cộng 0,012. Tương tác của cặp đem lại 0,018, đủ bù hai khoản mất và còn tăng thêm 0,006. Với cùng gradient ban đầu nhưng tương tác yếu, ô cuối chỉ đạt 0,008. Khi đó cần giữ cặp gốc. [Mã kiểm tra V6](/Users/nnminh322/Desktop/personal/Continual/vlm/check_proposal_v6.py) xét cả hai chiều, hai mức tương tác và 16 vị trí có thể của cặp ẩn. Đây là bài toán cố ý dựng để kiểm tra cơ chế. Không suy ra tỷ lệ thành công trên dữ liệu thật.

## 7. Bảng theo dõi các phản biện còn hiệu lực

| Câu hỏi reviewer nên tiếp tục đặt | V6 xử lý tới đâu? | Bằng chứng còn thiếu |
|---|---|---|
| Cặp này có tốt hơn hai thay thế riêng? | Học bốn cấu hình và đo reward trên ảnh độc lập | Chênh lệch có lặp lại qua seed và task hay không |
| Giá trị đến từ đúng đối tác hay đơn thuần thêm ứng viên? | Đảo đối tác, khớp số thử và GPU-giờ | So với tìm kiếm ngẫu nhiên và hiệu chuẩn lại sau khi học chung |
| Cơ chế có thực sự đa phương thức? | Thay nhóm khác nhánh, so cùng nhánh, kiểm tra thay ảnh | Lợi ích còn phụ thuộc ảnh sau khi kiểm soát định dạng và độ dài |
| Có giữ kiến thức cũ tốt hơn? | Giới hạn thay đổi theo lịch sử, đánh giá ma trận điểm toàn chuỗi | Giảm quên ở cùng mức tiếp thu. Lý thuyết bậc ba không bảo đảm điều này |
| Tín hiệu có đủ lớn để đo? | Tách prompt, ước lượng ngoài mẫu, báo sai số | Phương sai thực của rollout, tỷ lệ tín hiệu hữu ích trên chi phí |
| Cặp hữu ích chưa từng được thử thì sao? | Lấy mẫu nhóm ngoài mask, đo độ phủ trên thư viện nhỏ | Không có bảo đảm tìm hết mọi tương tác hiếm |
| Cả hai phía đều không có hướng đi thì sao? | Ghi nhận trạng thái đứng yên. Nếu thử nhiễu, tách thành biến thể | Không thể chỉ đổi mask mà làm optimizer gradient chính xác thoát điểm dừng |

## 8. Kết luận về tiến trình của ý tưởng

Có một đường xuyên suốt từ V2 đến V6. **Giá trị của một nhóm có thể tới từ điều nó cho phép một nhóm khác làm được.** V2 dùng trực giác ấy để giảm sai lệch cũ. V6 dùng nó để tìm năng lực học mới. Bài học của V3 vẫn hữu ích khi thiết kế đối chứng và đo quên. Bài học của V4 và V5 buộc tiêu chí cuối quay lại đúng quá trình huấn luyện và đúng đầu ra cần cải thiện.

Đóng góp khả dĩ của V6 nằm ở việc tìm đúng cặp trong **ngân sách thử hữu hạn**. Bài kiểm tra đầu tiên đáng làm là lấy một thư viện nhỏ có thể học thử hết, giấu bảng kết quả khỏi bộ chọn rồi so tỷ lệ giữ lại cặp tốt, mức thiệt khi bỏ lỡ và chi phí với hiệu chuẩn sau học chung. Nếu phép tìm cặp không thắng ở điều kiện này, chưa có lý do để kỳ vọng một thí nghiệm lớn hơn tự giải quyết điểm yếu ấy.
