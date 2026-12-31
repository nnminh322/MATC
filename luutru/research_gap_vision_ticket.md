# Chọn ticket khi rollout chưa cho biết mô hình cần nhìn gì

*Ghi chú định hướng nghiên cứu · 15/12/2026 · Continual VLM reasoning, không replay*

## Câu hỏi trung tâm

**Khi nào một nhóm tham số thị giác có ích để học hoặc quan trọng để giữ, dù gradient từ các rollout hiện tại xếp nó rất thấp?**

Một câu hỏi có thể chỉ giám sát vài thuộc tính trong ảnh. Thay đổi ViT để học thuộc tính được hỏi có thể tác động đến những thuộc tính khác mà task hiện tại không đo. Mặt khác, chính những thuộc tính chưa được mô hình sử dụng có thể không tạo ra tín hiệu đủ mạnh để được chọn. Vì vậy cần hai phép đo độc lập với nhau, một cho nhu cầu học và một cho rủi ro làm hỏng chức năng cũ.

[Schrodi và cộng sự](https://arxiv.org/abs/2404.07983) nghiên cứu bất cân bằng thông tin trong VLM tương phản. Đây là động lực để kiểm tra độ phủ giám sát trong RLVR. Thứ tự mức quên của ViT, giao diện và LLM vẫn là câu hỏi thực nghiệm. [AIM](https://arxiv.org/html/2604.14779v1) đã xem xét masking bất đối xứng cho continual VQA, đặc biệt ở projector. [VDA](https://arxiv.org/abs/2608.26095) đã khai thác độ phụ thuộc ảnh của token. Điểm cần kiểm chứng ở đây là khả năng tìm và huấn luyện nhóm ViT hữu ích **trước khi hành vi sinh văn bản thể hiện sự phụ thuộc vào bằng chứng đó**.

## 1. Ba phép đo trên cùng một chi tiết

Gọi $e$ là một sự kiện có thể kiểm chứng từ ảnh và liên quan tới câu hỏi, chẳng hạn ô ngay bên phải người chơi có phải hố không. Dùng nhãn từ dữ liệu train hiện tại hoặc hệ quả chắc chắn của quy tắc chấm. Chia dữ liệu theo ảnh gốc trước khi học đầu dò hoặc xếp hạng nhóm.

| Phép đo | Thực hiện | Quyết định cần thử |
|---|---|---|
| ViT có biểu diễn được $e$? | Học đầu dò nhẹ đọc $e$ từ token ViT, gồm các tầng cấp dữ liệu cho DeepStack. Đo trên ảnh khác. | Nếu đầu dò yếu, thử cập nhật cục bộ ViT và kiểm tra mức cải thiện trên ảnh độc lập. |
| Giao diện có truyền được $e$? | Dùng đầu dò cùng năng lực trên đặc trưng sau merger, gồm các đường DeepStack. | Nếu trước merger đọc tốt hơn sau merger, thử ticket giao diện và đối chiếu với ViT-only. |
| Decoder có dùng $e$? | Giữ câu hỏi và prefix cố định, kiểm tra lựa chọn khi bằng chứng trong ảnh thay đổi. So với lựa chọn khi chỉ đổi chi tiết không ảnh hưởng đáp án. | Nếu thông tin đọc được tới giao diện nhưng đầu ra không đi theo ảnh, thử LLM-only trước. |

Đầu dò yếu có thể do họ đầu dò hoặc dữ liệu. Đầu dò mạnh cho thấy thông tin giải mã được, chưa chứng minh mô hình đang dùng nó. So sánh bằng các bước thử giới hạn ở một nhánh trên bản sao cùng checkpoint. Giữ nguyên số trọng số, chuẩn bước và số batch trong phép so sánh tương ứng. Đo cả độ ổn định của thứ hạng qua hai nửa dữ liệu. Việc nhân gradient với một hằng số có thể sửa lệch thang nhưng không làm thứ hạng nhiễu trở nên ổn định.

## 2. Hai nguồn tín hiệu chọn nhóm

**ViT.** Huấn luyện đầu dò $h$ trên phần dữ liệu riêng rồi đóng băng nó. Dùng loss cục bộ $\ell_V=\operatorname{CE}(h(Z_V(I),u),e)$, với $u$ là thuộc tính hay vị trí đang hỏi. Không đưa đáp án, đường đi, thứ tự cặp hoặc tên tệp vào đầu dò. Đường truyền ngược kết thúc tại ViT, không đi qua decoder. Nếu cần thử giao diện, áp dụng quy tắc tương tự sau merger và chỉ cập nhật giao diện.

**LLM.** Dùng loss GSPO trên rollout. Để đo riêng việc đọc ảnh, kiểm tra lựa chọn ở những quyết định có bằng chứng đã biết. Đo token nhạy ảnh giúp hiểu mô hình đang dùng gì, nhưng có thể bỏ qua thứ nó chưa dùng. Nếu cả nhóm rollout cùng reward, ghi nhận thiếu tín hiệu, không gán giá trị bằng 0 cho mọi kỹ năng thị giác.

**Xếp hạng trong từng nhánh.** Với nhóm tham số $j$ của nhánh $m$, tạo bước thử $p_j^A$ từ loss của nhánh trên phần A. Trên phần B độc lập, ước lượng mức giảm loss bằng $-\langle\nabla_j\ell_m^B,p_j^A\rangle$. Đảo A/B, giữ các ứng viên ổn định và xác nhận những nhóm đầu bằng bước thử thật. Với ViT, đo thêm trên nhãn tráo hoặc ảnh tráo để phát hiện shortcut. Kiểm tra ngẫu nhiên cả nhóm bị rollout xếp thấp để tránh chỉ xác nhận các nhóm đã chọn.

**Phân bổ ngân sách.** Không so trực tiếp đơn vị CE của đầu dò với loss GSPO. Với cùng tổng số trọng số, thử vài tỷ lệ ViT/LLM gồm cả 0% ViT. Giữ một phần LLM đủ học cách đọc đặc trưng ở các ứng viên có cả hai nhánh. Sau cùng số bước ngắn, so reward hoặc điểm task mới trên dữ liệu hiện tại giữ riêng, dưới cùng trần rủi ro lịch sử. Đối chứng bằng chia đều, chuẩn hóa gradient từng nhánh, chọn ngẫu nhiên khớp số nhóm từng tầng và chỉ dùng rollout. Báo chi phí các bước thử và không dùng test hoặc dữ liệu cũ để chọn.

**Phân biệt hai tuyên bố.** Nếu chỉ thay cách chọn, mọi ticket đều học bằng GSPO để đo tác dụng riêng của selector. Nếu gradient RL thật sự bằng 0 ở nhóm đã mở, mask không tạo ra cập nhật. Thử thêm nhánh có khởi động ngắn bằng $\ell_V$ trên ticket ViT rồi bỏ đầu dò và học GSPO. Đây là giám sát phụ suy từ nhãn hiện có. Chạy thiết kế hai nhân tố gồm nguồn chọn nhóm và có/không khởi động, cùng dữ liệu và ngân sách. Khi chỉ biến thể có giám sát phụ thắng, kết luận phải phản ánh điều này.

## 3. Bảo vệ phần ảnh task mới không hỏi tới

Trước khi rời task $k$, ước lượng độ nhạy của token ảnh tại nhiều vị trí, không lọc theo attention hay reward. Ví dụ với $Z$ là đặc trưng chuẩn hóa theo tầng, $J_j(I)=\partial Z(I)/\partial\theta_j$ là Jacobian theo nhóm $j$ và $v$ là vector dấu ngẫu nhiên có $\mathbb E[vv^\top]=I$,

$$
\Omega^V_{k,j}=\mathbb E_{I,v}\|J_j(I)^\top v\|^2
=\mathbb E_I\|J_j(I)\|_F^2 .
$$

Trong công thức trên, $J_j(I)$ có số hàng bằng số thành phần đặc trưng và số cột bằng số trọng số của nhóm. Chia theo số thành phần đặc trưng và số trọng số nếu nhóm khác kích thước. Đây là độ nhạy trung bình theo hướng, không phải độ quan trọng ngữ nghĩa. Đối chiếu với JVP theo bước thử cụ thể khi còn dữ liệu. Với decoder, lưu thêm độ nhạy của chênh lệch logit giữa hai lựa chọn khi đưa hai ảnh khác bằng chứng vào cùng câu hỏi. Như vậy, một LLM có thể làm mất khả năng dùng ảnh ngay cả khi ViT cố định. Có thể đối chiếu với [Hidden Forgetting](https://arxiv.org/abs/2607.02020).

Chỉ tích lũy các thống kê theo nhóm, không lưu ảnh, đáp án, cặp hay đầu dò cũ. Giới hạn riêng tổng độ dịch chuyển bình phương có trọng số theo từng loại độ nhạy. Không đóng băng một nhóm chỉ vì nó nhạy. Nếu vùng hữu ích và vùng rủi ro trùng nhau, kiểm tra bước nhỏ hơn. Giả thuyết ViT gây quên mạnh hơn cần so thay đổi tại cùng mức học mới, với các đối chứng chỉ cập nhật ViT, chỉ cập nhật giao diện hoặc chỉ cập nhật LLM. Đo cả khả năng giải mã thuộc tính cũ, việc sử dụng ảnh và accuracy.

## 4. Pilot có thể làm ngay trên Navigation

[MRCL](https://huggingface.co/datasets/MaolinLuo/MRCL/blob/2ad8a8d75e53193bb4b3ea159344b3d2aadefcf4/README.md) yêu cầu đường đi ngắn nhất duy nhất. Giả sử lưới chữ nhật bốn hướng, chi phí đều và hố là vật cản duy nhất. Tại một góc rẽ $a,b$ vuông góc từ ô $p$, ô $p+a$ đi được và $p+b$ phải là hố. Nếu $p+b$ đi được thì đổi thành $b,a$ đến cùng ô sau hai bước với cùng chi phí, trái với tính duy nhất. Cả hai góc của hình chữ nhật nằm trong lưới. Tính mọi vị trí tương đối so với người chơi bằng tổng bước trước góc rẽ.

Đếm trên [nhãn train được cố định theo revision](https://huggingface.co/datasets/MaolinLuo/MRCL/blob/2ad8a8d75e53193bb4b3ea159344b3d2aadefcf4/Navigation/jsons/train/data.json) cho 1.453 đường dẫn ảnh, một mẫu câu hỏi, 818 đường có góc rẽ, 1.176 lượt rẽ và 1.038 cặp (ảnh, vị trí hố tương đối) khác nhau. Trong 513 mẫu có rẽ ngay hai bước đầu, ghép được 116 cặp không dùng lại đường dẫn ảnh, khớp mã kích thước trong tên tệp, hai hướng đầu theo thứ tự đảo nhau và toàn bộ đuôi đường đi. Các cặp có cùng độ dời tới đích, chưa phải ảnh phản thực chỉ khác một chi tiết. Chưa kiểm tra từng pixel hay huấn luyện VLM.

Chạy lại bằng `python3 navigation_evidence.py --public-train`. Chương trình mặc định in số đếm và hash, không lưu dữ liệu. Khi chia train/validation, giữ hai ảnh của mỗi cặp trong cùng một phần. Chỉ đưa ảnh và một độ dời được hỏi vào đầu dò, cân bằng nhãn ở mỗi độ dời và kiểm tra baseline chỉ nhận độ dời. Nếu có thể định vị ô độc lập, kiểm chứng trên ảnh hoán đổi vị trí hố có tính lại đường đi bằng thuật toán tìm đường. Dùng một thay đổi ngoài đường đi giữ nguyên đáp án làm đối chứng.

**Phép thử quyết định.** Dùng MedBookVQA → Navigation để tìm vùng cần học. Dùng Navigation → We-Math2.0 để đo khả năng giữ nhận thức về hố và dùng nó khi lập đường đi. Không đòi thuật toán suy ra nhãn hố lúc đã sang We-Math. Nếu đánh giá riêng trên Navigation cho kết quả tốt, cần thử thêm một loại bằng chứng khác trước khi khái quát. Với task thiếu quy tắc suy nhãn trực tiếp, có thể dùng đầu dò phân biệt đáp án đúng giữa các ảnh có câu hỏi tương đương, kèm đối chứng chỉ có câu hỏi. Phép đo đó có thể lẫn suy luận và thị giác, nên phải báo riêng. Nếu không có cặp hay nhãn đáng tin, trạng thái là chưa biết.
