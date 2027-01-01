# Khi nào nên cập nhật bộ mã hóa thị giác khi học liên tục các tác vụ suy luận đa phương thức?

*Bản dịch tiếng Việt của [bài báo gốc](../paper/main.pdf) · [Mã nguồn LaTeX](../paper/main.tex) · [Phụ lục](#phu-luc-a) · [Tài liệu tham khảo](#tai-lieu-tham-khao)*

## Tóm tắt

Khi học một tác vụ mới, đôi khi mô hình thị giác–ngôn ngữ phải phân biệt rõ hơn một chi tiết trong ảnh mà vẫn giữ được khả năng nhận ra những khác biệt cần thiết cho các tác vụ trước. Gradient từ các câu trả lời được chấm thưởng có thể giúp chọn kênh thị giác cần cập nhật. Tuy nhiên, những chi tiết mà bộ giải mã chưa biết khai thác thường nhận được rất ít tín hiệu từ gradient này.

Chúng tôi đề xuất *Modality-Aware Ticket Calibration* (MATC), một phương pháp hiệu chuẩn ticket có xét đến sự khác biệt giữa các phương thức. MATC huấn luyện toàn bộ tham số của bộ giải mã, dùng độ nhạy của từng token với chi tiết không gian để chọn kênh thị giác, rồi kiểm tra xem cập nhật các kênh đó có mang lại lợi ích nào ngoài phần cải thiện mà bộ giải mã có thể tự đạt được nếu tiếp tục học hay không. Chúng tôi chỉ ra thành phần nào trong điểm đánh giá phụ thuộc vào vị trí của các token nhạy với ảnh và thiết lập cận trên cho xác suất chấp nhận một cập nhật không mang lại lợi ích ngắn hạn khi đánh giá độc lập. Khả năng duy trì kiến thức về dài hạn vẫn cần được kiểm chứng bằng thực nghiệm.

## 1. Giới thiệu

Học tăng cường với phần thưởng có thể kiểm chứng (*reinforcement learning with verifiable rewards*, RLVR) cho phép mô hình thị giác–ngôn ngữ (VLM) cải thiện khả năng suy luận dựa trên việc chính nó trả lời đúng hay sai. Trong quá trình hậu huấn luyện liên tục, mô hình lần lượt tiếp xúc với các miền hình ảnh và tác vụ suy luận mới. Những ràng buộc về lưu trữ, quyền riêng tư hoặc giấy phép có thể ngăn việc lưu lại ảnh và câu hỏi cũ. Khi đó, mô hình phải học từng kỹ năng mới chỉ từ tín hiệu giám sát của tác vụ hiện tại, duy trì những kỹ năng đã học và dùng chung một mô hình để trả lời câu hỏi của mọi tác vụ khi suy luận. Tinh chỉnh bằng học tăng cường có thể làm giảm mức độ quên so với tinh chỉnh có giám sát [[1](#ref-1)]. Dù vậy, mô hình vẫn quên đáng kể khi phải học liên tiếp nhiều tác vụ suy luận đa phương thức khác nhau [[2](#ref-2), [3](#ref-3)].

Một cách tiếp cận tự nhiên là đóng băng bộ mã hóa thị giác đã tiền huấn luyện và chỉ huấn luyện bộ giải mã ngôn ngữ. Bộ giải mã có thể học cách chọn đặc trưng thị giác cần chú ý, kết hợp chúng với câu hỏi và suy luận từ những bằng chứng thu được. Qua tất cả những thay đổi ấy, biểu diễn thị giác mà các tác vụ trước sử dụng vẫn được giữ nguyên. Giới hạn của cách làm này nằm ở phép ánh xạ từ ảnh sang các token thị giác. Bộ giải mã chỉ có thể phân biệt những gì còn phân biệt được sau phép ánh xạ đó. Nếu thông tin mà tác vụ mới cần đã bị loại bỏ, huấn luyện riêng bộ giải mã thêm bao lâu cũng không thể khôi phục được. Khi ấy, ta cần điều chỉnh bộ mã hóa, đúng vào lúc không còn dữ liệu cũ để đánh giá hệ quả của việc thay đổi nó.

Khó khăn bắt nguồn từ sự bất đối xứng giữa hai phương thức (*modality mismatch*). Một cập nhật ở nhánh thị giác có thể tác động trên phạm vi rộng hơn nhiều so với những gì tín hiệu giám sát cho phép ta quan sát. Vision Transformer (ViT) mã hóa một lượng lớn thông tin về không gian và ngữ nghĩa, độc lập với câu hỏi. Mọi câu hỏi về cùng một ảnh đều sử dụng chung biểu diễn ấy. Trong khi đó, mỗi dự đoán của bộ giải mã phụ thuộc vào câu hỏi và phần câu trả lời đã sinh. Bộ giải mã có thể thay đổi cách sử dụng một đặc trưng trong một ngữ cảnh cụ thể mà vẫn giữ nguyên đặc trưng đó. Nếu thay đổi bộ mã hóa, chính đặc trưng ấy có thể thay đổi trong mọi ngữ cảnh sử dụng nó.

Tín hiệu giám sát dành cho bộ mã hóa hẹp hơn nhiều. Một câu hỏi chỉ ràng buộc những khía cạnh của biểu diễn có ảnh hưởng đến phần thưởng của câu trả lời. Một cập nhật thị giác có thể làm tăng phần thưởng này, đồng thời khiến biểu diễn dịch chuyển theo những hướng mà câu hỏi hiện tại không ràng buộc. Các tác vụ trước có thể đặc biệt nhạy với chính những hướng đó. Bộ giải mã cũng có thể quên cách sử dụng một đặc trưng còn nguyên vẹn. Việc mở bộ mã hóa đem lại thêm một rủi ro khác. Ngay cả khi bộ giải mã vẫn giữ được kỹ năng suy luận cũ, bằng chứng mà nó nhận được cũng có thể đã thay đổi. Vì vậy, ta cần đặc biệt thận trọng khi chọn tham số thị giác để cập nhật.

Một cách trực tiếp để giới hạn phạm vi thích nghi là chọn một tập thưa các tham số được phép học, gọi là *ticket* [[4](#ref-4), [5](#ref-5)]. Trong RLVR, ta có thể lấy mẫu các câu trả lời ngay khi bắt đầu tác vụ và xếp hạng tham số theo gradient chính sách thu được. Cách hiệu chuẩn bằng các chuỗi trả lời do mô hình sinh ra (*rollout*) này có một điểm mù. Nhánh đòi hỏi sự chọn lọc cao nhất khi cập nhật lại nhận tín hiệu giám sát thông qua bộ giải mã. Bộ chấm đánh giá một câu trả lời bằng văn bản đã hoàn chỉnh. Để tới ViT, gradient của hàm mất mát chính sách phải đi ngược qua bộ giải mã và các phép chiếu thị giác. Trên đường đi, bộ giải mã có thể làm suy yếu một số hướng gradient mạnh hơn nhiều so với các hướng khác. Vì thế, một câu trả lời có thể rất nhạy với thay đổi ở bộ giải mã nhưng lại cho gradient yếu ở chính các đặc trưng thị giác mà nó phụ thuộc vào.

Hai yếu tố nữa khiến việc lựa chọn trở nên khó khăn. Thứ nhất, phần thưởng được gán cho cả chuỗi suy luận, trong khi có thể chỉ một vài dự đoán phụ thuộc trực tiếp vào chi tiết trên ảnh [[6](#ref-6)]. Một khi phần văn bản đã sinh chứa bằng chứng cần thiết, nhiều dự đoán tiếp theo chủ yếu có thể dựa vào văn bản. Đóng góp của chúng vào gradient vẫn có thể dao động giữa các rollout. Khi mức dao động này lấn át tín hiệu bổ sung mà chúng mang lại, gradient tại bộ mã hóa khó cho biết kênh nào sẽ giúp mô hình làm tốt hơn trên ảnh mới. Với cơ chế chuẩn hóa thích nghi [[7](#ref-7)], ngay cả khi gradient giữa các lô dữ liệu ít nhất quán, tham số vẫn có thể dịch chuyển đáng kể. Biểu diễn thị giác vì thế có thể bị trôi dù lợi ích học tập kỳ vọng rất nhỏ.

Thứ hai, bản thân bộ giải mã cũng thay đổi trong quá trình thích nghi. Một kênh có thể nhận gradient rất nhỏ ở đầu tác vụ vì bộ giải mã chưa học được cách dùng đầu ra của nó. Một kênh khác có thể nhận gradient nhỏ tương tự vì nó đang duy trì một khả năng phân biệt mà chỉ các tác vụ cũ mới cần. Cập nhật kênh thứ nhất có thể đem lại lợi ích về sau, còn tác động vào kênh thứ hai có thể gây tổn thất lớn. Thay đổi thang đo của gradient ban đầu không giúp phân biệt hai trường hợp này. Hiệu chuẩn lại sau khi bộ giải mã thích nghi có thể làm lộ ra những đặc trưng vừa trở nên hữu ích. Tuy nhiên, gradient mới vẫn gộp tín hiệu trên toàn câu trả lời và vẫn thiếu sự giám sát từ các tác vụ trước.

Chúng tôi đề xuất *Modality-Aware Ticket Calibration* (MATC) để giải quyết hai vấn đề trên. Trước khi chọn tham số thị giác, chúng tôi huấn luyện trước tất cả các tham số của bộ giải mã. Sau đó, chúng tôi xác định những vị trí mà dự đoán của nó phụ thuộc vào chi tiết không gian và lần ngược từ các dự đoán ấy về từng kênh trong mạng truyền thẳng của ViT. Mỗi kênh bao gồm cả những trọng số quyết định mức kích hoạt lẫn những trọng số đưa tín hiệu kích hoạt vào biểu diễn chung. Khi lấy kênh làm đơn vị lựa chọn, ta có thể đánh giá cả lợi ích và chi phí của cùng một thay đổi được đề xuất. Cuối cùng, bộ giải mã vẫn tiếp tục học trong lúc chọn ticket. Một ticket thị giác vì thế phải giúp mô hình tiến xa hơn mức mà riêng bộ giải mã có thể đạt được với cùng số bước huấn luyện.

Bài báo có ba đóng góp chính.

1. Chúng tôi xây dựng điểm đánh giá cho từng kênh thị giác bằng cách kiểm tra một bước cập nhật thông thường của bộ tối ưu trên các ảnh độc lập. Từ đó, chúng tôi tách được phần lợi ích ước lượng đến từ vị trí của các token nhạy với ảnh.
2. Chúng tôi ước lượng chi phí của từng bước cập nhật dựa trên độ nhạy của các câu trả lời trước đây và của chính biểu diễn thị giác, kể cả theo những hướng mà các câu hỏi cũ ít ràng buộc.
3. Chúng tôi thiết kế phép thử ghép cặp với phương án tiếp tục huấn luyện toàn bộ tham số của bộ giải mã và xác lập cận trên cho xác suất chấp nhận một ticket có lợi ích kỳ vọng ngắn hạn không dương khi đánh giá độc lập.

## 2. Các công trình liên quan

### 2.1. RLVR liên tục và hiện tượng quên trong mô hình đa phương thức

Group Relative Policy Optimization (GRPO) [[8](#ref-8)] ước lượng chất lượng tương đối của các câu trả lời được lấy mẫu cho cùng một đầu vào. Group Sequence Policy Optimization (GSPO) [[9](#ref-9)] tính tỷ số hợp lý và cắt ngưỡng tỷ số này ở cấp độ chuỗi. Cả hai cho phép bộ chấm giám sát quá trình suy luận mà không cần chỉ định các bước trung gian. Trong nhiều thiết lập học liên tục, Lai và cộng sự [[1](#ref-1)] nhận thấy tinh chỉnh bằng học tăng cường duy trì các năng lực cũ tốt hơn tinh chỉnh có giám sát. Kết quả trên MRCL của Luo và cộng sự [[2](#ref-2)] cho thấy hiệu năng vẫn có thể suy giảm mạnh khi chuỗi tác vụ trải rộng trên nhiều miền hình ảnh khác nhau. Ngay cả khi đã chọn được hàm mục tiêu, mô hình vẫn phải quyết định sẽ cập nhật những tham số nào.

Các phương pháp học liên tục khác nhau ở thông tin mà chúng giữ lại về hành vi trước đây của mô hình. Continual Prompt Replay dùng chính sách hiện tại để sinh lại câu trả lời cho các đầu vào đã lưu [[10](#ref-10)]. Khi không còn đầu vào cũ, Elastic Weight Consolidation ước lượng tầm quan trọng của từng trọng số từ hàm hợp lý trên dữ liệu trước đây [[11](#ref-11)]. Continual Policy Optimization (CPO) dựa vào mức dịch chuyển tham số để hạn chế độ trôi của chính sách [[2](#ref-2)]. Retention-aware Policy Optimization (RaPO) điều chỉnh tín hiệu học bằng cách khai thác sự khác biệt về độ trôi giữa các quỹ đạo có cùng phần thưởng tác vụ [[3](#ref-3)].

Với VLM, khả năng tái tạo câu trả lời cũ phụ thuộc cả vào biểu diễn thị giác lẫn bộ giải mã đọc biểu diễn đó. Một đặc trưng có thể thay đổi đáng kể nhưng xác suất của các câu trả lời từng lấy mẫu lại gần như không đổi. Khi vẫn còn ảnh, MATC ghi nhận độ nhạy ở cả hai nơi. Các ước lượng này quyết định tham số thị giác nào sẽ được đưa vào bộ tối ưu ở tác vụ kế tiếp. Hàm mục tiêu ở cấp độ chuỗi vẫn được tối ưu trên toàn bộ tham số của bộ giải mã.

### 2.2. Bất đối xứng giữa các phương thức và mức độ dựa vào bằng chứng thị giác

Sự cạnh tranh giữa các phương thức có thể cản trở quá trình học chung ngay cả khi từng phương thức riêng lẻ đều giàu thông tin [[12](#ref-12)]. Trong các VLM học tương phản, sự chênh lệch về lượng thông tin giữa một bức ảnh và lời mô tả góp phần định hình không gian biểu diễn mà mô hình học được [[13](#ref-13)]. MG-CLIP và FPCD nghiên cứu cách cấu trúc hình học này thay đổi trong quá trình thích nghi liên tục và tìm cách duy trì sự căn chỉnh giữa các phương thức [[14](#ref-14), [15](#ref-15)]. Trong bài toán hỏi đáp thị giác liên tục, AIM xử lý sự chênh lệch về quy mô giữa bộ giải mã ngôn ngữ và các lớp chiếu thị giác nhỏ hơn [[16](#ref-16)]. Ngay cả khi cân bằng số tham số, sự bất đối xứng về giám sát vẫn còn. Cùng một tập đặc trưng thị giác phục vụ nhiều câu hỏi, trong khi mỗi lần chấm thưởng chỉ giám sát một câu trả lời.

Có thể đo mức độ phụ thuộc vào ảnh ở nhiều cấp độ. VNG-CT ước lượng mức độ cần đến ảnh của từng mẫu huấn luyện và dựa vào đó để quyết định cập nhật nhánh nào [[17](#ref-17)]. Ngay trong một câu trả lời, mức độ phụ thuộc vào ảnh cũng có thể thay đổi theo từng vị trí. Li và cộng sự [[18](#ref-18)] khai thác sự thay đổi này trong hậu huấn luyện liên tục không giám sát. VPPO [[6](#ref-6)] và VEPO [[19](#ref-19)] dùng mức độ phụ thuộc vào ảnh để phân bổ tín hiệu thưởng trong học tăng cường.

Trong bài toán của chúng tôi, đơn vị cần khái quát hóa là kênh thị giác. Các vị trí phụ thuộc vào ảnh có thể thay đổi giữa những câu trả lời cho cùng một câu hỏi, trong khi một ticket thị giác duy nhất phải phục vụ các đầu vào tiếp theo suốt cả tác vụ. Chúng tôi tổng hợp đóng góp của từng token theo các tọa độ tham số của mỗi kênh ViT, rồi kiểm tra xem một cập nhật được đề xuất trên tập ảnh này có giúp cải thiện dự đoán tại những vị trí nhạy với ảnh trên một tập ảnh khác hay không. Nhờ vậy, ta có thể khai thác độ nhạy của token khi hiệu chuẩn và vẫn huấn luyện trên toàn bộ câu trả lời sau khi chọn ticket.

### 2.3. Thích nghi thưa và mở dần các thành phần của mô hình

Giả thuyết vé số (*lottery ticket hypothesis*) đặt câu hỏi liệu một mạng con thưa có thể được huấn luyện thành công từ trạng thái khởi tạo của chính nó hay không [[4](#ref-4)]. Trong học liên tục, PackNet dành dung lượng cho các tác vụ tiếp theo bằng cách cắt tỉa mạng qua nhiều vòng [[20](#ref-20)]. Những hướng khác giới hạn các lần cập nhật kế tiếp trong các không gian con trực giao [[21](#ref-21)] hoặc giảm can nhiễu giữa các bộ điều hợp hạng thấp [[22](#ref-22), [23](#ref-23)]. Trong bài báo này, *ticket* là tập các kênh được phép thay đổi trong một tác vụ. Khi suy luận, tất cả các kênh đều hoạt động. Một kênh đã được chọn vẫn có thể được chọn lại ở tác vụ sau.

Thích nghi thưa đòi hỏi quyết định cả số lượng lẫn vị trí các tham số cần cập nhật. Phương pháp chọn tham số dựa trên gradient [[5](#ref-5)] và LoTA [[24](#ref-24)] xác định những tham số phù hợp với tác vụ sắp học. Model-Dowser ước lượng các tham số đa phương thức góp phần duy trì khả năng khái quát hóa từ tiền huấn luyện và bảo vệ chúng khi tinh chỉnh [[25](#ref-25)]. Các nghiên cứu về bộ điều hợp thưa và RLVR cũng cho thấy nhiều mặt nạ cập nhật có thể đạt hiệu năng tương đương khi dùng cùng ngân sách [[26](#ref-26), [27](#ref-27)]. Lợi ích của việc giới hạn số tham số được học vì thế có thể che khuất đóng góp riêng của cách xếp hạng. Trong MATC, hai cách xếp hạng theo gradient gốc và theo độ nhạy thị giác cùng đánh giá một tập bước cập nhật đề xuất và dùng chung hạn mức cho từng lớp.

Thời điểm lựa chọn có ý nghĩa khi một mô-đun phía sau quyết định đặc trưng nào ở phía trước nhận được tín hiệu học. Kumar và cộng sự [[28](#ref-28)] chỉ ra rằng huấn luyện đầu dự đoán trước khi tinh chỉnh mạng nền đã tiền huấn luyện có thể giảm biến dạng đặc trưng. Trong bài toán của chúng tôi, mô-đun phía sau là toàn bộ khối giải mã tự hồi quy. Khi bộ giải mã thích nghi, các câu trả lời mà ta dùng để ước lượng lợi ích của kênh thị giác cũng thay đổi. Mức cải thiện mà một cập nhật thị giác phải vượt qua cũng thay đổi theo. Vì vậy, chúng tôi hiệu chuẩn sau khi bộ giải mã đã bắt đầu thích nghi và so sánh từng ticket với phương án tiếp tục huấn luyện bộ giải mã trong cùng số bước.

## 3. Phát biểu bài toán

Xét một chuỗi tác vụ suy luận đa phương thức với ranh giới giữa các tác vụ được biết trước trong quá trình huấn luyện. Ở tác vụ $t$, mô hình nhận được checkpoint của tác vụ liền trước, một tập các cặp ảnh–câu hỏi và một bộ chấm. Mô hình được phép giữ các thống kê độ nhạy tích lũy qua nhiều tác vụ. Ảnh, câu hỏi và câu trả lời đã lấy mẫu ở các tác vụ trước đều không còn khả dụng khi huấn luyện tác vụ tiếp theo. Khi suy luận, một mô hình duy nhất xử lý mọi tác vụ mà không cần mã định danh hay mặt nạ riêng cho từng tác vụ.

Gọi $Z=Z_v(I)$ là tập token thị giác mà bộ giải mã nhận từ ảnh $I$, bao gồm cả các đầu vào thị giác tại những tầng trung gian. Các tham số thị giác $v$ quyết định đặc trưng nào được truyền qua các phép chiếu cố định. Với các token này và câu hỏi $x$, bộ giải mã có tham số $\ell$ sinh câu trả lời $y$ từng token một theo phân phối

$$
\pi_\ell(y\mid x,Z) = \prod_{k=1}^{|y|}\pi_\ell(y_k\mid x,y_{<k},Z).
$$

Với một ảnh cố định, gọi $r(I,x,y)$ là điểm mà bộ chấm gán cho câu trả lời. Điểm kỳ vọng theo phân phối của bộ giải mã là

$$
J_\ell(Z,x) = \mathbb{E}_{y\sim\pi_\ell(\cdot\mid x,Z)}[r(I,x,y)].
$$

Cập nhật một kênh thị giác duy nhất ảnh hưởng thế nào đến điểm này? Gọi $v_i$ là các tham số của kênh $i$. Theo xấp xỉ bậc nhất, khi tham số dịch chuyển một lượng $u_i$, đầu vào thị giác thay đổi một lượng

$$
\Delta Z \simeq D_i u_i, \qquad D_i=\frac{\partial Z_v(I)}{\partial v_i}.
$$

Khi đó, mức thay đổi tương ứng của điểm kỳ vọng là

$$
\Delta J_\ell \simeq \underbrace{\big(\nabla_Z J_\ell(Z,x)\big)^\top}_{\text{phụ thuộc vào câu hỏi}} \underbrace{D_i u_i}_{\text{dùng chung cho mọi câu hỏi}} . \tag{1}
$$

Với cùng một bước dịch chuyển, nếu thay câu hỏi, ta có thể quan sát được một thành phần biến đổi của đặc trưng mà phần thưởng hiện tại bỏ sót. Thay đổi bộ giải mã cũng có thể đem lại hiệu ứng tương tự, ngay cả khi giữ nguyên cả ảnh lẫn câu hỏi. Hiệu ứng thứ nhất giải thích vì sao cần dùng thông tin từ các tác vụ trước để ước lượng chi phí của một cập nhật thị giác. Hiệu ứng thứ hai giải thích vì sao nên đợi đến khi bộ giải mã bắt đầu thích nghi mới ước lượng lợi ích của cập nhật đó. [Phụ lục B](#phu-luc-b) trình bày cách suy ra hai hiệu ứng này và mối liên hệ giữa độ biến thiên của gradient với các bước cập nhật thích nghi.

## 4. Hiệu chuẩn ticket theo đặc thù từng phương thức (MATC)

![Bốn bước của MATC từ lấy mẫu câu trả lời đến kiểm định ticket thị giác](../paper/figures/overview.png)

**Hình 1. Từ câu trả lời đã được kiểm chứng đến ticket thị giác.** Sau giai đoạn khởi động bằng Full Text, mô hình lấy mẫu nhiều câu trả lời cho cùng một câu hỏi. Ở câu trả lời cuối trong hình, việc đọc hai góc $70^\circ$ và $30^\circ$ phụ thuộc vào ảnh nhiều hơn phép cộng hai số đo ấy. Các cột bên dưới câu trả lời biểu thị độ nhạy khi loại bỏ chi tiết không gian. Từ phần thưởng của cả nhóm, ta tính một giá trị lợi thế (*advantage*) cho mỗi câu trả lời. Đường màu đỏ biểu diễn quá trình lan truyền ngược gradient hiệu chuẩn qua bộ giải mã và khối chiếu đã đóng băng về ViT. Gradient gốc và gradient có trọng số được tính trên cùng các rollout. Cổng kiểm định so sánh từng ticket đề xuất (màu xanh) với phương án tiếp tục huấn luyện Full Text. Mọi bước huấn luyện đều dùng GSPO thông thường. Câu trả lời, phần thưởng và độ nhạy trong hình chỉ có tính minh họa. Sơ đồ VLM được điều chỉnh từ [Pathak (2026, Hình 1)](https://arxiv.org/abs/2603.27960v1). Đầu vào hình học lấy từ [Li và cộng sự (2026, Hình 2)](https://arxiv.org/abs/2606.08708). Cả hai nguồn đều sử dụng giấy phép [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Trong suốt mỗi tác vụ, MATC cho phép cập nhật toàn bộ tham số của bộ giải mã ngôn ngữ, kể cả lớp nhúng đầu vào và lớp dự đoán đầu ra. Chúng tôi gọi phương án huấn luyện bộ giải mã này trong khi đóng băng bộ mã hóa thị giác là *Full Text*. Hình 1 theo dõi một câu trả lời từ lúc được sinh ra đến khi mô hình quyết định có cập nhật nhánh thị giác hay không. Trước hết, chúng tôi lấy mẫu và kiểm chứng các câu trả lời, rồi đo mức độ phụ thuộc của từng token vào chi tiết thị giác. Phép lan truyền ngược cho biết các phép đo này tương ứng với những thay đổi nào trong không gian tham số của bộ mã hóa thị giác. Từ các gradient thu được, chúng tôi xếp hạng các kênh với một ngân sách cố định và kiểm tra xem huấn luyện những kênh đã chọn có giúp mô hình làm tốt hơn Full Text hay không. Mọi bước huấn luyện đều dùng GSPO ([Phụ lục A](#phu-luc-a)).

### 4.1. Lấy mẫu và kiểm chứng các rollout

Mục tiêu là tìm những kênh mà khi cập nhật sẽ giúp mô hình dự đoán tốt hơn tại các vị trí phụ thuộc vào chi tiết thị giác. Bộ giải mã quyết định chi tiết nào nhận được tín hiệu học, trong khi cách nó sử dụng ảnh có thể thay đổi đáng kể ở đầu quá trình huấn luyện ([Phụ lục B](#phu-luc-b)). Vì vậy, trong tổng số $N_t$ bước huấn luyện của tác vụ, chúng tôi dành $\lceil 0.15N_t\rceil$ bước đầu cho Full Text. Việc hiệu chuẩn nhánh thị giác chỉ diễn ra một lần tại checkpoint này.

Ở bước 1 của Hình 1, với mỗi cặp ảnh $I$ và câu hỏi $x$ được dành riêng cho hiệu chuẩn, chúng tôi lấy mẫu $G=8$ câu trả lời từ chính sách đã thích nghi. Bộ chấm và quy tắc tính thưởng khi huấn luyện gán điểm $r_s$ cho câu trả lời thứ $s$. Lợi thế của câu trả lời này so với các câu trả lời khác cho cùng một đầu vào được tính bằng

$$
A_s=\frac{r_s-\bar r}{\operatorname{sd}(r)+10^{-4}}. \tag{2}
$$

Trong đó, $\bar r$ và $\operatorname{sd}(r)$ lần lượt là trung bình và độ lệch chuẩn mẫu của phần thưởng trong nhóm. Lợi thế cho biết nên tăng hay giảm xác suất sinh toàn bộ câu trả lời. Muốn xác định phần tín hiệu liên quan đến thị giác, ta cần biết ở những vị trí nào mô hình vẫn phải dựa vào ảnh khi đã có phần văn bản sinh trước đó.

### 4.2. Xác định các token nhạy với ảnh

Bước 2 xác định mức độ phụ thuộc vào ảnh tại từng vị trí trong mỗi câu trả lời. Theo (2), mọi vị trí trong câu trả lời thứ $s$ đều nhận cùng một giá trị $A_s$. Để đo mức độ phụ thuộc của từng dự đoán vào chi tiết không gian, chúng tôi thay đổi đầu vào thị giác và giữ nguyên ngữ cảnh văn bản của dự đoán đó.

Gọi $Z=Z_v(I)$ là tập các token thị giác được đưa vào bộ giải mã. Với token $y_{sk}$ ở vị trí $k$ của câu trả lời $s$, đặt $p_{sk}(Z)=\pi_\theta(y_{sk}\mid x,y_{s,<k},Z)$, trong đó $\theta=(v,\ell)$. Tại mỗi điểm đưa thông tin thị giác vào bộ giải mã, chúng tôi thay các token thị giác bằng giá trị trung bình theo không gian $\bar Z$ của chúng, giữ nguyên số lượng và vị trí token. Chúng tôi thực hiện thêm một lượt truyền xuôi để tính lại xác suất của chính câu trả lời đó, rồi tính

$$
\delta_{sk}=\left|\log p_{sk}(Z)-\log p_{sk}(\bar Z)\right|. \tag{3}
$$

Việc giữ cố định phần văn bản đã sinh ngăn thay đổi ở một dự đoán trước lan sang các dự đoán sau qua chuỗi văn bản. Độ nhạy thu được đo mức độ phụ thuộc vào phần biến thiên theo không gian đã bị loại bỏ. Phép lấy trung bình có thể giữ lại một số dấu hiệu và cũng có thể tạo ra đầu vào lạ đối với mô hình. Vì vậy, bên cạnh cách tính điểm theo độ nhạy, chúng tôi vẫn giữ cách tính điểm với trọng số đồng đều.

Các cột trong Hình 1 biểu diễn $\delta_{sk}$ của một câu trả lời. Chiều cao của mỗi cột quyết định mức đóng góp của vị trí tương ứng vào quá trình hiệu chuẩn thị giác. Chúng tôi chặn các giá trị độ nhạy quá lớn trước khi chuẩn hóa trên cả nhóm. Nhờ đó, tổng trọng số thị giác có thể khác nhau giữa các câu trả lời.

Gọi $T_s$ là độ dài câu trả lời $s$ và $N=\sum_s T_s$ là tổng số token trong nhóm. Đặt $d_{sk}=\min(\delta_{sk},5)$. Khi đó, ta có hai cách gán trọng số

$$
w_{sk}^{\mathrm{raw}}=1,\qquad w_{sk}^{\mathrm{vis}}=\frac{N d_{sk}}{10^{-8}+\sum_{s',k'}d_{s'k'}} . \tag{4}
$$

Mỗi câu trả lời có một tập vị trí nhạy với ảnh riêng. Để tổng hợp bằng chứng từ nhiều câu trả lời, chúng tôi biểu diễn tác động của từng vị trí trong cùng hệ tọa độ tham số của bộ mã hóa thị giác.

### 4.3. Lan truyền ngược về bộ mã hóa thị giác

Ở bước 3, đường màu đỏ trong Hình 1 kết hợp lợi thế của câu trả lời trong (2) với trọng số của từng vị trí trong (4). Tại checkpoint dùng để lấy mẫu, tỷ số hợp lý của GSPO bằng một. Khi giữ cố định phần văn bản đã lấy mẫu trước vị trí $k$, lợi thế và các trọng số, đóng góp của vị trí $k$ vào gradient của hàm mất mát hiệu chuẩn theo $v$ là

$$
g_{sk}^q=-\frac{A_s}{G T_s}\,w_{sk}^q\,\nabla_v\log p_{sk}(Z), \tag{5}
$$

Ở đây, $q\in\{\mathrm{raw},\mathrm{vis}\}$ ([Phụ lục A](#phu-luc-a)). Bộ chấm cung cấp phần thưởng để tính $A_s$. Ta lấy đạo hàm của log xác suất token đã lấy mẫu, lan truyền ngược qua bộ giải mã và các phép chiếu đã đóng băng để tới bộ mã hóa.

**Đơn vị lựa chọn.** Một đơn vị ẩn trong khối truyền thẳng của ViT đọc một đặc trưng qua một hàng của ma trận đầu vào và đưa giá trị kích hoạt trở lại biểu diễn chung qua cột tương ứng của ma trận đầu ra [[29](#ref-29)]. Chúng tôi gộp các trọng số này với hệ số chệch đầu vào thành một kênh

$$
v_i=\big(W_{\rm in}[i,:],\,b_{{\rm in},i},\,W_{\rm out}[:,i]\big). \tag{6}
$$

Cùng một kênh hoạt động tại nhiều vị trí không gian. Khi chỉ xét phần đóng góp trong (5) ứng với $v_i$ rồi lấy tổng trên tất cả vị trí và câu trả lời, ta thu được gradient của kênh cho một đầu vào

$$
g_i^q=-\frac1G\sum_{s=1}^G\frac{A_s}{T_s} \sum_{k=1}^{T_s}w_{sk}^q\nabla_{v_i}\log p_{sk}(Z), \tag{7}
$$

Cả hai cách tính gradient đều dùng ảnh gốc. Đóng góp từ các vị trí khác nhau có thể củng cố hoặc triệt tiêu lẫn nhau tùy theo hướng của chúng trong không gian tham số $v_i$. Do đó, ta không cần căn chỉnh token giữa các câu trả lời.

### 4.4. Xếp hạng kênh ViT và kiểm định ticket thị giác

Ở bước 4, chúng tôi tìm những kênh có bước cập nhật đề xuất giúp mô hình cải thiện trên ảnh mới với chi phí thấp đối với các tác vụ trước. Trước hết, chúng tôi ước lượng lợi ích và chi phí cho từng kênh. Sau đó, chúng tôi đánh giá các kênh đã chọn cùng nhau, vì bộ giải mã vẫn sẽ tiếp tục thích nghi trong quá trình huấn luyện.

**Mức độ nhất quán giữa các tập ảnh.** Gradient lớn trên chính những ảnh dùng để tính bước cập nhật có thể bắt nguồn từ nhiễu lấy mẫu. Chúng tôi chia ảnh hiệu chuẩn thành hai nửa $A$ và $B$, đề xuất một bước cập nhật trên nửa này và đánh giá hướng cập nhật trên nửa kia. Gọi $\bar u_{i,A}$ là độ dịch chuyển đề xuất trung bình của kênh $i$ trên các lô nhỏ (*minibatch*) thuộc $A$. Mỗi đề xuất sử dụng gradient thông thường và cách chuẩn hóa ở bước đầu tiên của Adam [[7](#ref-7)]. Gọi $\bar g^q_{i,B}$ là gradient trung bình của hàm mất mát hiệu chuẩn trên $B$ với $q\in\{\mathrm{raw},\mathrm{vis}\}$. Nếu kênh có $c_i$ tham số, điểm lợi ích của kênh là

$$
S_i^q=-\frac{ \langle\bar g^q_{i,A},\bar u_{i,B}\rangle+ \langle\bar g^q_{i,B},\bar u_{i,A}\rangle}{2c_i}. \tag{8}
$$

Giữa hai cách ước lượng, chỉ gradient dùng để *đánh giá* bước cập nhật thay đổi. Cả hai cùng ước lượng kết quả mà bộ tối ưu thông thường có thể đạt được. Với một kênh cố định và các lô dữ liệu độc lập, cùng phân phối, kỳ vọng của điểm này bằng mức giảm bậc nhất trên mỗi tham số của hàm mất mát thay thế tương ứng trên dữ liệu mới, khi giữ cố định các đại lượng dùng để hiệu chuẩn ([Phụ lục B.1](#phu-luc-b1)).

**Tác dụng của việc gán trọng số sau khi bộ giải mã thích nghi.** Với một bước đề xuất cố định, gọi $a_k$ là đóng góp có dấu của token $k$ vào mức giảm bậc nhất khi chưa gán trọng số. Ta chọn thang đo sao cho trung bình của $a_k$ trên các token hợp lệ bằng mức giảm ứng với đầu vào đang xét. Nếu $w_k$ là trọng số thị giác của token đó thì

$$
\overline{wa}-\bar a = \operatorname{Cov}_k(w_k,a_k)+(\bar w-1)\bar a . \tag{9}
$$

Với một đầu vào có độ nhạy đủ lớn, $\bar w$ xấp xỉ một. Một kênh được cộng thêm điểm khi bước cập nhật giúp ích nhiều nhất tại những vị trí nhạy với ảnh. Nếu mọi vị trí đều hưởng lợi như nhau, việc tập trung trọng số vào một số vị trí gần như không làm thay đổi điểm. Nếu bước cập nhật thông thường bằng không, cả hai ước lượng đều bằng không.

Một câu trả lời cũng có thể nhận tổng trọng số lớn hơn chỉ vì nó phụ thuộc vào ảnh nhiều hơn. Hoán vị trọng số bên trong từng câu trả lời sẽ phá vỡ sự tương ứng giữa trọng số và từng token cụ thể, trong khi vẫn giữ nguyên tổng trọng số của mỗi câu trả lời. [Phụ lục B.1](#phu-luc-b1) trình bày phép phân rã chính xác ở cấp độ từng câu trả lời.

**Chọn ticket có xét đến nguy cơ quên.** Điểm lợi ích ước lượng mức độ một kênh có thể giúp ích cho tác vụ hiện tại. Ta còn phải ước lượng tổn thất mà việc thay đổi kênh ấy có thể gây ra cho các tác vụ trước. Vì bộ mã hóa cung cấp cùng một biểu diễn cho mọi câu hỏi về một ảnh, một dịch chuyển mà câu hỏi hiện tại không phát hiện được vẫn có thể ảnh hưởng đến các câu trả lời trước đây, như thể hiện trong (1). Chỉ dựa vào các rollout hiện tại, ta không thể xác định được những hướng này.

**Ghi nhận độ nhạy trước khi loại bỏ dữ liệu của một tác vụ.** Với mỗi tọa độ tham số thị giác $j$ thuộc kênh $i$ đủ điều kiện lựa chọn, chúng tôi tích lũy bình phương gradient của log xác suất các câu trả lời trước đây vào $\Omega^\pi_{ij}$. Đại lượng này phản ánh mức độ phụ thuộc đã bộc lộ qua các câu trả lời cũ. Những chi tiết thị giác hiếm khi được hỏi tới có thể đóng góp rất ít vào thống kê này. Vì vậy, chúng tôi còn ước lượng mức độ mà kênh $i$ có thể làm thay đổi chính các đặc trưng thị giác đã chuẩn hóa. Chúng tôi tích lũy bình phương chuẩn của ma trận Jacobi của các đặc trưng đó, tính trên mỗi tham số, vào $\Omega^Z_i$. Giá trị ban đầu được ước lượng bằng mô hình đã tiền huấn luyện trên tập ảnh dùng để huấn luyện tác vụ đầu tiên. [Phụ lục C](#phu-luc-c) trình bày các ước lượng và cách chuẩn hóa.

**Xếp hạng các thay đổi được đề xuất.** Ngay cả với một kênh có độ nhạy cao, nếu bước dịch chuyển đề xuất rất nhỏ thì rủi ro bậc nhất đối với biểu diễn cũng thấp. Chúng tôi nhân từng độ nhạy với trung bình bình phương bước cập nhật đề xuất trên các lô hiệu chuẩn

$$
C_i=\frac{1}{2c_i}\sum_{j=1}^{c_i} (\Omega^\pi_{ij}+\Omega^Z_i)\,\overline{u_{ij}^2}. \tag{10}
$$

Với mỗi cách tính điểm, chúng tôi chuẩn hóa riêng lợi ích và chi phí bằng trung vị của các giá trị dương tương ứng. Ký hiệu các đại lượng đã chuẩn hóa bằng dấu ngã, ta xếp hạng các kênh đủ điều kiện theo

$$
H_i^q=\widetilde S_i^q-\widetilde C_i,\qquad S_i^q>0 . \tag{11}
$$

Nếu chi phí bằng không, thành phần này đóng góp bằng không. Chúng tôi chọn các kênh đủ điều kiện theo thứ tự điểm giảm dần cho đến khi đạt hạn mức của từng lớp trong ngân sách tham số chung. Hai cách tính điểm tạo ra tối đa hai ticket khác nhau và không rỗng. Chi phí ước lượng mức độ mà thay đổi đề xuất có thể tác động đến những gì đã học. Ngân sách cố định giới hạn số tham số được phép dịch chuyển, còn thứ hạng quyết định những kênh nào được sử dụng ngân sách đó. Nếu hai cách xếp hạng chọn cùng một tập kênh, chúng tôi chỉ đánh giá ticket ấy một lần.

**Kiểm tra lợi ích tăng thêm của việc cập nhật thị giác.** Cuối cùng, ta cần quyết định có nên cập nhật nhánh thị giác hay không. Thành phần lợi ích trong (11) ước lượng mức giảm cục bộ của hàm mất mát hiệu chuẩn. Để biết mức giảm này có ý nghĩa gì đối với việc học, ta cần biết riêng bộ giải mã sẽ tiến bộ đến đâu trong cùng số bước.

**Huấn luyện tiếp theo từng cặp.** Từ cùng một mô hình đã thích nghi và cùng trạng thái bộ tối ưu của bộ giải mã, chúng tôi huấn luyện tiếp trong bốn bước theo phương án Full Text và theo từng phương án Full Text kết hợp với một ticket khác nhau, không rỗng. Mọi nhánh cùng sử dụng các câu trả lời được lấy mẫu tại thời điểm phân nhánh và cùng học trên bốn lô dữ liệu không giao nhau bằng GSPO thông thường. Sau bước đầu tiên, gradient và trạng thái bộ tối ưu của các nhánh có thể bắt đầu khác nhau.

**Quyết định chấp nhận trên ảnh mới.** Tiếp theo, mỗi nhánh sinh câu trả lời mới trên cùng một tập ảnh dành riêng cho kiểm định thuộc tác vụ hiện tại. Với ảnh $b$, gọi $d_b$ là chênh lệch điểm trung bình giữa nhánh có ticket và Full Text qua các lần lấy mẫu ghép cặp. Chúng tôi lấy trung bình các chênh lệch trong từng ảnh trước khi tổng hợp trên nhiều ảnh. Nhờ đó, các lần sinh lặp lại trên cùng một ảnh được xử lý chung. Các trường hợp hòa không đóng góp bằng chứng. Để tích lũy bằng chứng về mức cải thiện nhất quán giữa các ảnh, chúng tôi dùng

$$
E=\tfrac14\sum_{\beta\in\{1/4,1/2,3/4,1\}} \prod_{b=1}^{n}(1+\beta d_b). \tag{12}
$$

Với $M$ ticket khác nhau, chúng tôi yêu cầu $E\ge M/0.05$ và mức cải thiện quan sát được phải lớn hơn 0,5 điểm phần trăm. Trong số các ticket đạt yêu cầu và có mức cải thiện cách mức tốt nhất không quá nửa điểm phần trăm, chúng tôi ưu tiên ticket có tổng chi phí thấp nhất. Nếu không ticket nào đạt, chúng tôi giữ Full Text.

**Huấn luyện với mặt nạ đã chọn.** Chúng tôi giữ lại trọng số mô hình và trạng thái bộ tối ưu của nhánh được chọn, đồng thời đưa các ảnh hiệu chuẩn và kiểm định trở lại tập huấn luyện. Trong phần còn lại của tác vụ, GSPO thông thường cập nhật toàn bộ tham số của bộ giải mã. Ở ViT, chỉ những hàng, hệ số chệch và cột thuộc ticket được chấp nhận mới được cập nhật. Tất cả các kênh vẫn tham gia truyền xuôi. Lớp nhúng các mảnh ảnh (*patch embedding*), các khối chú ý thị giác và các mô-đun chiếu được giữ cố định. Quá trình lựa chọn lặp lại ở tác vụ tiếp theo. [Phụ lục D](#phu-luc-d) trình bày đầy đủ quy trình.

**Mệnh đề 1.** *Cố định các nhánh đã huấn luyện tiếp trước khi chấm điểm. Giả sử các cụm ảnh được lấy mẫu từ cùng một quần thể và dữ liệu kiểm định, bao gồm ảnh và các lần lấy mẫu câu trả lời tương ứng, độc lập giữa các cụm. Tại thời điểm đánh giá này, xác suất chọn phải bất kỳ ticket nào có lợi ích kỳ vọng không dương so với Full Text không vượt quá $0.05$ cho mỗi tác vụ.*

Với một ticket như vậy, mỗi thừa số không âm trong (12) có kỳ vọng không quá một. Nhờ tính độc lập, mỗi tích cũng có kỳ vọng không quá một. Áp dụng bất đẳng thức Markov và chặn trên xác suất của hợp các biến cố, ta thu được kết quả trên ([Phụ lục D.1](#phu-luc-d1)).

Cổng kiểm định chỉ quan sát tác vụ hiện tại. Nó không xác nhận được khả năng duy trì kiến thức cũ, và một lợi thế ở giai đoạn đầu có thể đảo chiều về sau. Khả năng phát hiện lợi ích cũng phụ thuộc vào số ảnh. Với hai ticket và 512 ảnh, ngay cả phân phối điểm ghép cặp thuận lợi nhất cũng đòi hỏi mức cải thiện trung bình ít nhất 0,925 điểm phần trăm. Cổng có thể bỏ sót những lợi ích nhỏ hoặc chỉ xuất hiện muộn.

## 5. Thực nghiệm

**MRCL trên Qwen3-VL-4B (%)** · Bảng 2 của Luo và cộng sự [[2](#ref-2)]

| Phương pháp | MedBook | Navigation | We-Math2 | Puzzle | FinMME | MFT ↑ | MFN ↑ | MTA ↑ |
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

## 6. Thảo luận

Để điểm thị giác phản ánh được một cơ hội cải thiện, bộ giải mã phải nhạy với chi tiết không gian và phải có một bước cập nhật khả thi giúp cải thiện dự đoán tại các vị trí nhạy với ảnh. Nếu sau giai đoạn khởi động, bộ giải mã vẫn chưa nhạy với một chi tiết, quy tắc gán trọng số có thể dành rất ít tín hiệu cho chính những kênh mà tác vụ mới cần. Cổng kiểm định chỉ có thể đánh giá các ứng viên mà quá trình hiệu chuẩn cung cấp.

Khi cổng đóng, cách diễn giải kết quả cũng thay đổi. Nếu không có ticket thị giác nào được chọn, mô hình được giữ lại tuân theo đúng quy tắc huấn luyện của nhánh Full Text trong phép thử ghép cặp. Nếu điều này xảy ra ở mọi tác vụ, ta phải tìm nguyên nhân khác để giải thích bất kỳ lợi thế nào so với một phương pháp học liên tục khác. Khi ấy, không thể quy lợi thế đó cho việc thích nghi nhánh thị giác. Ngược lại, một phép thử ngắn cho kết quả tích cực cũng cho biết rất ít về khả năng duy trì các kỹ năng cũ. Để đánh giá MATC, cần xác định các cập nhật thị giác đã chọn giúp ích thêm được gì cho một bộ giải mã vốn đã đủ mạnh và sau các cập nhật ấy, mô hình còn giữ được những gì.

## Tác động của nghiên cứu

Một mô hình có thể giữ nguyên độ chính xác trung bình nhưng mất khả năng đọc một nhóm nhãn hoặc sơ đồ cụ thể. Báo cáo lỗi theo từng tác vụ và theo mức độ phụ thuộc vào ảnh giúp phát hiện dạng suy giảm này. Kết quả trên các câu hỏi trong giáo trình y khoa chưa đủ để kết luận rằng mô hình phù hợp cho việc ra quyết định lâm sàng.

<a name="tai-lieu-tham-khao"></a>

## Tài liệu tham khảo

1. <a name="ref-1"></a>Lai S., Zhao H., Feng R., Ma C., Liu W., Zhao H., Lin X., Yi D., Zhang Q., Liu H., Meng G., Zhu F. (2026). Reinforcement Fine-Tuning Naturally Mitigates Forgetting in Continual Post-Training. *Proceedings of the 43rd International Conference on Machine Learning (ICML), 306*.
2. <a name="ref-2"></a>Luo M., Wang Z., Zhou Z., Ye B., Zhao J., Zhang M., Wei T. (2026). [RL Forgets! Towards Continual Policy Optimization](https://arxiv.org/abs/2607.04364). *arXiv 2607.04364*.
3. <a name="ref-3"></a>Lou M., Guo H., Chen L., Yu Y. (2026). [Overcoming Catastrophic Forgetting in Visual Continual Learning with Reinforcement Fine-Tuning](https://neurips.cc/virtual/2026/poster/151854). *Advances in Neural Information Processing Systems*.
4. <a name="ref-4"></a>Frankle J., Carbin M. (2019). The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks. *International Conference on Learning Representations (ICLR)*.
5. <a name="ref-5"></a>Zhang Z., Zhang Q., Gao Z., Zhang R., Shutova E., Zhou S., Zhang S. (2024). Gradient-Based Parameter Selection for Efficient Fine-Tuning. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), tr. 28566–28577*.
6. <a name="ref-6"></a>Huang S., Qu X., Li Y., Luo Y., He Z., Liu D., Cheng Y. (2026). [Spotlight on Token Perception for Multimodal Reinforcement Learning](https://iclr.cc/virtual/2026/poster/10008609). *International Conference on Learning Representations*.
7. <a name="ref-7"></a>Kingma D. P., Ba J. (2015). Adam: A Method for Stochastic Optimization. *International Conference on Learning Representations (ICLR)*.
8. <a name="ref-8"></a>Shao Z., Wang P., Zhu Q., Xu R., Song J., Bi X., Zhang H., Zhang M., Li Y. K., Wu Y., Guo D. (2024). [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300). *arXiv 2402.03300*.
9. <a name="ref-9"></a>Zheng C., Liu S., Li M., Chen X., Yu B., Gao C., Dang K., Liu Y., Men R., Yang A., Zhou J., Lin J. (2025). [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071). *arXiv 2507.18071*.
10. <a name="ref-10"></a>Luo L., Zhang G., Xu H., Li R., Fang C., Fan L. (2026). [Beyond Forgetting: Diagnosing and Harnessing Shared Reasoning in Continual RLVR](https://arxiv.org/abs/2608.18574). *arXiv 2608.18574*.
11. <a name="ref-11"></a>Kirkpatrick J., Pascanu R., Rabinowitz N., Veness J., Desjardins G., Rusu A. A., Milan K., Quan J., Ramalho T., Grabska-Barwinska A., và cộng sự (2017). Overcoming Catastrophic Forgetting in Neural Networks. *Proceedings of the National Academy of Sciences (PNAS), 114(13), tr. 3521–3526*.
12. <a name="ref-12"></a>Huang Y., Lin J., Zhou C., Yang H., Huang L. (2022). Modality Competition: What Makes Joint Training of Multi-Modal Network Fail in Deep Learning? (Provably). *Proceedings of the 39th International Conference on Machine Learning (ICML), tr. 9226–9259*.
13. <a name="ref-13"></a>Schrodi S., Hoffmann D. T., Argus M., Fischer V., Brox T. (2025). Two Effects, One Trigger: On the Modality Gap, Object Bias, and Information Imbalance in Contrastive Vision-Language Models. *International Conference on Learning Representations (ICLR)*.
14. <a name="ref-14"></a>Huang L., Cao X., Lu H., Meng Y., Yang F., Liu X. (2025). [Mind the Gap: Preserving and Compensating for the Modality Gap in CLIP-Based Continual Learning](https://arxiv.org/abs/2507.09118). *arXiv 2507.09118*.
15. <a name="ref-15"></a>Peng T., Liu Y., Yang S., Hong Q., Tian Y. (2025). [Stabilizing the Modality Gap: Null-Space Projected Continual Learning for Vision-Language Models](https://arxiv.org/abs/2507.19839). *arXiv 2507.19839*.
16. <a name="ref-16"></a>Zhang P., Qiu Z., Yu D., Cao S., Zheng J., Lu Y., Fu H. (2026). [AIM: Asymmetric Information Masking for Visual Question Answering Continual Learning](https://arxiv.org/abs/2604.14779). *arXiv 2604.14779*.
17. <a name="ref-17"></a>Xue J., Kang H., Luo W., Chen J., Guo X. (2026). [Not Every Image Teaches Vision: Visual-Necessity-Gated Continual Learning for Multimodal Large Language Models](https://neurips.cc/virtual/2026/poster/149631). *Advances in Neural Information Processing Systems*.
18. <a name="ref-18"></a>Li K., Zhu Z., và cộng sự (2026). [A Visual Dependence-Aware Framework for Multimodal Unsupervised Continual Post-Training](https://arxiv.org/abs/2608.26095). *arXiv 2608.26095*.
19. <a name="ref-19"></a>Jin S., Wang P., Huang X., và cộng sự (2026). [Entropy Is Not Enough: Unlocking Effective Reinforcement Learning for Visual Reasoning via Vision-Anchored Token Selection](https://arxiv.org/abs/2606.03937). *arXiv 2606.03937*.
20. <a name="ref-20"></a>Mallya A., Lazebnik S. (2018). PackNet: Adding Multiple Tasks to a Single Network by Iterative Pruning. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), tr. 7765–7773*.
21. <a name="ref-21"></a>Wang X., Chen T., Ge Q., Xia H., Bao R., Zheng R., Zhang Q., Gui T., Huang X. (2023). Orthogonal Subspace Learning for Language Model Continual Learning. *Findings of the Association for Computational Linguistics: EMNLP 2023, tr. 1065–1081*.
22. <a name="ref-22"></a>Zhang J., You J., Panda A., Goldstein T. (2025). LoRI: Reducing Cross-Task Interference in Multi-Task Low-Rank Adaptation. *Conference on Language Modeling (COLM)*.
23. <a name="ref-23"></a>Das Biswas S., Zhang Y., Pal A., Bhargava R., Roy K. (2026). ELLA: Efficient Lifelong Learning for Adapters in Large Language Models. *Proceedings of the 19th Conference of the European Chapter of the Association for Computational Linguistics (EACL)*.
24. <a name="ref-24"></a>Panda A., Isik B., Qi X., Bubeck S., Mittal P., Koyejo S. (2024). [Lottery Ticket Adaptation: Mitigating Destructive Interference in LLMs](https://arxiv.org/abs/2406.16797). *arXiv 2406.16797*.
25. <a name="ref-25"></a>Hwang H., Son N. D., Kim D. (2026). [Model-Dowser: Data-Free Importance Probing to Mitigate Catastrophic Forgetting in Multimodal Large Language Models](https://proceedings.mlr.press/v306/hwang26g.html). *Proceedings of the 43rd International Conference on Machine Learning, tr. 49126–49153*.
26. <a name="ref-26"></a>Damirchi H., Rodriguez-Opazo C., Abbasnejad E., Zhang Z., Shi J. (2025). [The Quest for Winning Tickets in Low-Rank Adapters](https://arxiv.org/abs/2512.22495). *arXiv 2512.22495*.
27. <a name="ref-27"></a>Adewuyi I., Okibe S., Ivanov V. (2026). [The Multiple Ticket Hypothesis: Random Sparse Subnetworks Suffice for RLVR](https://arxiv.org/abs/2602.01599). *arXiv 2602.01599*.
28. <a name="ref-28"></a>Kumar A., Raghunathan A., Jones R., Ma T., Liang P. (2022). Fine-Tuning Can Distort Pretrained Features and Underperform Out-of-Distribution. *International Conference on Learning Representations (ICLR)*.
29. <a name="ref-29"></a>Geva M., Schuster R., Berant J., Levy O. (2021). Transformer Feed-Forward Layers Are Key-Value Memories. *Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing (EMNLP), tr. 5484–5495*.


<a name="phu-luc-a"></a>

## Phụ lục A. Hàm mục tiêu huấn luyện và hai gradient hiệu chuẩn

**Huấn luyện.** Với mỗi cặp ảnh và câu hỏi, chúng tôi lấy mẫu $G=8$ câu trả lời. Trên MRCL, phần thưởng huấn luyện $r_s$ của câu trả lời $s$ bằng phần thưởng theo độ chính xác của tác vụ cộng với một khoản phạt độ dài. Khoản phạt bằng $-0.5$ nếu câu trả lời có ít hơn 20 từ khi tách theo khoảng trắng và bằng không trong các trường hợp còn lại. Bộ chấm có thể cho điểm một phần. Cụ thể, ở tác vụ Navigation, phần thưởng huấn luyện đo mức độ trùng khớp với đoạn đầu của lộ trình. Cổng kiểm định và bước kiểm tra trên tập test đều dùng bộ chấm dành cho đánh giá, không áp dụng khoản phạt độ dài khi huấn luyện. Sự phân biệt này có ý nghĩa khi hai câu trả lời có cùng điểm đánh giá cuối cùng nhưng nhận phần thưởng huấn luyện khác nhau.

Đặt $A_s=(r_s-\bar r)/(\operatorname{sd}(r)+10^{-4})$, trong đó độ lệch chuẩn mẫu được tính trong nhóm câu trả lời cho cùng một đầu vào. Nếu mọi phần thưởng trong nhóm đều bằng nhau, lợi thế bằng không. Chúng tôi tính lợi thế trước khi xáo trộn các câu trả lời. Gọi $T_s$ là số token đã sinh, tính cả token kết thúc nếu được lấy mẫu và bỏ qua các token đệm. Với phần văn bản đã lấy mẫu trước đó được giữ cố định, gọi $p_{sk}$ và $p^{\mathrm{old}}_{sk}$ lần lượt là xác suất của token thứ $k$ theo chính sách hiện tại và chính sách đã sinh ra câu trả lời. Cả hai xác suất đều được tính ở nhiệt độ $0.8$. Ta định nghĩa

$$
R_s(w)=\exp\left(\frac{1}{T_s}\sum_{k=1}^{T_s} w_{sk} (\log p_{sk}-\log p^{\rm old}_{sk})\right), \tag{13}
$$

$$
\mathcal L(w)=-\frac{1}{|\mathcal B|}\sum_{s\in\mathcal B} \min\big\{R_s(w)A_s,\operatorname{clip}(R_s(w),0.9997,1.0004)A_s\big\}. \tag{14}
$$

Ở đây, $\mathcal B$ là tập chỉ số của các câu trả lời trong lô dữ liệu dùng cho một lần cập nhật trên toàn hệ thống. Khi huấn luyện, kể cả bốn bước thử nghiệm, chúng tôi luôn dùng $w_{sk}=1$. Hàm mất mát huấn luyện không chứa thành phần phạt KL hay thành phần điều chuẩn dựa trên lịch sử. Các đại lượng lịch sử chỉ ảnh hưởng đến việc chọn ticket. Chúng tôi dùng hàm mục tiêu GSPO cơ sở trong phép so sánh trên MRCL [[9](#ref-9), [2](#ref-2)]. Việc bổ sung thành phần phạt theo độ quan trọng và cho phép huấn luyện khối hợp nhất đặc trưng (*merger*) là hai lựa chọn thực nghiệm riêng của CPO.

**Hiệu chuẩn.** Tại cùng một bộ tham số, chúng tôi tính xác suất trên đầu vào gốc và đầu vào đã lấy trung bình theo không gian mà không theo dõi gradient. Tại mỗi điểm đưa đặc trưng thị giác vào bộ giải mã, kể cả từng đầu vào DeepStack, chúng tôi lấy trung bình trên các vị trí riêng cho từng ảnh, rồi sao chép giá trị trung bình đó trở lại các vị trí ban đầu. Văn bản, tiền tố của câu trả lời, số token thị giác và chỉ số vị trí đều được giữ nguyên. Với một nhóm câu trả lời, đặt $N=\sum_s T_s$ và $d_{sk}=\min(\delta_{sk},5)$. Hai bộ trọng số là

$$
w^{\mathrm{raw}}_{sk}=1,\qquad w^{\mathrm{vis}}_{sk}=\frac{N d_{sk}}{10^{-8}+\sum_{s',k'}d_{s'k'}} . \tag{15}
$$

Trên đầu vào gốc, chúng tôi tính gradient của (14) riêng cho từng bộ trọng số, trong cả hai lần đều giữ cố định lợi thế, xác suất cũ và trọng số. Vì đánh giá ngay tại chính sách đã sinh dữ liệu nên $R_s=1$ và phép cắt ngưỡng không có tác dụng. Với nhóm không đo được độ nhạy nào, gradient có trọng số thị giác bằng không. Hàm mất mát trên các lô huấn luyện tiếp theo vẫn giữ nguyên. Mọi phép tính đều sử dụng bộ chấm sẵn có của tác vụ, không cần thêm nhãn mô tả nội dung thị giác.

<a name="phu-luc-b"></a>

## Phụ lục B. Tín hiệu hiệu chuẩn đo lường điều gì?

**Giới hạn của biểu diễn đóng băng.** Xét hai ảnh có cùng xác suất xuất hiện, cùng câu hỏi và hai tập câu trả lời đúng không giao nhau. Nếu chúng tạo ra đầu vào thị giác giống hệt nhau cho bộ giải mã và không có đầu vào nào khác phụ thuộc vào ảnh, mọi bộ giải mã đều sinh cùng một phân phối câu trả lời cho hai ảnh đó. Độ chính xác trung bình theo tiêu chí khớp hoàn toàn trên cặp ảnh này không thể vượt quá một nửa. Tổng quát hơn, nếu hai phân phối câu trả lời là $P$ và $Q$, còn hai tập đáp án đúng không giao nhau là $U$ và $V$, thì

$$
\tfrac12(P(U)+Q(V))\le\tfrac12(1+P(U)-Q(U)) \le\tfrac12(1+\operatorname{TV}(P,Q)). \tag{16}
$$

Cận trên này áp dụng cho các phân phối câu trả lời. Khoảng cách Euclid nhỏ giữa hai biểu diễn khác nhau chưa chắc dẫn đến khoảng cách biến phân toàn phần (*total variation*, TV) nhỏ giữa các phân phối sau khi bộ giải mã thích nghi. Vì vậy, chúng tôi chỉ dùng trường hợp hai biểu diễn trùng khít để chỉ ra giới hạn của phương pháp và đo trực tiếp hiệu năng của Full Text.

**Thay đổi mà câu hỏi hiện tại không phát hiện được.** Gọi $J_\ell(Z,x)$ là điểm kỳ vọng của bộ chấm đối với một câu hỏi. Đặt $e_{\ell,x}=\nabla_Z J_\ell(Z,x)$ để biểu diễn hướng mà điểm số nhạy với sự thay đổi của các token thị giác. Theo xấp xỉ bậc nhất, một cập nhật nhỏ $u_i$ ở kênh $i$ làm các token đó dịch chuyển một lượng $D_i u_i$, với $D_i=\partial Z_v(I)/\partial v_i$. Điểm số thay đổi tương ứng một lượng

$$
\Delta J_\ell \simeq e_{\ell,x}^{\top}D_i u_i . \tag{17}
$$

Với cùng một ảnh, bộ mã hóa cho cùng một ma trận $D_i$ đối với mọi câu hỏi. Hướng đọc thông tin $e_{\ell,x}$ lại thay đổi theo câu hỏi. Một dịch chuyển trực giao với hướng đọc hiện tại vẫn có thể ảnh hưởng đến câu hỏi khác nếu hướng đọc của câu hỏi ấy có thành phần dọc theo dịch chuyển này.

Đó là sự bất đối xứng giữa hai phương thức mà chúng tôi nghiên cứu. Cập nhật bộ giải mã giữ nguyên $Z_v(I)$ và có thể thay đổi câu trả lời theo cách phụ thuộc vào từng câu hỏi. Cập nhật ấy cũng có thể làm mất một cách đọc ảnh mà mô hình từng học. Do đó, với cùng mức cải thiện trên tác vụ mới, liệu cập nhật thị giác có khiến mô hình quên *nhiều hơn* hay không vẫn là một giả thuyết thực nghiệm.

**Thay đổi mà bộ giải mã chưa biết khai thác.** Một kênh cũng có thể bị bỏ sót vì lý do ngược lại. Kênh đó có thể mã hóa một chi tiết cần cho tác vụ hiện tại nhưng bộ giải mã chưa biết cách đọc. Giả sử ta giữ nguyên bộ mã hóa trong khi bộ giải mã chuyển từ $\ell_0$ sang $\ell_*$. Với cùng một ảnh và câu hỏi, quy tắc đạo hàm hàm hợp cho ta

$$
\nabla_{v_i}J_{\ell_*}-\nabla_{v_i}J_{\ell_0} =D_i^\top(e_{\ell_*,x}-e_{\ell_0,x}). \tag{18}
$$

Một kênh ban đầu nhận ít tín hiệu học có thể trở nên hữu ích khi bộ giải mã bắt đầu đọc một phần khác của ảnh. Thay đổi độ lớn của gradient ban đầu không khôi phục được một hướng còn thiếu. Đẳng thức này cũng chỉ ra một trường hợp thất bại. Nếu bộ giải mã vẫn không nhạy với một đặc trưng, chỉ chờ thêm sẽ không cung cấp bằng chứng mới về đặc trưng đó.

**Vì sao một cập nhật có thể ảnh hưởng đến câu hỏi khác?** Với một ảnh cố định, gọi $e$ và $e'$ là hai hướng đọc trong (17). Gọi $P_{e^\perp}$ là phép chiếu lên phần bù trực giao của $e$, với quy ước $P_{0^\perp}$ là ánh xạ đồng nhất. Giả sử điểm kỳ vọng khả vi theo đầu vào thị giác. Nếu $e^\top D_i u_i=0$ thì

$$
|{e'}^\top D_i u_i|\le \|P_{e^\perp}e'\|_2\,\|D_i u_i\|_2. \tag{19}
$$

Bất đẳng thức trên thu được bằng cách loại thành phần của $e'$ song song với $e$. Để có tác động khác không, hướng dịch chuyển phải là một hướng có thể tạo ra qua $D_i$. Dấu của tác động phụ thuộc vào cập nhật thực tế. Khi đổi ảnh, ma trận Jacobi cũng thay đổi. Nếu giữ nguyên bộ mã hóa và ảnh ban đầu rồi lấy hiệu hai biểu thức đạo hàm hàm hợp tại hai checkpoint của bộ giải mã, ta thu được (18). Đạo hàm của điểm kỳ vọng mô tả khả năng quan sát một thay đổi thông qua bộ chấm. Hàm mục tiêu thay thế dùng khi huấn luyện, được tính từ các mẫu và có cắt ngưỡng, là một đại lượng khác.

**Gradient nhỏ và bước cập nhật thích nghi.** Một câu trả lời dài có thể chứa nhiều số hạng ít phụ thuộc vào ảnh. Chúng chỉ làm giảm độ tin cậy của ước lượng gradient khi tổng phương sai mà chúng đóng góp, kể cả hiệp phương sai với các số hạng còn lại, lớn so với tín hiệu mà chúng bổ sung. Giả sử các gradient vô hướng độc lập có trung bình $\mu$, phương sai $\sigma^2$ và $\mu^2+\sigma^2>0$. Nếu chuẩn hóa bằng căn trung bình bình phương cố định của tổng thể, độ dịch chuyển $U=-\eta\sum_{k=1}^n g_k/\sqrt{\mu^2+\sigma^2}$ thỏa mãn

$$
\mathbb E U^2=\eta^2\big[n^2\rho+n(1-\rho)\big], \qquad \rho=\frac{\mu^2}{\mu^2+\sigma^2}. \tag{20}
$$

Hai số hạng ở vế phải lần lượt là bình phương kỳ vọng và phương sai của $U$. Khi $\mu$ tiến về không trong khi phương sai vẫn dương và cố định, mức cải thiện kỳ vọng theo xấp xỉ tuyến tính tiến về không, nhưng tham số vẫn có thể dịch chuyển. AdamW sử dụng các mômen được cập nhật theo thời gian, hằng số ổn định số học, suy giảm trọng số và lịch tốc độ học. Phép tính này không cho một cận dưới phổ quát đối với độ dịch chuyển của AdamW hay mức độ quên.

<a name="phu-luc-b1"></a>

### B.1. Sự nhất quán của bước cập nhật và đóng góp của vị trí token

Với một lô hiệu chuẩn $B$, gọi $g_{i,B}^q$ là gradient của hàm mất mát theo kênh $i$ khi dùng cách gán trọng số $q$. Bước cập nhật đề xuất cho tọa độ $j$ là

$$
u_{ij,B}=-\eta_{\max}\frac{g^{\mathrm{raw}}_{ij,B}}{|g^{\mathrm{raw}}_{ij,B}|+10^{-8}}. \tag{21}
$$

Chúng tôi áp dụng ánh xạ phi tuyến này trước khi lấy trung bình trong từng nửa tập hiệu chuẩn. Ánh xạ xấp xỉ bước cập nhật thích nghi đầu tiên khi các mômen khởi tạo bằng không. Nó bỏ qua phép cắt ngưỡng gradient toàn cục, suy giảm trọng số, hệ số tức thời của lịch tốc độ học và sai số làm tròn. Khi chạy thử thực tế, cả ba nhánh cùng xuất phát từ trạng thái bộ tối ưu có mômen khác không của bộ giải mã đã qua giai đoạn khởi động.

Với hai nửa độc lập được lấy mẫu theo cùng một quy luật, nếu kênh đã được cố định trước khi lấy mẫu thì

$$
\mathbb E S_i^q= -\frac{\langle\mathbb E g_{i,B}^q,\mathbb E u_{i,B}\rangle}{c_i} =-\frac{\mathbb E\langle g_{i,B'}^q,u_{i,B}\rangle}{c_i}, \tag{22}
$$

Trong đó, $B'$ là một lô độc lập. Đẳng thức này có được bằng cách tách kỳ vọng của từng tích chéo trong (8) nhờ tính độc lập. Nếu gradient dùng để đánh giá có trung bình bằng không, điểm kỳ vọng cũng bằng không. Kết quả này có thể không còn đúng sau khi lấy cực đại trên các kênh hoặc khi xét có điều kiện trên một tập dữ liệu hữu hạn được chia không hoàn lại. Nếu gradient của hàm mất mát thay thế với các đại lượng đã cố định thỏa điều kiện Lipschitz với hằng số $K_i$ dọc theo bước cập nhật, sai số khi xấp xỉ bậc nhất mức giảm mất mát trên mỗi tham số không vượt quá $K_i\|u_{i,B}\|^2/(2c_i)$. Hàm thay thế này coi các tiền tố đã lấy mẫu và các trọng số là cố định. Độ chính xác sau khi hai nhánh cùng thích nghi được đo riêng.

**Mệnh đề 2.** *Cố định một bước đề xuất $u_i$ từ nửa dữ liệu đối diện và một nhóm câu trả lời cho cùng một đầu vào. Khi hoán vị đều ngẫu nhiên các trọng số trong từng câu trả lời, hiệu giữa đóng góp vào điểm thị giác ban đầu và kỳ vọng của đóng góp sau hoán vị bằng tổng các hiệp phương sai bên trong từng câu trả lời, với trọng số tỷ lệ theo độ dài.*

**Chứng minh.** Tại thời điểm hiệu chuẩn, định nghĩa đóng góp có dấu của token $k$ trong câu trả lời $s$ là

$$
a_{sk}=\frac{N A_s}{G T_s c_i} \langle \nabla_{v_i}\log p_{sk},u_i\rangle . \tag{23}
$$

Lấy đạo hàm của (14) tại $R_s=1$, ta thu được đóng góp của đầu vào đang xét vào mức giảm trên mỗi tham số là $N^{-1}\sum_{s,k}w_{sk}a_{sk}$. Trừ đi giá trị khi dùng trọng số đồng đều rồi trừ trung bình của các đại lượng trên $N$ vị trí hợp lệ, ta thu được (9). Với hoán vị $\tau_s$ của $T_s$ vị trí hợp lệ, ta có $\mathbb E_\tau w_{s,\tau_s(k)}=\bar w_s$. Do đó,

$$
\frac1N\sum_{s,k}\left(w_{sk}-\mathbb E_\tau w_{s,\tau_s(k)}\right)a_{sk} =\sum_s\frac{T_s}{N}\operatorname{Cov}_{k\mid s}(w_{sk},a_{sk}). \tag{24}
$$

Các hiệp phương sai dùng mẫu số bằng tổng số phần tử của tập hữu hạn tương ứng. Nhờ tính tuyến tính, đẳng thức vẫn đúng khi lấy trung bình trên các đầu vào, các bước đề xuất và cả hai chiều đánh giá chéo. $\square$

Ngay cả khi mọi hiệp phương sai bên trong từng câu trả lời đều bằng không, một câu trả lời vẫn có thể nhận tổng trọng số lớn hơn câu khác. Đối chứng hoán vị giữ nguyên sự khác biệt này. Nếu điểm thị giác cho kết quả tốt hơn hiệu chuẩn gốc nhưng chỉ ngang với đối chứng hoán vị, bằng chứng hiện có chưa cho phép kết luận vị trí token là nguồn gốc của mức cải thiện. Khi từng lớp có hạn mức riêng, thay đổi điểm cũng chưa chắc làm thay đổi ticket.


<a name="phu-luc-c"></a>

## Phụ lục C. Ước lượng độ nhạy mà không phát lại dữ liệu cũ

**Độ nhạy của các câu trả lời trước đây.** Sau mỗi tác vụ, trừ tác vụ cuối, chúng tôi lấy mẫu tối đa 256 ảnh huấn luyện khác nhau của tác vụ vừa hoàn tất. Với mỗi ảnh, chúng tôi chọn một câu hỏi và sinh một câu trả lời mới $y$. Tại mỗi tọa độ tham số thị giác $v_{ij}$ đủ điều kiện, chúng tôi tính trung bình thực nghiệm của bình phương đạo hàm log xác suất toàn chuỗi

$$
F^\pi_{t,ij}=\frac1{n_t}\sum_{b=1}^{n_t} \left(\partial_{v_{ij}}\sum_k\log p_{bk}\right)^2. \tag{25}
$$

Trong mã triển khai, các câu trả lời dùng để ghi nhận lịch sử được lấy mẫu ở nhiệt độ $1$, còn xác suất token được tính ở nhiệt độ $0.8$. Vì vậy, chúng tôi gọi thống kê dạng Fisher này là *độ nhạy của chính sách*. Đại lượng này không phải là Fisher chính xác của chính sách đang dùng để lấy mẫu. Phép bình phương được thực hiện trước khi lấy trung bình trên các ảnh. Chúng tôi tính cả những kênh đã được giữ cố định trong tác vụ vừa học.

**Độ nhạy của biểu diễn trên các ảnh trước đây.** Xét $K$ đầu ra thị giác, bao gồm đầu ra của khối hợp nhất cuối cùng và các đầu vào trung gian. Với một ảnh có $m$ vị trí ở mỗi đầu ra, gọi $z_{kj}$ là token thứ $j$ của đầu ra thứ $k$. Chúng tôi ghép các token đã chuẩn hóa thành $\widetilde Z$ và định nghĩa

$$
\widetilde z_{kj}=\frac{z_{kj}}{\sqrt{Km}\sqrt{\|z_{kj}\|_2^2+10^{-12}}}, \qquad F^Z_{t,i}=\frac{1}{c_i}\mathbb E_I\|\partial_{v_i}\widetilde Z_v(I)\|_F^2 . \tag{26}
$$

Với vectơ $\xi$ gồm các dấu ngẫu nhiên độc lập và đồng xác suất, ta có $\mathbb E\xi\xi^\top=\mathrm{Id}$. Do đó, với $D=\partial_{v_i}\widetilde Z$, ta được $\mathbb E\|D^\top\xi\|_2^2=\|D\|_F^2$. Dùng hai vectơ thăm dò như vậy cho mỗi ảnh, ta có thể ước lượng độ nhạy của mọi kênh bằng cách chỉ lấy đạo hàm qua nhánh thị giác. Ước lượng này không phân biệt dấu của thay đổi đặc trưng. Khi thay toàn bộ ma trận bằng một số vô hướng cho mỗi kênh, ta mất thông tin về khả năng triệt tiêu giữa các tọa độ.

**Lưu trữ và xếp hạng.** Với mỗi tác vụ, chúng tôi chuẩn hóa độ nhạy của chính sách bằng trung bình trên các tọa độ thị giác đủ điều kiện. Độ nhạy của biểu diễn thị giác được chuẩn hóa bằng trung bình có trọng số theo kích thước kênh. Nếu trung bình bằng không, thành phần tương ứng đóng góp bằng không. Ký hiệu các ước lượng đã chuẩn hóa là $\widehat F$. Độ nhạy thị giác ban đầu được ước lượng bằng mô hình đã tiền huấn luyện trên các ảnh dành cho huấn luyện của tác vụ đầu tiên. Ở tác vụ $t$, chúng tôi dùng

$$
\Omega^\pi_{ij}=\sum_{s=1}^{t-1}\widehat F^\pi_{s,ij}, \qquad \Omega^Z_i=\tfrac12\widehat F^Z_{0,i}+\sum_{s=1}^{t-1}\widehat F^Z_{s,i}. \tag{27}
$$

Mốc tham chiếu ban đầu chỉ mô tả tập ảnh đầu tiên này. Chúng tôi không truy cập dữ liệu tiền huấn luyện. Mô hình lưu một giá trị FP32 cho mỗi tọa độ tham số thị giác đủ điều kiện và một giá trị FP32 cho mỗi kênh. Chúng tôi không ước lượng lịch sử độ nhạy của bộ giải mã. Dung lượng lưu trữ vì thế không phụ thuộc vào số tác vụ.

Gọi $m_+$ là trung vị của các phần tử lớn hơn không. Với $S_i^q>0$, chúng tôi xếp hạng theo $S_i^q/m_+(S^q)-C_i/m_+(C)$ và bỏ thành phần chi phí nếu chi phí triệt tiêu. Bình phương bước cập nhật trong (10) được tính bằng cách bình phương từng đề xuất trên từng lô rồi lấy trung bình. Một kênh có lợi ích dương vẫn đủ điều kiện được xét ngay cả khi điểm xếp hạng cuối cùng âm.

Lớp có $n_l$ kênh được cấp hạn mức $\operatorname{round}(B n_l/P_V)$ kênh, đồng thời phải tuân thủ ngân sách tham số còn lại. Ở đây, $P_V$ là số tọa độ tham số thị giác đủ điều kiện. Chúng tôi dùng $B=\lfloor0.005(P_V+P_{\ell,\mathrm{MLP}})\rfloor$, trong đó số hạng thứ hai là tổng số tham số trong các ma trận truyền thẳng của bộ giải mã theo quy ước tính ngân sách chung. Chỉ bộ mã hóa thị giác chịu giới hạn này. Trên mô hình 4B, ngân sách cho phép cập nhật khoảng 14,46 triệu trong số 201,42 triệu tham số thị giác đủ điều kiện. Không kênh nào có lợi ích không dương được chọn. Nếu trong mọi nhóm câu trả lời cho cùng một đầu vào, các câu trả lời đều nhận phần thưởng độ chính xác như nhau, quá trình hiệu chuẩn không trả về ticket nào. Hai ticket trùng nhau chỉ được tính một lần.

<a name="phu-luc-d"></a>

## Phụ lục D. Lịch huấn luyện và lựa chọn bằng phép thử ghép cặp

### Thuật toán 1. MATC trên một tác vụ

Chỉ các kênh thị giác trải qua bước lựa chọn. Đầu vào gồm chính sách $(\ell,v)$, lịch sử độ nhạy thị giác $(\Omega^\pi,\Omega^Z)$, tập huấn luyện hiện tại và số bước $N_t$ trên quỹ đạo huấn luyện được giữ lại.

1. Chia dữ liệu theo ảnh thành ba tập dành cho huấn luyện, hiệu chuẩn và kiểm định. Đặt $w=\lceil0.15N_t\rceil$.
2. Huấn luyện Full Text trong $w$ bước trên tập huấn luyện. Giữ lại trạng thái bộ tối ưu của bộ giải mã.
3. Giữ cố định bộ mã hóa và sinh các câu trả lời phục vụ hiệu chuẩn. Dùng (8) và (10) để tính điểm cho hai phương án chọn ticket.
4. Gọi $\mathcal V$ là tập các ticket thị giác khác nhau và không rỗng. Đặt $h=0$.
5. Nếu có đủ dữ liệu cho cổng kiểm định và $\mathcal V$ không rỗng, thực hiện các bước sau.
   1. Đặt $h=4$. Tại checkpoint sau giai đoạn khởi động, lấy mẫu một khối câu trả lời trên tập huấn luyện và cố định bốn phần của khối này.
   2. Với từng $V\in\{\varnothing\}\cup\mathcal V$, khôi phục cùng một chính sách, các mômen của bộ tối ưu dành cho bộ giải mã và cùng vị trí trong lịch tốc độ học. Khởi tạo các mômen cho $V$.
   3. Trong mỗi nhánh, cập nhật tất cả tham số của bộ giải mã cùng các kênh thuộc $V$ trên bốn phần dữ liệu theo (14) với mọi trọng số bằng một. Sinh câu trả lời mới trên cùng các ảnh kiểm định và ghi lại điểm ghép cặp.
   4. Giữ lại phương án đạt yêu cầu theo (12), hoặc $V=\varnothing$ nếu không ticket nào đạt. Giữ cả trạng thái bộ tối ưu tương ứng.
6. Nếu không đủ điều kiện ở bước 5, giữ checkpoint sau giai đoạn khởi động và dùng $V=\varnothing$.
7. Đưa các tập hiệu chuẩn và kiểm định trở lại tập huấn luyện. Huấn luyện tiếp phương án đã giữ lại trong $N_t-w-h$ bước.
8. Nếu còn tác vụ tiếp theo, tích lũy cả hai loại độ nhạy thị giác từ các ảnh hiện tại, rồi loại bỏ các mẫu dữ liệu.

**Quyền truy cập dữ liệu.** Chúng tôi loại khỏi tập huấn luyện mọi ảnh có mã băm nội dung xuất hiện trong một tập kiểm tra. Nếu ảnh huấn luyện lặp lại giữa các tác vụ, ảnh được gán cho tác vụ xuất hiện sớm nhất. Khi xử lý tập kiểm tra, chương trình chia dữ liệu chỉ đọc các mã định danh. Sau khi xáo trộn các nhóm theo ảnh, chúng tôi dành riêng 128 ảnh để hiệu chuẩn và tối đa 512 ảnh để kiểm định, mỗi ảnh lấy một câu hỏi, đồng thời bảo đảm còn ít nhất 256 ảnh cho huấn luyện. Nếu số ảnh có thể dành cho kiểm định dưới 128, chúng tôi bỏ qua bước lựa chọn. Các câu hỏi khác về cùng những ảnh đã dành riêng cũng được loại khỏi tập huấn luyện cho đến khi có quyết định.

Khi đưa một tập ảnh trở lại quá trình huấn luyện, mọi câu hỏi đủ điều kiện của tập đó đều có cơ hội được lấy mẫu. Các câu trả lời đã sinh để kiểm định không được dùng lại làm mục tiêu huấn luyện. Không có tập hiệu chuẩn riêng cho bộ giải mã. Việc so khớp mã băm có thể bỏ sót những bản sao của ảnh đã được mã hóa lại.

**Các bước cập nhật.** Mỗi bước tối ưu sử dụng 256 câu trả lời. Một khối sinh đầy đủ gồm 128 nhóm đầu vào, mỗi nhóm có tám câu trả lời. Sau khi xáo trộn, một lần cập nhật có thể bao gồm câu trả lời từ hơn 32 đầu vào. Trên mỗi tiến trình huấn luyện phân tán, chúng tôi tính lợi thế trước khi xáo trộn các câu trả lời rồi chia chúng thành bốn phần không giao nhau. Mỗi nhánh huấn luyện tiếp sử dụng mỗi phần đúng một lần.

Với phần đầu tiên, mẫu số của tỷ số hợp lý dùng các xác suất hiện tại đã được tách khỏi đồ thị tính gradient. Với các phần còn lại, chúng tôi tính và cố định log xác suất của chính sách sinh dữ liệu trước lần cập nhật đầu tiên. Mỗi khối kết thúc khi chuyển giai đoạn và có thể ngắn hơn nếu cần. Khi có hai ticket, bốn phần dữ liệu thử nghiệm dùng chung đòi hỏi tổng cộng 12 lần cập nhật bộ tối ưu. Trong đó, bốn lần thuộc quỹ đạo được giữ lại. Tám lần cập nhật còn lại vẫn được tính vào chi phí tính toán.

Chúng tôi dùng AdamW với các hệ số $(0.9,0.999)$, hằng số ổn định số học $10^{-8}$, hệ số suy giảm trọng số $0.1$ cho các ma trận, ngưỡng chặn chuẩn gradient chung bằng $1$ và tốc độ học cực đại $5\times10^{-6}$. Tốc độ học tăng tuyến tính trong $10\%$ số bước đầu mỗi tác vụ rồi giảm theo hàm cosin. Lịch tốc độ học được duy trì liên tục qua thời điểm lựa chọn.

Các trọng số chính và mômen của bộ giải mã được lưu ở độ chính xác FP32 và phân chia giữa hai tiến trình. Ở nhánh thị giác, chỉ các lát tham số đã chọn mới có bản trọng số chính được phép cập nhật. Mô hình dùng trọng số BF16 và giữ trạng thái FP32 của nhánh được chọn trong phần còn lại của tác vụ. Trạng thái bộ tối ưu được khởi tạo lại giữa các tác vụ. Trong mọi phép so sánh nhằm phân tích cơ chế, khối hợp nhất đặc trưng được giữ cố định, trừ khi chính yếu tố này được chủ động thay đổi.

<a name="phu-luc-d1"></a>

### D.1. Phạm vi bảo đảm và khả năng phát hiện mức cải thiện của cổng kiểm định

Với mỗi ảnh kiểm định, chúng tôi lấy mẫu bốn câu trả lời ở nhiệt độ $0.5$. Các nhánh dùng cùng hạt giống ngẫu nhiên cho các yêu cầu sinh tương ứng. Điểm số trên cùng một ảnh có thể phụ thuộc lẫn nhau. Trước khi sử dụng bất kỳ kết quả kiểm định nào, mỗi nhánh đã được xác định bởi điểm xuất phát chung, ticket và khối dữ liệu huấn luyện. Chạy tuần tự các nhánh giúp tiết kiệm bộ nhớ. Điểm của nhánh chạy trước không được phép làm thay đổi đề xuất của nhánh sau, độ dài thử nghiệm hay số ứng viên $M$.

**Chứng minh Mệnh đề 1.** Xét có điều kiện trên các nhánh đã huấn luyện tiếp, số ứng viên $M$ và kích thước tập kiểm định. Với mỗi ứng viên thuộc giả thuyết không, tức có lợi ích kỳ vọng không dương, ta có $d_b\in[-1,1]$ và $\mathbb E d_b\le0$. Mỗi thừa số $1+\beta d_b$ đều không âm. Theo giả định độc lập giữa các cụm ảnh, khi $M>0$ ta có

$$
\mathbb E E=\tfrac14\sum_\beta\prod_b(1+\beta\mathbb E d_b)\le1, \qquad \Pr(E\ge M/0.05)\le 0.05/M \tag{28}
$$

Cộng cận trên này trên tất cả ứng viên thuộc giả thuyết không, ta được kết quả cần chứng minh. Điều kiện về mức cải thiện tối thiểu và quy tắc xử lý trường hợp hòa chỉ thu hẹp tập ứng viên đủ điều kiện. Khi $M=0$, bộ mã hóa được giữ cố định. $\square$

Kết quả này áp dụng cho một lần ra quyết định trên một tập ảnh mới. Phạm vi bảo đảm không bao gồm các biến thể ảnh có tương quan, việc kiểm tra lặp lại trên cùng một tập ảnh, kết luận đồng thời cho toàn bộ chuỗi tác vụ hay hiệu năng sau khi huấn luyện thêm. Trong số các ticket đạt yêu cầu có mức cải thiện cách mức lớn nhất quan sát được không quá $0.005$, chúng tôi chọn ticket làm nhỏ nhất $\sum_{i\in V} c_i C_i$. Nếu vẫn hòa, chúng tôi ưu tiên mức cải thiện trung bình cao hơn, sau đó mới xét thứ tự đề xuất. Ngưỡng chênh lệch quan sát được $0.005$ không cho ta cận tin cậy đối với mức hiệu ứng này.

Áp dụng bất đẳng thức giữa trung bình cộng và trung bình nhân với $\bar d=n^{-1}\sum_b d_b$, ta có

$$
E\le\tfrac14\sum_{\beta\in\{1/4,1/2,3/4,1\}}(1+\beta\bar d)^n. \tag{29}
$$

Với hai ứng viên, ngưỡng kiểm định là $40$. Đặt vế phải của (29) bằng ngưỡng này và giải theo $\bar d$, ta thấy mức cải thiện trung bình tối thiểu cần đạt xấp xỉ 15,796, 3,749 và 0,925 điểm phần trăm, lần lượt ứng với $n=32,128,512$ ảnh. Nếu mức cải thiện chỉ tập trung vào một vài ảnh, ngưỡng cần đạt có thể cao hơn. Các giá trị trên là điều kiện cần trong trường hợp thuận lợi nhất khi điểm số bị chặn. Chúng không cho biết xác suất phát hiện một hiệu ứng có độ lớn cho trước.
