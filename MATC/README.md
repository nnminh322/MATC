# MATC: Modality-Aware Ticket Calibration for Continual VLM Reasoning

<a id="v8a"></a>
## V8-A · Full Text và MATC trên Vision

### Benchmark trên hai RTX 6000 Pro 96 GiB, máy chủ 31 GiB RAM

Chạy khi cả hai GPU đã được cấp cho job. Script dùng môi trường `/data/matc/.venv-vllm`, cache `/data/matc/hf_cache` và dữ liệu `/data/matc/data`. Nếu thiếu dữ liệu, script tải và lập chỉ mục với một worker. Có thể đổi thư mục gốc qua `MATC_ROOT`.

```bash
cd /root/vlegalbenchV2/draft/matc-v7/MATC && git pull --ff-only origin main && CUDA_VISIBLE_DEVICES=0,1 bash scripts/mrcl_v8a.sh bench
```

Script kiểm tra hai GPU qua `nvidia-smi` trước khi tạo job. Nếu có tiến trình compute hoặc một card đang dùng hơn 1 GiB, script dừng ngay. Sau khi khởi tạo CUDA, trainer kiểm tra lần nữa với ngưỡng 3 GiB để tính cả CUDA context. Script không can thiệp vào job khác và không giữ chỗ GPU.

Lệnh chỉ benchmark **Navigation** vì task này từng làm máy hết RAM. Có thể đặt `TASK=MedBookVQA` để đo riêng task đầu. Mỗi lần chạy tạo thư mục mới `/data/matc/runs/v8a-bench-*/`. Benchmark không đọc checkpoint V7, không dùng tập test và không khởi chạy main.

- Script chạy bốn bước Text trên model tạm, calibration 64 ảnh, ba nhánh thử mỗi nhánh bốn bước, gate 32 ảnh × 4 lượt, bốn bước sau gate và cập nhật history trên tám ảnh. Tổng cộng 20 bước optimizer thực, trong đó 12 bước nằm trên quỹ đạo được chọn. Nếu thiếu đề xuất, benchmark thêm mask đo tải và ghi tên vào `synthetic_trials`. Main không thêm mask.
- Đọc `report.json` khi `complete=true`. `fit_step_s` gồm rollout, tính log-prob cũ và cập nhật sau gate. `timings_s` tách thời gian calibration, từng nhánh, gate và I/O. `memory` có số liệu từng GPU, RAM khả dụng thấp nhất và mức swap cao nhất toàn máy khi đọc được NVML và /proc. Xem thêm `benchmark.log`, `events.jsonl` và `gpu-rank*.jsonl` nếu tiến trình dừng sớm.
- Để so với lần đo trước, đọc `fit_rollout_step_s` (cũ 58,68 giây), `fit_step_s` (114,52 giây) và `io_exposed_s` (703,84 giây). Chỉ số I/O gồm chuẩn bị, chờ ghi và khôi phục khi trainer phải dừng. Xem cả thời gian toàn lượt vì ghi nền có thể cạnh tranh tài nguyên với rollout. Lần đo cũ có một GPU chỉ trống 52 GiB, nên chênh lệch giữa hai lần cũng có thể đến từ tải ngoài.
- Trong từng phần tử `memory`, `rollouts.fit` ghi thời gian vLLM, số lượt gửi, số token và số lần vLLM phải tạm dừng xử lý yêu cầu nếu đọc được bộ đếm `preemptions`. `writes` ghi thời gian ghi thực tế cùng số byte lưu trên GPU và ổ đĩa. Thời gian ghi đã chồng lấp với tính toán nên không cộng lại vào tổng.
- `fit_only_steps_24h_at_task_rate` và `fit_only_hours_at_task_rate` ngoại suy riêng pha fit theo task đang đo. Chúng chưa tính gate, evaluation, checkpoint hoặc khác biệt giữa các task. Muốn chạy hết 2.700 bước trong 24 giờ, tổng thời gian chia cho 2.700 phải dưới 32 giây mỗi bước.
- Đối chiếu HF/vLLM trước và sau lượt chạy. Trong `events.jsonl`, `text_norms` và `vision_norms` đo gradient trước clipping. Mức Vision bằng 0 là dự kiến ở nhánh Text. Kết quả gate thu nhỏ chỉ phục vụ đo tải. Một task không đủ để suy ra độ chính xác hay thời gian toàn bộ MRCL.

### Bộ nhớ và dung lượng tạm

Mỗi GPU giữ một policy BF16, một worker vLLM và một nửa master weights cùng hai moment FP32 của Text. Mặc định KV 14 GiB, tối đa 96 chuỗi đồng thời, micro-batch tối đa 4 và ngân sách 4.096 vị trí có padding. Có thể điều chỉnh bằng `KV_GIB`, `GEN_BATCH`, `MICRO_BATCH`, `MICRO_TOKENS`. Trần sinh vẫn là 2.048 token. Không tạo LLM tham chiếu hoặc Fisher Text.

Một block fit đầy đủ gồm 64 prompt mỗi GPU gửi trong một lượt vLLM. Với gate, test và history, mỗi lượt nhận tối đa 128 prompt qua hai buffer tuần tự. Mỗi yêu cầu vẫn có seed riêng và giữ nguyên thứ tự các câu trả lời trong nhóm. Thay đổi cách lập lịch GPU có thể làm thay đổi token được lấy mẫu. Các bài chạy đã dùng cấu hình cũ cần đặt lại `KV_GIB=8 GEN_BATCH=48` nếu muốn khớp hai tham số này khi resume.

Các nhánh chạy lần lượt. Mỗi GPU có thể giữ thêm tối đa 4 GiB trạng thái AdamW của warm-up tùy bộ nhớ khả dụng. Các tensor còn lại được ghi trên ổ cục bộ trong khi sinh block thử và tính log-prob cũ. Khi chấm nhánh Text, script giữ master của nhánh trên GPU và ghi hai moment xuống đĩa. Việc ghi phải hoàn tất trước khi sửa hoặc khôi phục optimizer. Bản sao giữ nguyên độ chính xác FP32 và được giải phóng sau lần khôi phục cuối. Script kiểm tra dung lượng trống theo số tham số Text thực tế, khoảng **77 GiB** cho 4B gồm 2 GiB dự phòng. Nên có ít nhất **90 GiB trống** khi đã tải đủ model và dữ liệu để main còn chỗ cho checkpoint. Các rank đọc lại từng tensor qua mmap. Thư mục `trials-r*` tự dọn khi thoát bình thường. Nếu máy bị SIGKILL, kiểm tra dung lượng và các thư mục tạm của job đã dừng trước khi chạy tiếp.

### Cấu hình main và phạm vi đối chiếu với CPO

V8-A mở toàn bộ language model, embedding và `lm_head` từ đầu. Merger và DeepStack đóng băng. Chỉ các kênh MLP của ViT được gate chọn mới có quyền cập nhật. Hạn mức Vision giữ như V7, bằng 0,5% tổng số tham số MLP đủ điều kiện của hai nhánh. Lịch sử Fisher và độ nhạy đặc trưng chỉ được tính cho Vision.

- Dùng [cấu hình GSPO 4B của CPO](https://github.com/MaolinLuo/CPO/blob/3f1b69fe3dc1610b29c4413cca39813384a07f9c/scripts/GSPO-CL-4B/gspo.sh) và cách tính [loss của TRL 0.27](https://github.com/huggingface/trl/blob/v0.27.0/trl/trainer/grpo_trainer.py). Mỗi bước gồm 32 prompt × 8 câu trả lời trên cả hai GPU. Reward MRCL gồm accuracy và length reward, chuẩn hóa trong nhóm. Nhiệt độ 0,8, tỷ lệ xác suất theo chuỗi, clip [0,9997, 1,0004], trung bình theo câu, KL bằng 0. AdamW với LR đỉnh 5e-6, warm-up 10%, cosine, weight decay 0,1 và clip norm toàn cục 1.
- Một block sinh tối đa 128 prompt. Tính advantage trước khi trộn và chia thành bốn lát rời nhau. Mỗi câu được dùng một lần trong mỗi nhánh. Các lát sau dùng log-prob của policy lúc sinh. Block ngắn lại ở ranh giới các pha. Ba nhánh thử dùng chung block sinh từ checkpoint warm-up, cùng optimizer ban đầu và lịch LR. Khi chọn xong, giữ cả trọng số và moment của nhánh thắng.
- Trước gate, giữ riêng theo ảnh 128 mẫu calibration Vision và tối đa 512 mẫu gate. Sau 15% số bước học Text, MATC đề xuất Gain và Vis. Mỗi đề xuất phải vượt Text trên gate ghép cặp. Sau khi khóa lựa chọn, đưa tất cả câu hợp lệ của task hiện tại trở lại tập train, kể cả câu cùng ảnh. Vẫn loại ảnh test và ảnh trùng task trước.
- Đây là phép đối chiếu **cùng mục tiêu RL nền**. V8-A dùng MATC cho Vision, không thêm [hạng phạt theo mask riêng của CPO](https://github.com/MaolinLuo/CPO/blob/3f1b69fe3dc1610b29c4413cca39813384a07f9c/src/trainer/grpo_trainer_cl.py). Phạm vi tham số, cách chia dữ liệu, backend và chi phí thử nhánh khác CPO. Không coi các kết quả công bố là thí nghiệm ghép cặp.

Khi quyết định chạy main, đổi `bench` thành `train`. Lịch mặc định là 300 bước MedBookVQA và 600 bước mỗi task còn lại, tổng 2.700 bước giữ lại. Đánh giá toàn bộ test của các task đã gặp sau mỗi task. Xem `live.md` trong `/data/matc/runs/v8a-4b-s42/` và `table.md` sau khi hoàn tất. Script tự nối từ `last.pt` của **task đã hoàn thành** trong cùng cấu hình V8-A. Nếu bị ngắt giữa task, chạy lại task đó từ đầu. Chọn `V8_OUT` mới để mở run khác.

<a id="kernel-bench"></a>
## Đo riêng gradient thưa, checkpointing và padding trên hai GPU

Từ server đã cài vLLM và có dữ liệu, chạy trong tmux.

```bash
cd /root/vlegalbenchV2/draft/matc-v7/MATC && git pull --ff-only origin main && CUDA_VISIBLE_DEVICES=0,1 bash scripts/mrcl_kernel_bench.sh
```

Lệnh chỉ gọi `speed`. Mỗi lần đo có thư mục riêng `/data/matc/runs/fit-kernels-*/` chứa `benchmark.log` và `report.json`. Không tự chạy main, không lưu checkpoint. Mỗi task có một bước khởi động với Adam trên model tạm và mặc định một batch đo. Có thể đặt `TIMED_STEPS=2` để tăng số batch. Dùng Qwen3-VL-4B BF16, 32 prompt × 8 câu, trần 2.048 token, 128 chuỗi đồng thời mỗi GPU, KV 18 GiB và seed riêng từng câu. Không dùng batch sampling trong phép đo này.

Các phương án dùng chung rollout, trọng số, mask thử nghiệm và trạng thái Adam trong mỗi batch. Chỉ bản chuẩn cập nhật model tạm giữa các batch. Script khôi phục trọng số trước khi chuyển task. Không dùng tập test. Đo Navigation trước vì đây là task mà đường tính dùng chung prefix trước đây cho sai lệch Vision lớn nhất.

| Giá trị của `--fit-kernel` | Thay đổi trong bước fit |
|---|---|
| `standard` | Backward gốc, giữ làm đối chứng |
| `sparse` | Chỉ tính gradient trọng số trên hàng hoặc cột MLP Text thuộc ticket. Giữ đầy đủ gradient truyền về Vision |
| `checkpoint` | Giữ activation ở một số block cuối decoder tùy số vị trí đã pad để giảm tính lại. ViT giữ checkpointing gốc |
| `padding` | Xếp microbatch theo cả độ dài prompt và câu trả lời. Không tăng tổng vị trí đã pad hoặc số microbatch so với lịch cũ |
| `sparse-checkpoint`, `sparse-padding`, `checkpoint-padding` | Từng cặp kỹ thuật |
| `combined` | Cả ba kỹ thuật |

Các cấu hình trong bảng đều xử lý toàn bộ chuỗi, không dùng chung KV prefix. Không kết hợp với cờ cũ `--fast-fit`. Script đo riêng `prefix` trên batch đầu của Navigation để chẩn đoán. Kết quả đó không được dùng làm cấu hình train. Calibration, quy tắc chọn ticket, KL, reward, gate và Fisher giữ nguyên.

**Đọc báo cáo.** Chờ `complete=true`. Mỗi cấu hình phải đạt cosine ≥ 0,9999 và sai số L2 tương đối ≤ 1,5% trên gradient và bước AdamW mô phỏng từ moment hiện tại, riêng cho Text và Vision, sau khi cộng gradient hai GPU. Đây là ngưỡng sàng lọc do dự án chọn. Một batch đạt ngưỡng chưa bảo đảm mọi bước sau sẽ tương đương. Trường `rejected` ghi task đầu tiên không đạt hoặc gặp OOM khi backward. Các task sau bỏ qua cấu hình đã trượt. Nếu lần lặp lại bản chuẩn cũng trượt, `reference_stable=false` và chỉ giữ `standard`.

- `records.Navigation[0]` chứa thời gian từng phương án, mức padding, số token, VRAM và bốn phép so khớp. `repeat` là lần lặp lại bản chuẩn.
- `recommended_kernel` chỉ chọn cấu hình mới nếu nhanh hơn ít nhất 2% trên trung bình có trọng số của cả năm task. `profiles` liệt kê các cấu hình đạt, dự toán `projected_hours`, `fits_504` và `steps_15h`. Thời gian đối chứng lấy lần nhanh hơn giữa hai lần chạy chuẩn.
- Dự toán cho **một lần train riêng** chừa 5 phút trước hạn, 5,5 giờ cho các phần ngoài fit, tối đa 40 bước thử thêm và 15% dự phòng thời gian fit. Với tốc độ đồng đều, 504 bước cần khoảng 54,2 giây/bước tính cả rollout. Không tăng số bước bằng cách cắt chuỗi hoặc giảm batch. Nếu dự toán dưới 224 bước thì không dùng lịch ngắn hiện tại để hứa hoàn tất trong 15 giờ.
- Khi đã chốt, dùng `--fit-kernel` với `--short-mrcl --fast-rollout` và số bước đã chọn trong `--short-steps` của launcher `mrcl_rtx.sh train`. Launcher này không có watchdog 15 giờ. Báo cáo đo hiệu năng không phải file `budget.json` của chế độ `turbo`. Cần so sánh điểm số thực tế và ghi rõ ngân sách khi đối chiếu với CPO.

<a id="mrcl-15h"></a>
## MATC 4B với giới hạn 15 giờ trên hai RTX PRO 6000

Mục tiêu là **một hàng MATC seed 42 với ngân sách học rút gọn**. Nếu hoàn tất, hàng cuối có đủ 5 điểm test, MFT, MFN và MTA. Trần 15 giờ giới hạn thời gian chạy. Kết quả có thể chưa đủ khi hết giờ. Không có điểm cuối giả định cho task chưa hoàn thành.

### Tối ưu cả rollout và backward với `turbo`

Trong tmux trên server Linux đã có dữ liệu và vLLM, chạy một lệnh sau khi cập nhật code.

```bash
cd /root/vlegalbenchV2/draft/matc-v7/MATC
git pull --ff-only origin main
CUDA_VISIBLE_DEVICES=0,1 bash scripts/mrcl_15h.sh turbo
```

Đây là run mới. Nếu đang chạy `auto` hoặc lịch cố định, tiếp tục bằng lệnh ban đầu. Mỗi chế độ có thư mục và đồng hồ riêng. Chỉ chạy một chế độ trên cụm hai GPU. Đừng cộng các lần chạy độc lập thành một lần đo 15 giờ.

`turbo` dùng cùng cách kiểm tra gradient và dự trù thời gian của `auto` bên dưới. Phép đo, khởi động lại và huấn luyện nằm trong cùng giới hạn 15 giờ. Lịch được chốt trước khi học. Mục tiêu 504 hoặc 602 bước chỉ đạt được nếu tốc độ đo trên cả năm task cho phép.

- `--fast-rollout` đặt tối đa 128 chuỗi đang chạy trên mỗi GPU, vừa với 16 prompt × 8 câu của một bước fit. Hàng đợi cho gate và test nhận đến 256 prompt một lượt để tránh phải đợi câu cuối của từng cụm 96 prompt. Bộ đệm ảnh GPU chứa tối đa 128 ảnh, phần chờ nằm trong RAM máy chủ. KV giữ BF16, 18 GiB/GPU. Các chuỗi dài có thể khiến vLLM tạm dừng và tính lại một phần. Không có số đo xác nhận 128 luôn nhanh hơn 96. Nếu gặp OOM, script dừng.
- `--batch-sampling` sử dụng một seed CUDA theo bước và rank, lấy mẫu đồng thời trên các chuỗi của bước học độc lập. [Bộ lấy mẫu của vLLM 0.17.1](https://github.com/vllm-project/vllm/blob/v0.17.1/vllm/v1/sample/ops/topk_topp_sampler.py) dùng vòng lặp khi từng request có generator riêng. Các lần thử ứng viên, gate, calibration và history vẫn dùng seed riêng từng câu. Giữ nguyên phân phối, nhiệt độ, EOS, giới hạn 2.048 token, G=8, 32 prompt, KL, reward và policy hiện tại. Cùng seed có thể sinh chuỗi khác khi đổi cách lấy mẫu hoặc thứ tự lập lịch.
- Trên mỗi tập fit, script đo hai cách lấy mẫu với cùng prompt và trọng số ở mức đồng thời 128. Chỉ chọn lấy mẫu theo batch nếu vừa giảm thời gian vừa tăng tổng token/giây theo trọng số lịch. Nếu không đạt, giữ seed riêng từng câu. Phép thử backward dùng chính xác cùng câu cho hai cách tính gradient. Cả hai phép thử dùng ticket mô phỏng, không dùng điểm test. Chỉ có một bước đo sau khởi động cho mỗi task nên sai số có thể lớn.

Theo dõi từ cửa sổ khác.

```bash
R=/data/matc/runs/mrcl-15h-turbo-2gpu
tail -n 10 "$R/console.log"
cat "$R/budget.json"         # sau khi đo đủ 5 task
cat "$R/matc-s42/live.md"   # khi train
cat "$R/table-s42.md"       # khi hoàn tất
```

Trong `budget.json`, xem `short_steps` và `target_margin_minutes`. Số dương là số phút dự kiến còn dư cho từng mốc, số âm là số phút dự kiến thiếu. `seeded_s` và `batched_s` đo toàn bộ rollout và chấm reward, bao gồm chờ GPU còn lại. `seeded_profile` và `batched_profile` cung cấp chi tiết rank 0. Xem cả hai rank trong `console.log`. `worker_s` đã bao gồm đồng bộ trọng số và cache (`sync_cache_s`) cùng thời gian chạy vLLM (`vllm_s`). Các mục còn lại gồm chuẩn bị ảnh và prompt (`visual_prepare_s`), giải mã văn bản (`detokenize_s`) và chấm reward (`score_s`).

Nếu còn 14 giờ 30 phút sau khi đo, chừa 5,5 giờ cho các phần ngoài fit và dự phòng 15% cho fit, ngưỡng gần đúng cho **tổng thời gian mỗi bước** là 51,8 giây với 504 bước và 43,9 giây với 602 bước. Giả định cả năm task có cùng tốc độ, kể cả 40 bước thử thêm. Nếu các bước thử dùng seed riêng chậm hơn, script trừ thêm chi phí này. Đây là ngưỡng cần đạt, chưa có benchmark GPU cho bản tối ưu.

**Đối chiếu CPO.** 504 bước tương đương 129.024 câu học chính, 602 bước tương đương 154.112 câu. Cả hai đều thấp hơn ngân sách 2.700 bước của CPO 4B. Cần ghi rõ ngân sách khi báo cáo. Để kiểm tra đóng góp của MATC, chạy baseline cùng số bước, giữ cùng `--fast-rollout` và chỉ thêm `--batch-sampling`, `--fast-fit` nếu các trường tương ứng trong `budget.json` là true. So sánh cả MFT và MFN cùng MTA để phân biệt khả năng học với giữ kiến thức cũ.

### Chế độ auto với tối đa 96 chuỗi đồng thời

Chạy lệnh sau trong tmux nếu server đã có vLLM và dữ liệu. Đồng hồ tính cả lần đo. Nếu chạy lại, script dùng lịch đã lưu và thời hạn ban đầu.

```bash
cd /root/vlegalbenchV2/draft/matc-v7/MATC
git pull --ff-only origin main
CUDA_VISIBLE_DEVICES=0,1 bash scripts/mrcl_15h.sh auto
```

`auto` đo một bước khởi động và một bước A/B trên tập fit của từng task. Hai cách cập nhật dùng cùng trọng số, cùng 256 câu trả lời và cùng ticket giả lập mở cả hai nhánh. Phép đo dùng bản sao tạm thời, không chuyển checkpoint, gradient hay mẫu sang run chính. Script khởi chạy lại trainer từ backbone gốc. Để tái lập một so sánh continual nghiêm ngặt, khóa cùng lịch cho mọi phương pháp trước khi train và công bố việc đo tốc độ trước trên cả năm tập fit.

- Trong log, `standard_backward_ref_s` và `backward_ref_s` gồm forward tham chiếu, forward policy và backward. `standard_s` và `fast_s` ước tính thời gian cả bước với cùng rollout và chi phí Adam. Thời gian A/B thêm chỉ tính vào đồng hồ 15 giờ.
- `--fast-fit` xử lý ảnh và prompt một lần cho mỗi nhóm 8 câu trên từng model. Gradient từ mọi câu được cộng tại KV và logit dự đoán token đầu, rồi truyền ngược qua prompt, DeepStack và ViT. Prompt dài hơn 1.024 token dùng lại đường tính từng chuỗi. Phần MLP Text giữ nguyên forward và gradient đầu vào, chỉ tính gradient trọng số ở hàng hoặc cột đã chọn. Cách chọn ticket, KL, calibration, Fisher và gate giữ nguyên. BF16 có thể khác do thứ tự cộng.
- Script chỉ chọn cách mới khi nhanh hơn theo trung bình có trọng số và cả hai nhánh ở cả năm task có cosine gradient ≥ 0,995, sai số L2 tương đối ≤ 10% sau khi cộng hai GPU. Nếu thiếu tín hiệu hoặc lệch quá ngưỡng, script chọn cách cũ. Đây là ngưỡng sàng lọc cho một batch mỗi task. Nếu phép đo gặp lỗi thực thi hoặc OOM, script dừng.
- Sau phép đo, script chừa 5,5 giờ cho khởi động lại, calibration, gate, history, đánh giá và I/O. Thời gian fit dự trù thêm 15%, gồm tối đa 8 bước thử thêm mỗi task. Script chọn số nguyên lớn nhất `u` sao cho lịch `[2u, 3u, 3u, 3u, 3u]` vừa ngân sách ước tính. Nếu `u < 16`, script cảnh báo và vẫn thử 224 bước trong thời gian còn lại. Các khoản dự phòng là giả định. Task sau có thể sinh câu dài hơn. Giới hạn 15 giờ có thể ngắt run trước khi có đủ bảng.

Ví dụ nếu còn 14 giờ 30 phút đến mốc dừng mềm sau phép đo, và cả năm task có cùng thời gian mỗi bước, lịch sẽ như bảng dưới. Đây là các kịch bản tính toán, chưa có số đo GPU cho cách mới.

| Giây/bước | Số bước chính | Số câu rollout chính |
|---:|---:|---:|
| 84,9 | 280 | 71.680 |
| 75 | 322 | 82.432 |
| 70 | 350 | 89.600 |
| 65 | 392 | 100.352 |

Xem lịch đã chốt, số đo từng task và tiến trình trong cửa sổ khác.

```bash
R=/data/matc/runs/mrcl-15h-auto-2gpu
tail -n 10 "$R/console.log"
cat "$R/budget.json"           # sau khi đo đủ 5 task
cat "$R/matc-s42/live.md"     # khi train
cat "$R/table-s42.md"         # khi hoàn tất
```

Để chạy baseline cùng ngân sách, dùng lại giá trị `short_steps` của MATC trong `--short-mrcl --short-steps N`, cùng cờ `--fast-fit` nếu `fast_fit` là true. Chỉ dùng cho phương pháp sparse. Ví dụ bên dưới chạy Text-only nếu MATC đã chọn 350 bước và cách tính mới. Lệnh này chạy riêng ngoài đồng hồ của MATC.

```bash
source /data/matc/.venv-vllm/bin/activate
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
HF_HOME=/data/matc/hf_cache DATA_DIR=/data/matc/data CUDA_VISIBLE_DEVICES=0,1 \
GPUS=2 METHODS=text SEEDS=42 OUT=/data/matc/runs/text-350 \
bash scripts/mrcl_rtx.sh train --short-mrcl --short-steps 350 --fast-fit
```

### Lịch cố định 224 bước hoặc tiếp tục run cũ

Trong tmux, chạy từ thư mục chứa `run.py`. Linux cần GNU `timeout` và `flock`. Xem [môi trường vLLM](#mrcl-rtx) nếu cài từ đầu.

```bash
cd /root/vlegalbenchV2/draft/matc-v7/MATC
git pull --ff-only origin main
CUDA_VISIBLE_DEVICES=0,1 bash scripts/mrcl_15h.sh
```

Launcher tự dùng `/data/matc/.venv-vllm/bin/python` nếu có và tìm dữ liệu ở `/data/matc/data`. Đổi thư mục gốc qua `MATC_ROOT` hoặc giữ `DATA_DIR` và `HF_HOME` đã đặt. Script bỏ qua biến `OUT` của run dài. Thư mục riêng mặc định là `/data/matc/runs/mrcl-15h-2gpu`. Chỉ đặt `MATC_SHORT_OUT` khi cần đổi nơi lưu. Để theo dõi từ cửa sổ khác, dùng các lệnh sau.

```bash
R=/data/matc/runs/mrcl-15h-2gpu
tail -n 5 "$R/matc-s42/events.jsonl"
cat "$R/matc-s42/live.md"
# Sau khi hoàn tất
cat "$R/table-s42.md"
```

### Phần được giữ và phần được rút gọn

- Qwen3-VL-4B-Instruct, BF16, 32 prompt × 8 câu mỗi bước trên hai GPU, LR 5e-6, trần 2.048 token cho cả train và test. Giữ cách đề cử, H=4, calibration 128 ảnh mỗi nhánh, gate tối đa 512 ảnh × 4 lượt, history 256 ảnh. Không hạ ngưỡng để ép chọn Vision.
- Với lịch cố định, MedBookVQA 32 bước, Navigation, We-Math2, Puzzle và FinMME 48 bước mỗi task. Tổng cộng 224 bước giữ lại theo lịch, thêm tối đa 40 bước thử ứng viên. CPO 4B dùng 2.700 bước. Mức giảm này có thể làm giảm khả năng học và thay đổi lựa chọn ticket. Ghi rõ ngân sách khi dẫn kết quả. Các số CPO trong bảng chỉ để tham khảo.
- Sau từng task, chấm toàn bộ test của những task đã học theo [lịch đánh giá CPO](https://github.com/MaolinLuo/CPO/blob/3f1b69fe3dc1610b29c4413cca39813384a07f9c/scripts/GRPO-CL-4B/eval.sh). Tổng 18.096 lượt test, trong đó 6.258 ở checkpoint cuối. Các ô trước khi học để trống. MFT, MFN, MTA, Forget và FM vẫn tính được. Không có zero-shot tự chạy hay Learn. Trạng thái sau task cuối bỏ qua cập nhật Fisher vì không còn task tiếp theo.
- Hai GPU chia theo prompt cho calibration, train và gate, chia theo ảnh cho history. Gradient được cộng trước phép biến đổi Adam trong calibration. Fisher cộng bình phương gradient từng câu. Chuyển tensor FP32 của bước Text giả định trong calibration sang RAM, khoảng 10 GiB bổ sung mỗi tiến trình. VRAM trống ở cuối bước fit chưa phản ánh đỉnh sử dụng của tất cả các chặng.

### Ngân sách và dừng

Phép đo một bước MedBookVQA trên hai GPU cho 84,9 giây với độ dài trung bình 742 token/câu. 224 bước chính ở tốc độ đó cần 5,28 giờ. 40 bước thử tốn thêm khoảng 57 phút, chưa tính calibration, gate, history, test, khởi động và lưu dữ liệu. Với tối đa 127.664 câu, để hoàn tất trong 15 giờ ở độ dài trung bình 742 token cần khoảng 1.755 token/giây **tính toàn bộ thời gian**. Tốc độ 2.237 token/giây đo riêng trong một bước fit chưa xác nhận điều kiện này cho cả chuỗi. Không có dự báo chắc chắn từ một task.

Thời hạn nằm ở `deadline.epoch`, tính từ lúc launcher đặt đồng hồ, bao gồm tải dữ liệu, khởi động và khoảng nghỉ. Nếu gián đoạn, chạy lại cùng lệnh trong cửa sổ còn lại. Lưu sau chọn ticket, mỗi 4 bước fit chính, cuối task và từng cụm chấm. Khi ngắt giữa lúc chọn ticket có thể phải chạy lại chặng đó. Khi tiếp tục giữa lúc chấm, runner có thể tính lại history trước khi nạp các điểm đã lưu.

Sau 14 giờ 55 phút, runner yêu cầu dừng ở điểm kiểm tra gần nhất. GNU timeout gửi TERM ở phút 58 và có thể gửi KILL sau 60 giây nữa. Nếu hết giờ, xem `live.md`, `results.json` và `eval-progress.json` của task đang chấm. Chỉ launcher `mrcl_15h.sh` đặt giới hạn thời gian, cờ Python `--short-mrcl` chỉ thiết lập ngân sách và lịch đánh giá.

<a id="rtx96"></a>
## Một dòng MATC trên 2 × RTX PRO 6000 96 GB

Dùng preset `--rtx96` khi ưu tiên có đủ 5 điểm cuối và MFT, MFN, MTA sớm. Chạy đủ 5 task, chấm 6.258 câu tại mỗi mốc T0–T5. Ngân sách học **1.900 bước** thấp hơn 2.700 bước trong bảng 4B của CPO. Ghi rõ khác biệt này khi báo cáo. Dùng cùng preset cho mọi hàng so sánh trực tiếp. Chưa có kết quả xác nhận tốc độ, VRAM hay độ chính xác của cấu hình này trên GPU thật.

Cài [môi trường vLLM](#mrcl-rtx) trước. Từ thư mục có `run.py`, lệnh sau chạy riêng MATC seed 42 và tự tiếp tục từ checkpoint cùng cấu hình nếu chạy lại.

```bash
git pull --ff-only origin main
source .venv-vllm/bin/activate
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
CUDA_VISIBLE_DEVICES=0,1 GPUS=2 METHODS=matc SEEDS=42 bash scripts/mrcl_rtx.sh train --rtx96
```

Sau khi xong, xem `runs/mrcl-rtx96-2gpu/table-s42.md`. Dòng cuối của bảng tham khảo là MATC (ours, 1900 steps). Các số công bố từ [Table 2](https://github.com/MaolinLuo/CPO/blob/3f1b69fe3dc1610b29c4413cca39813384a07f9c/assets/qwen3-vl-4b-mrcl.png) chỉ để đối chiếu. Bảng WIN/LOSS dành riêng cho các phương pháp tự chạy cùng giao thức. Đặt `DATA_DIR` nếu cần trỏ về index cũ. Đặt `OUT` riêng khi đổi cấu hình.

| Thành phần | Cấu hình đề xuất | Lý do |
|---|---|---|
| Backbone, train | Qwen3-VL-4B-Instruct BF16, LR 5e-6 cố định, 32 prompt × 8, nhiệt độ 0,8, tối đa 2.048 token | Giữ số mẫu để ước lượng advantage và độ dài suy luận. Giữ objective, KL, ticket và gate của MATC |
| Bước học | 300 MedBookVQA, 400 mỗi task còn lại | Mượn lịch bước của [GSPO 8B trong repo CPO](https://github.com/MaolinLuo/CPO/blob/3f1b69fe3dc1610b29c4413cca39813384a07f9c/scripts/GSPO-CL-8B/gspo.sh). [4B gốc](https://github.com/MaolinLuo/CPO/blob/3f1b69fe3dc1610b29c4413cca39813384a07f9c/scripts/GSPO-CL-4B/gspo.sh) dùng 300/600. Bớt 204.800 rollout fit, có rủi ro giảm khả năng học task mới |
| vLLM trên mỗi GPU | 96 chuỗi đồng thời, 18 GiB KV, nhóm tối đa 96 prompt riêng biệt | Mỗi GPU nhận 16 prompt × 8 rollout khi fit. KV BF16 xấp xỉ 144 KiB/token (36 tầng × 8 KV head × 128 × 2 × 2 byte), nên 18 GiB chứa khoảng 131.072 token trước khi tính block và chia sẻ prefix. Không đảm bảo 96 câu chạm trần cùng lúc |
| Backward | Tối đa 8 câu, khoảng 8.192 vị trí gồm cả padding cho mỗi microbatch | Giữ mẫu dài nguyên vẹn và giảm số câu xử lý đồng thời khi cần |
| Gate | Chia ảnh cho hai GPU, giữ 4 lần sinh/ảnh, ghép lại theo thứ tự ban đầu | Mỗi ảnh chỉ chấm trên một GPU cho mỗi nhánh. Dùng seed ghép cặp giữa các nhánh. Một số phép đo khác như Fisher vẫn tính lặp |
| Test | Greedy, repetition penalty 1,05 theo [inference gốc](https://github.com/MaolinLuo/CPO/blob/3f1b69fe3dc1610b29c4413cca39813384a07f9c/src/eval/inference.py#L214-L217) | Chỉ thay ở test. Train và gate giữ 1,0. Khi tiếp tục các run full cũ dùng `--eval-repetition-penalty 1.0` |

Để đo trước khi chạy dài, thay `train` bằng `speed` và giữ `--rtx96`. Lệnh này chỉ dùng để đo. Có thể theo dõi trực tiếp trong lúc train mà không chạy speed.

```bash
R=runs/mrcl-rtx96-2gpu/matc-s42
tail -f "$R"/gpu-rank*.jsonl
# Trong terminal khác
tail -f "$R/events.jsonl"
```

Các file theo rank lấy mẫu NVML khoảng mỗi giây nếu driver hỗ trợ. `gpu_busy_pct` đo tỷ lệ thời gian GPU có kernel chạy, `memory_io_busy_pct` đo tỷ lệ thời gian bộ nhớ đang đọc/ghi, `used_gib` đo VRAM toàn thiết bị gồm cả vLLM và tiến trình khác. Đánh giá mức tăng tốc bằng giây/bước và token/giây ở độ dài tương đương. Đỉnh VRAM lấy mẫu có thể bỏ sót xung ngắn. Khi vLLM gặp preemption liên tục, xem lại KV và số chuỗi đồng thời. Nếu thiếu bộ nhớ lúc backward, giảm `--micro-tokens` với một thư mục run mới, giữ nguyên trần sinh.

Trần chi phí một seed là 576.428 câu nếu có cả hai ứng viên trên mọi task, so với 781.228 câu trước đây. Ở trung bình 512 token/câu, cần khoảng 3.416 token/giây hiệu dụng toàn cụm để xong trong 24 giờ. Đây là điều kiện về tốc độ, không phải dự báo. Xem `effective_tok_s` sau checkpoint để có số đo gồm cả thời gian ngoài fit.

<a id="mrcl-rtx"></a>
## MRCL full trên 1–2 RTX PRO 6000 96 GB

**Đo trước khi đặt lịch dài.** Backend vLLM là tùy chọn thử nghiệm cho Qwen3-VL-4B-Instruct, Linux và một máy có 1–2 GPU. Các kiểm thử CPU dùng Qwen3-VL thu nhỏ. Chưa có số đo CUDA IPC, mức dùng VRAM hay tốc độ thực trên RTX PRO 6000. HF vẫn là mặc định của `run.py train`.

### 1. Môi trường riêng cho vLLM

Chạy từ thư mục có `run.py`. Dùng Python 3.11 và driver NVIDIA tương thích wheel CUDA của vLLM 0.17.1. Giữ môi trường cũ để chạy chẩn đoán 3B. Cần cho phép hai tiến trình của cùng người dùng chia sẻ CUDA IPC trên từng GPU.

```bash
git pull --ff-only origin main
python3.11 -m venv .venv-vllm
source .venv-vllm/bin/activate
python -m pip install -U pip
python -m pip install -r requirements-vllm.txt
python -m pip check
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
nvidia-smi
python -c 'import torch, vllm; print(torch.__version__, vllm.__version__, torch.cuda.device_count()); assert torch.cuda.is_bf16_supported()'
```

### 2. Đo cả bước học

Chạy lệnh tương ứng với máy. Để đo mức tăng tốc của GPU thứ hai, chạy cả hai lần lượt khi máy rảnh. Script tải phần dữ liệu còn thiếu. Có thể đặt `DATA_DIR=/data/matc/data` nếu thư mục hiện tại không chứa index cũ.

```bash
CUDA_VISIBLE_DEVICES=0 GPUS=1 bash scripts/mrcl_rtx.sh speed 2>&1 | tee speed-1.log
CUDA_VISIBLE_DEVICES=0,1 GPUS=2 bash scripts/mrcl_rtx.sh speed 2>&1 | tee speed-2.log
```

Mặc định đo từng task MRCL bằng 1 bước làm nóng và 2 bước có tính giờ. Dùng `speed --speed-tasks MedBookVQA --timed-steps 1` để kiểm tra nhanh đường chạy. Tăng lên `--timed-steps 5` để giảm nhiễu. Lệnh đo dùng các prompt trong fit, mở các kênh đại diện cả Vision và Text theo ngân sách, thực hiện rollout, chấm, forward reference, backward và Adam thật. Mỗi task bắt đầu lại từ model gốc. Không ghi ticket, không sửa run cũ, không tạo điểm benchmark.

| Trường log | Cách đọc |
|---|---|
| `rollout_reward_s` | Thời gian sinh và chấm, gồm đồng bộ trọng số, mã hoá ảnh và thời gian chờ rank chậm |
| `backward_ref_s` | Forward của reference, forward và backward của policy |
| `optimizer_s` | Đồng bộ gradient và cập nhật Adam |
| `total_s`, `mean_tokens`, `fit_tok_s` | Thời gian bước, độ dài trung bình và thông lượng toàn cụm. Không cộng số token/s của hai rank |
| `trainer_peak_gib`, `device_used_end_gib` | Đỉnh cấp phát của trainer và tổng bộ nhớ GPU đang dùng ở cuối bước. Theo dõi thêm `nvidia-smi` để quan sát worker |
| `Fit-only projection` | Tổng 300 × thời gian bước MedBookVQA và 600 × thời gian bước từng task còn lại. Chỉ in khi đã đo cả năm task |

Ước lượng này chưa tính calibration, trial bổ sung, gate, Fisher, 6 lượt test, I/O và khởi động. Câu trả lời có thể dài hơn sau khi học. Để đủ 48 giờ cho 2.700 bước, trung bình phải dưới 64 giây/bước và còn phải dành thời gian cho phần ngoài fit. Sau task đầu, xem `effective_tok_s` trong `events.jsonl` để tính cả phần ngoài fit. Thử nghiệm tốc độ không đảm bảo mọi chặng hiệu chuẩn đều vừa VRAM.

### 3. Chạy bảng so sánh

Ví dụ chạy MATC trước rồi thêm hai đối chứng quan trọng nhất, giữ cùng thư mục và tùy chọn. Muốn chạy một GPU thì đổi thành `CUDA_VISIBLE_DEVICES=0 GPUS=1` cho toàn bộ các hàng.

```bash
CUDA_VISIBLE_DEVICES=0,1 GPUS=2 METHODS=matc bash scripts/mrcl_rtx.sh train
CUDA_VISIBLE_DEVICES=0,1 GPUS=2 METHODS="matc text raw2" bash scripts/mrcl_rtx.sh train
cat runs/mrcl-vllm-2gpu/table-s42.md
```

Để chạy cả sáu hàng tuần tự và tiếp tục các hàng đã có, dùng lệnh sau. Kiểm tra RAM và SSD cho dense ở [phần tài nguyên](#mrcl-full) trước khi chạy. Dense có FP32 master và Adam riêng trên CPU **mỗi rank**. Với hai GPU, chỉ riêng hai tiến trình dense có thể cần 192–256 GiB RAM hệ thống.

```bash
CUDA_VISIBLE_DEVICES=0,1 GPUS=2 SEEDS=42 bash scripts/mrcl_rtx.sh train
```

Nếu thiếu VRAM, thử `speed --gen-batch 32 --micro-batch 2 --kv-gib 8`, rồi thêm cùng bộ cờ vào `train`. Nếu lỗi CUDA Graph, thử thêm `--eager`. Chọn `OUT=runs/mrcl-vllm-2gpu-b32` mới khi thay cấu hình. Nếu CUDA IPC hoặc vLLM không hoạt động, vẫn có thể dùng HF với gom độ dài và backward theo nhóm.

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 run.py speed --download --bucket --gen-batch 16 --micro-batch 4 --speed-tasks MedBookVQA Navigation We-Math2 Puzzle FinMME
CUDA_VISIBLE_DEVICES=0,1 GPUS=2 OUT=runs/mrcl-hf-2gpu METHODS="matc text raw2" bash scripts/mrcl_full.sh --bucket --gen-batch 16 --micro-batch 4
```

### 4. Giao thức và giới hạn

- Mỗi GPU chạy một trainer và một worker vLLM. Hai GPU chia theo prompt, mỗi GPU nhận 16 prompt × 8 rollout mỗi bước fit. Không dành riêng GPU thứ hai cho inference. Một số việc như calibration và Fisher vẫn chạy lặp trên các GPU.
- `--gen-batch 64` là số chuỗi tối đa chạy đồng thời trên mỗi worker, `--kv-gib 12` là dung lượng KV mỗi GPU. Tám câu cùng prompt dùng chung đầu vào ảnh và các request được xếp lịch liên tục. ViT và merger hiện tại của trainer tạo đặc trưng ảnh gồm cả DeepStack. Trước mỗi lần gọi sinh, worker nạp lại các trọng số decoder qua CUDA IPC và xoá cache KV, encoder. Trainer chờ sinh xong mới cập nhật. Không dùng policy trễ một bước.
- `--micro-batch 4` và `--bucket` gom các chuỗi có độ dài gần nhau sau khi tính advantage, giữ đúng chỉ số gốc của từng câu, trọng số thị giác và mẫu số token toàn cục. Phép tính log-probability dùng FP32 theo từng đoạn 256 vị trí. **256 ở đây chỉ là kích thước xử lý nội bộ. Trần sinh vẫn là 2.048 token.**
- Chương trình đối chiếu ID prompt, số câu và điều kiện dừng. Khi khởi động, chương trình so token greedy với logits HF trên 3 prompt fit, dừng nếu chênh trên 1 logit. `speed` kiểm tra thêm sau bước làm nóng. Đây là kiểm tra lỗi lớn. Khác biệt kernel, thứ tự cộng gradient và RNG có thể làm thay đổi rollout, ticket và kết quả dù cùng seed. Không trộn backend, số GPU hay tham số thực thi khác nhau trong một bảng.
- Giữ nguyên MATC, ngân sách 32 × 8, 300/600 bước, LR 5e-6, sampling, dữ liệu, prompt, reward và test của profile full. Các khác biệt với CPO về optimizer, lịch LR, KL và tái sử dụng rollout vẫn tồn tại. Xem [giao thức đầy đủ](#mrcl-full). So sánh trực tiếp giữa các hàng tự chạy. Số paper chỉ để tham khảo.

<a id="mrcl-replay"></a>
## MRCL · chẩn đoán checkpoint đã có

Các lệnh dùng thư mục chứa `run.py`, môi trường Python 3.11/3.12 và các gói trong `requirements-v7.txt`. Cài mới theo [hướng dẫn chạy](../guide/run_guide.md). Khi nâng cấp bản cũ, cài lại requirements để có math-verify 0.8.0 và PyYAML.

```bash
git pull --ff-only origin main
source .venv-v7/bin/activate
python -m pip install -r requirements-v7.txt
RUN=/data/matc/runs/mrcl-3b-matc-fast-s42
python run.py table "$RUN"
ls "$RUN"/ticket-*.pt
```

`table` chỉ cần config.json và results.json. Để dựng T4 cần model gốc đúng revision cùng ticket-01.pt đến ticket-04.pt. Mỗi ticket lưu giá trị tuyệt đối của các lát tham số đã chọn. Chỉ mở ticket cuối sẽ thiếu cập nhật của các task trước. `last.pt` lưu lịch sử và kết quả, không thay được chuỗi ticket. Thêm `--data-dir /path/to/data` nếu đã chuyển thư mục dữ liệu, hoặc `--model-path /path/to/original-model` nếu dùng bản offline đúng revision.

### A. Tách độ dài, cú pháp và ảnh, không huấn luyện

```bash
python run.py audit "$RUN" --caps 256 1024 --modes original shuffle short
cat "$RUN-audit/audit.md"
```

Lượt này chấm T0 đến T5 trên cùng 128 câu mỗi task của run cũ. Mặc định ghi ở thư mục bên cạnh run gốc. Có thể chạy riêng các mốc sau khi học Navigation, We-Math2, Puzzle và FinMME để phân tích pha giảm và hồi phục.

```bash
python run.py audit "$RUN" --after 2 3 4 5 --tasks MedBookVQA We-Math2 Puzzle \
  --caps 256 1024 --modes original shuffle short --out runs/s42-recovery
python run.py audit "$RUN" --after 0 5 --caps 2048 --modes mrcl mrcl-shuffle \
  --out runs/s42-native
```

- `original` dùng prompt, cách giải mã và verifier của run nguồn. Xem cột Δ log ở đúng trần gốc trước khi diễn giải. Giữ `--gen-batch` như cũ nếu muốn tái lập luồng lấy mẫu. `short` yêu cầu chỉ xuất đáp án trong hộp. Đây là một thay đổi prompt có chủ đích.
- `shuffle` hoán vị các ID ảnh khác nhau trong cùng lưới token sau tiền xử lý, giữ nguyên câu hỏi. Real − shuffle tính trên chính các câu ghép được. Cột N cho biết độ phủ. Nhóm chỉ có một ảnh khác biệt không được tính. Nếu N thấp, tăng `--limit`. Lệnh `--limit 4000` bao phủ toàn bộ test MRCL hiện tại.
- `mrcl` và `mrcl-shuffle` dùng template MRCL và greedy. Hai cột Strict và MRCL chấm cùng câu sinh bằng hai verifier, do đó tách được tác động của bộ chấm. So sánh trực tiếp original với mrcl còn thay cả prompt, xử lý ảnh và cách sinh. Box là tỷ lệ trích được đáp án. Strict given box chỉ xét các câu trích được. Mẫu số có thể thay đổi giữa hai checkpoint.
- `audit.json` tổng hợp, mỗi file `T*-*.json` lưu câu sinh, ảnh đã dùng, điểm, độ dài và cờ cắt. Dữ liệu này có đáp án test, chỉ dùng đánh giá. Chạy lại cùng lệnh sẽ dùng các ô đã ghi xong. Đổi cấu hình thì chọn `--out` mới. Thay đổi trần lúc đánh giá không đảo ngược tác động của trần lúc train.

### B. Đo giá trị của ứng viên Vision ở nhiều thời điểm

```bash
python run.py branch "$RUN" --task Puzzle --horizons 4 8 16 32
cat "$RUN-branch-4/branches.md"
for t in MedBookVQA Navigation We-Math2 FinMME; do
  python run.py branch "$RUN" --task "$t" --horizons 4 8 16 32 || break
done
```

Mỗi lần chỉ chạy lại **một task**. Code dựng checkpoint ngay trước task, tính lại thống kê nhạy cảm từ các pool fit được phép dùng tại từng mốc trước đó và lấy đúng chỉ số ticket Text đã lưu. Trọng số cuối task đang khảo sát không được nạp vào mốc đầu. Không có dữ liệu cũ trong gradient của task mới. Cần giữ train index cũ để dựng lại lịch sử. Đây là phép đo offline. Run nhiều GPU khi dựng lại bằng một GPU có thể khác RNG.

Với fast seed 42, chạy lại 10 bước Text. Tại cùng checkpoint, khóa các nhánh trước khi chấm và học tiếp đến H = 4, 8, 16, 32 và 54 (bước 64 toàn task). Các nhánh đều tiếp tục từ optimizer của chính mình, mỗi nhánh được khởi tạo từ cùng trọng số sau Text. Mỗi mốc đánh giá trên cùng test cũ và mới. Những kết quả này không được đưa vào gate hoặc cập nhật run nguồn. Thời gian phụ thuộc số nhánh và số task cũ. Đây là phép đo cần huấn luyện thêm vì run cũ không lưu trọng số ứng viên bị loại.

| Nhánh | Điều được kiểm tra |
|---|---|
| text | Tiếp tục cùng ticket Text |
| gain | Mở thêm Vision theo raw Gain |
| vis | Mở thêm Vision theo token nhạy với ảnh |
| gain2 | Thử thêm một ticket raw trên lần sinh độc lập, cùng prompt calibration |
| answer | Chỉ bỏ thưởng phụ khỏi advantage khi chấm gradient có trọng số. Bước Adam đề xuất và loss huấn luyện vẫn giữ nguyên |

`--arms text gain vis` thu hẹp số nhánh. `--limit 64` giảm số prompt test. Các thay đổi này cần `--out` mới. `proposals.json` ghi mask, nhóm không được đề cử, số liệu trước và sau Text trên cùng ảnh và quyết định gate gốc. Các ứng viên trùng nhau hoặc không có tín hiệu có thể bị bỏ qua. `branches.md` ghi Learn, Forget, chênh lệch so với Text tại cùng H và tỷ lệ trọng số Vision thực đổi sau ép BF16. `branches.json` còn có điểm từng task và độ trôi biểu diễn. Forget dương là mất điểm cũ. Task đầu không có Forget. Không chọn H bằng test rồi báo lại trên cùng tập. Chạy branch lại sẽ tính lại toàn bộ các nhánh của task đó.

<a id="mrcl-full"></a>
## MRCL · bảng đầy đủ

### Một lệnh cho từng nhu cầu

```bash
# Dự toán trên CPU
python run.py plan --benchmark mrcl --profile full --backbone q3-4b

# Một hàng MATC đầy đủ trên một GPU
METHODS=matc GPUS=1 bash scripts/mrcl_full.sh

# Bảng đủ 6 hàng, chạy tiếp nếu đã có hàng MATC cùng cấu hình
GPUS=1 SEEDS=42 bash scripts/mrcl_full.sh

# Hoặc dùng 8 GPU cùng một máy cho mỗi hàng, ba seed ghép cặp
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 GPUS=8 SEEDS="42 43 44" \
  OUT=runs/mrcl-8gpu bash scripts/mrcl_full.sh
```

Script dùng Bash, chạy từng phương pháp lần lượt. `GPUS` là số tiến trình trong một máy. Nếu chọn nhiều GPU, bỏ giới hạn `CUDA_VISIBLE_DEVICES=0` của ví dụ cài đặt hoặc chỉ rõ danh sách như trên. Batch toàn cục phải chia hết cho số GPU. Các replica dùng torchrun/NCCL, chia theo prompt để toàn bộ G câu cùng prompt ở cùng rank. Loss chia cho tổng số token hợp lệ toàn cục rồi cộng gradient. Mỗi GPU chứa một bản policy phía trainer. Calibration và phần lớn phép đo lịch sử vẫn lặp trên các replica. Chỉ rank 0 ghi checkpoint. Không có ZeRO-3.

Mặc định `OUT=runs/mrcl-full-q3-4b`, `DATA_DIR=data`, `BACKBONE=q3-4b`, `SEEDS=42`. Có thể đổi sang `BACKBONE=q3-8b` với ngân sách bộ nhớ lớn hơn. Dùng `METHODS="matc text raw2"` để chạy ba hàng trọng tâm trước. Khi gọi lại, danh sách phải chứa cả các hàng muốn so. Dùng thư mục mới nếu đổi hyperparameter hoặc số GPU. Script có thể tiếp tục train từ progress.pt mỗi 32 bước và từ ranh giới task. Cấu hình thay đổi sẽ bị kiểm tra. Khi đã xong toàn bộ, chỉ cần lệnh bảng trên CPU.

```bash
ROOT=runs/mrcl-full-q3-4b
cat "$ROOT/matc-s42/live.md"
tail -f "$ROOT/matc-s42/events.jsonl"
# Ctrl+C dừng tail, không dừng tiến trình train trong tmux
python run.py table "$ROOT"/{matc,text,recal,raw2,answer,dense}-s42 --out "$ROOT/table.md"
```

`table-s42.md` cập nhật sau từng phương pháp. `table.md` cập nhật sau từng seed đầy đủ. Mỗi hàng có năm điểm cuối, MFT (ngay khi học), MFN (cuối chuỗi), MTA (trung bình các mốc từ lúc học từng task), Learn, Forget, FM, số task có cập nhật Vision và GPU-giờ. Kết quả nhiều seed lấy trung bình cùng tập seed. Bảng từ chối trộn các run thiếu task, khác giao thức, revision, cấu hình chấm hoặc điểm xuất phát không khớp. Phần WIN/LOSS so MATC với từng đối chứng theo dấu ΔMFN. Cột Learn/Forget yêu cầu tốt hơn ít nhất 1 điểm trên một trục và kém đi tối đa 0,5 điểm trên trục kia. Đây là tiêu chí mô tả. Một seed chưa đủ để kết luận có ý nghĩa thống kê.

| Hàng | Tham số được cập nhật |
|---|---|
| matc | MATC V7, hai đề cử raw và weighted rồi gate |
| text | Chỉ ticket Text |
| recal | Hiệu chuẩn lại sau Text, một đề cử raw rồi gate |
| raw2 | Hai lần sinh raw độc lập trên cùng prompt, cùng gate, kiểm soát số cơ hội thử |
| answer | Raw và weighted dùng answer-only ở phía gradient chấm weighted, giữ nguyên update |
| dense | GRPO đối chứng mở toàn bộ model, gồm ViT, merger và LLM, FP32 master và AdamW trên CPU |

### Giao thức

Đối chiếu [script GRPO 4B](https://github.com/MaolinLuo/CPO/blob/3f1b69fe3dc1610b29c4413cca39813384a07f9c/scripts/GRPO-CL-4B/grpo.sh), [inference](https://github.com/MaolinLuo/CPO/blob/3f1b69fe3dc1610b29c4413cca39813384a07f9c/src/eval/inference.py) và [bảng 2 CPO](https://github.com/MaolinLuo/CPO/blob/3f1b69fe3dc1610b29c4413cca39813384a07f9c/assets/qwen3-vl-4b-mrcl.png). Cấu hình `full` dành cho MRCL, độc lập với fast, main và smoke.

| Thành phần | Full |
|---|---|
| Dữ liệu | [MRCL bản sửa](https://huggingface.co/datasets/MaolinLuo/MRCL/tree/2ad8a8d75e53193bb4b3ea159344b3d2aadefcf4). Index cũ thiếu vị trí tag ảnh sẽ cần tải lại JSON nhãn nhỏ để dựng prompt gốc |
| Backbone | Qwen/Qwen3-VL-4B-Instruct, BF16, DeepStack. Không chuyển ticket giữa Qwen2.5 và Qwen3 |
| Lịch | 300 bước MedBookVQA, sau đó 600 mỗi task Navigation, We-Math2, Puzzle, FinMME. LR 5e-6. CPO dùng max_steps. Không cộng thêm số epoch |
| Batch | 32 prompt × 8 câu = 256 câu/bước, tương ứng 8 GPU × 8 câu/GPU × tích lũy 4. Mặc định sinh 4 câu/lượt/GPU và backward từng câu |
| Đầu vào và sinh | Tối đa 2.048 token trả lời. Ảnh train 128–512 token mục tiêu, eval 8–512. Nhiệt độ train 0,8. Greedy và repetition penalty 1,05 ở test, giữ nhiệt độ 0,5 cho gate |
| Reward và test | Dùng prompts_2.yaml, accuracy_reward theo task và length_reward của MRCL, gồm điểm tiền tố cho Navigation khi train. Test dùng quy tắc lấy hộp cuối hoặc toàn văn của inference.py và ExactMatchEvaluator của repo gốc, gồm điểm thành phần FinMME. Mỗi mốc chấm đủ 589 + 544 + 3.725 + 400 + 1.000 câu |
| MATC | Tối đa 0,5% tổng số tham số MLP đủ điều kiện mỗi nhánh. Text-first 15%, H=4, 128 ảnh calibration mỗi nhánh, tối đa 512 ảnh gate × 4 lượt, 256 ảnh lịch sử với hai phép chiếu. Giữ nguyên ngưỡng gate |

Tất cả đối chứng nội bộ dùng cùng tập fit sau khi giữ riêng dữ liệu hiệu chuẩn, gate và lọc trùng ảnh. MATC vẫn dùng GRPO on-policy một bước, LR cố định, không weight decay, KL 0,01 và optimizer mới khi bắt đầu chặng thử. CPO gốc dùng trainer khác, lịch cosine, warmup, weight decay, beta 0, tái sử dụng rollout và vLLM khi chấm. Hàng dense là đối chứng nội bộ mở toàn bộ tham số, không cài thuật toán CPO. Bảng tách riêng số công bố, không gán WIN/LOSS cho so sánh với paper. Số bước giữ lại bằng nhau nhưng tổng chi phí khác nhau do các nhánh thử.

Có thể điều chỉnh `--lr`, `--steps` hoặc `--epochs` (chọn một giữa steps và epochs), `--batch`, `--group`, `--cal`, `--gate`, `--draws`, `--h`, `--max-new-tokens`, `--image-tokens`. Với epochs, số bước mỗi task bằng ceil(epochs × số prompt fit / batch). Calibration phải chia hết cho hai lần batch. `--reward v7` là biến thể dùng 0,9 accuracy + 0,1 format khi train. Template full không yêu cầu thẻ think, nên không dùng biến thể này làm số chính. Các lệnh chạy lại cùng giao thức phải nhận cùng cờ. Với `--diagnostics` chỉ chọn các phương pháp ticket.

### Dự toán tài nguyên trước khi đặt lịch

- Một lượt MATC mặc định có 691.200 câu train và tối đa khoảng 781.228 câu gồm calibration, trial, gate, history và test. Với trung bình 512 token/câu, để xong một hàng trong 48 giờ cần khoảng 2.315 token/giây hiệu dụng toàn máy. Con số 556 giờ trước đây giả định máy chỉ xử lý 200 token/giây. Dùng thông lượng thực đo, không lấy tốc độ model 3B làm tốc độ 4B. Không nhân tốc độ một GPU với tám mà chưa đo.
- Khuyến nghị GPU 96 GiB cho lần đầu 4B. Mức VRAM thực phụ thuộc độ dài và backend. Khi thiếu VRAM, giảm `--gen-batch 2 --micro-batch 1`, giữ batch toàn cục. Chọn cùng kích thước cho các hàng đối chiếu. Qwen3 8B cần đo bộ nhớ riêng.
- Với 4B, dự trù 96–128 GiB RAM hệ thống cho mỗi tiến trình dense vì có khoảng 4,44 tỷ tham số cùng master, gradient và hai moment FP32. Mỗi tiến trình torchrun có bản riêng. Hàng này cần khoảng 200–250 GiB SSD trống mỗi seed tính cả checkpoint tạm. Các hàng sparse lưu cả Fisher theo tọa độ trong last.pt, nên dành thêm khoảng 100 GiB mỗi seed cho cả năm hàng sparse và dự trù riêng cache model, dữ liệu. Nếu thiếu RAM hoặc SSD, chạy sparse trước.
- Dùng `python run.py plan --benchmark mrcl --profile full --tokens-per-sec 200 --mean-tokens 512` để thay hai giả định trên. Cần GPU CUDA có BF16 cho train, audit và branch. Các test CPU trong repo không xác nhận tốc độ, VRAM hay tính ổn định trên NCCL.

## MATC V7 trên một GPU 96 GB

**Lần đầu chạy từ GitHub** · Xem [hướng dẫn A–Z](../guide/run_guide.md) để clone, cài đặt, kiểm tra GPU, chạy ba phương pháp và in bảng kết quả. Phần dưới mô tả chi tiết cấu hình và dữ liệu.

Dùng `run.py` cho chuỗi bảy task của [Lai và cộng sự, ICML 2026](https://proceedings.mlr.press/v306/lai26h.html). Cấu hình mặc định là Qwen2.5-VL-3B-Instruct, MATC, một seed và lịch nhanh. Để kiểm tra nhanh trên đúng backbone của bảng chính, ưu tiên `--backbone 7b --profile fast`. Hãy đo tốc độ thực trước khi đặt lịch dài.

### 1. Cài trên server

Chạy từ thư mục `MATC/` có `run.py`. Nếu nhận gói gọn, chạy `tar -xzf matc-v7-server.tar.gz && cd MATC`. Cần Linux, Python 3.11 hoặc 3.12, `curl` và một GPU CUDA hỗ trợ BF16. Dùng môi trường riêng cho V7 vì các script Qwen3-VL cũ dùng phiên bản Transformers khác. Ví dụ với [bản PyTorch CUDA 12.8](https://pytorch.org/get-started/previous-versions/).

```bash
python3.11 -m venv .venv-v7
source .venv-v7/bin/activate
python -m pip install -U pip
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-v7.txt
export CUDA_VISIBLE_DEVICES=0
nvidia-smi
```

Để **tải dữ liệu riêng** trên máy chỉ có CPU, chỉ cần `python -m pip install 'pyarrow>=19,<24' 'Pillow>=11,<13'` và `curl`. Lệnh `plan` không cần cài thêm gói.

### 2. Chọn lệnh chạy

**Một lệnh tải đủ dữ liệu rồi chạy nhanh bảy task**. Lần đầu Transformers cũng tải backbone vào cache Hugging Face.

```bash
python run.py train --download --benchmark icml7 --backbone 3b --profile fast
```

**Nếu muốn kiểm tra trước khi chạy dài**, thử với Geometry3K, chỉ tải khoảng 54 MB dữ liệu. Sau đó tải bảy task khi GPU rảnh hoặc từ máy CPU dùng chung ổ đĩa.

```bash
python run.py train --download --benchmark geometry3k --backbone 3b --profile smoke

python run.py data --benchmark icml7 --workers 3
python run.py check --benchmark icml7 --profile main
python run.py plan --benchmark icml7 --backbone 7b --profile main --local

python run.py train --benchmark icml7 --backbone 7b --profile fast
python run.py train --benchmark icml7 --backbone 7b --profile main
```

Mỗi lệnh train khởi tạo một thí nghiệm riêng. Chỉ chạy một lệnh train tại một thời điểm trên GPU này. `smoke` kiểm tra phần mềm với rất ít mẫu, cổng bốn ảnh không thể vượt ngưỡng mở Vision. Tín hiệu thưởng đồng nhất có thể khiến toàn bộ bước cập nhật bị bỏ qua. Dùng `fast` để kiểm tra việc học.

| Đối số | Chọn thí nghiệm |
|---|---|
| `--benchmark icml7` | ScienceQA → TextVQA → VizWiz → GQA → Geometry3K → PathVQA → Super-CLEVR |
| `--benchmark p1` hoặc `p2` | GQA → Geometry3K hoặc PathVQA → Super-CLEVR. Chạy hai task độc lập từ backbone gốc, chưa gồm toàn bộ các nhánh chẩn đoán E1–E3. |
| `--benchmark geometry3k` | Một task. Thay bằng `scienceqa`, `textvqa`, `vizwiz`, `gqa`, `pathvqa` hoặc `super-clevr`. |
| `--benchmark mrcl` | [MRCL](https://huggingface.co/datasets/MaolinLuo/MRCL) bổ sung, năm task, cùng trainer V7. Báo riêng kết quả. |
| `--backbone 3b` hoặc `7b` | Qwen2.5-VL-Instruct. Thêm `--model-path /models/Qwen2.5-VL-7B-Instruct` để dùng checkpoint HF đã có đúng kích thước. |
| `--method matc` | Chọn Text theo Gain và Cost, học Text trước, đề cử Vision theo Gain và Vis có trừ Cost. So từng nhánh với chỉ Text bằng điểm đáp án trên cụm ảnh giữ riêng. |
| `--method text` hoặc `recal` | Hai đối chứng cùng lịch. `text` chỉ mở ticket Text. `recal` chỉ đề cử Vision theo Gain và Cost sau Text, giữ cổng xác nhận. |
| `--seed 42`, `--output-dir runs/ten-luot` | Đổi seed hoặc đặt thư mục riêng khi thay đổi cấu hình. `--data-dir /ssd/datasets` dùng được với mọi lệnh. |

### 3. Dữ liệu và khả năng chạy tiếp

[Manifest ICML](scripts/v7/icml7.json) khóa repository, revision, đường dẫn, số byte và SHA-256 của từng shard train/test trên [Hugging Face của Haohan Zhao](https://huggingface.co/zhhxte). Bản công khai gồm **171.098 dòng train, 31.876 dòng test và 35,66 GB** trước khi loại trùng. Task Super-CLEVR dùng repo `mllm_cl_clevr`. [Manifest MRCL](scripts/v7/mrcl.json) riêng khoảng 4,35 GB. Mã tải không cần xuất token cho dữ liệu công khai.

- Chạy lại cùng lệnh `data` nếu mạng bị ngắt. Script nối tiếp tệp `.part` khi nguồn hỗ trợ, kiểm tra mã băm, xử lý từng shard theo lô nhỏ và bỏ qua phần đã lập chỉ mục. Mặc định xóa archive sau khi ghi xong. Dùng `--keep-raw` để giữ chúng.
- Ảnh giữ nguyên byte gốc dưới `data/icml7/images/`. Chỉ mục `full/` và `sample/` tách biệt. `data --benchmark icml7 --sample` vẫn tải shard đầu mỗi split, khoảng 3,61 GB, rồi giữ tối đa 256 câu train và 64 câu test mỗi task. Khi dùng mẫu, thêm cả `--sample --profile smoke` cho các lệnh còn lại.
- Chia theo SHA-256 của **byte ảnh** trước khi chọn ticket. Giữ toàn bộ test, bỏ dòng train trùng ảnh test và trùng ảnh train của task đứng trước. Ảnh mã hóa lại có thể lọt qua. Các cụm chọn Text, chọn Vision, xác nhận và học tách rời. `check` kiểm tra hash và giải mã các ảnh trong phần đang dùng. `plan --local` dùng số dòng sau chia.
- Trên các split tải đủ, khi chạy từng task riêng, cách chia này loại 308 dòng train Geometry3K, 1.128 dòng ScienceQA và 0 dòng PathVQA. Không suy ra rằng các câu hỏi trùng nhau. `main` dành riêng 128 cụm cho mỗi pha calibration và tối đa 512 cụm cho cổng, giữ tối thiểu 256 cụm học nếu đủ dữ liệu. Cổng dưới 128 cụm bị bỏ qua.
- [Script gốc của tác giả](https://github.com/zhhvvv/rft_vs_sft/blob/c97d5639a931324e9e4ff8ec1e1c4fb3a46c83d4/EasyR1/examples/2_textvqa.sh) dùng đường dẫn cục bộ. Chưa xác minh các split công khai trùng từng mẫu với bản dùng trong bài. Đây là giao thức so sánh nội bộ V7. Chạy lại các đối chứng trên cùng dữ liệu, prompt và verifier.

### 4. Chọn cấu hình và dự toán thời gian

| Profile | Mặc định | Bước giữ lại mỗi task | Prompt × rollout | Trần token trả lời / ảnh | Test mỗi task sau mỗi mốc |
|---|---|---:|---:|---:|---:|
| `smoke` | 3B | 3 | 2 × 2 | 64 / 128 | 4 |
| `fast` | 3B | 64 | 8 × 4 | 256 / 256 | 128 |
| `main` | 7B | max(64, ceil(số câu học / 16)) | 16 × 8 | 1.024 / 512 | toàn bộ |

Mỗi lượt đều đánh giá trước khi học và sau mỗi task. `fast` dùng 32 cụm mỗi pha calibration, 128 cụm xác nhận × 2 lần sinh, 16 ảnh lịch sử. `main` dùng 128 cụm mỗi pha, tối đa 512 × 4 và 256 ảnh lịch sử. Có thể chỉnh `--steps`, `--eval-limit`, `--history`, `--max-new-tokens` và `--image-tokens`. Khi đổi các giá trị này hãy ghi rõ cấu hình.

| Một seed MATC, chưa tính tải dữ liệu và model | Số câu sinh dự toán | Thời gian theo giả định dưới đây |
|---|---:|---:|
| P1, 3B, fast | 7.456 | 27–106 phút |
| ICML7, 3B, fast | 30.576 | 1,8–7,3 giờ |
| ICML7, 7B, fast | 30.576 | 5,4–21,7 giờ |
| ICML7, 7B, main | khoảng 1,65 triệu | 18–73 ngày |

**Chưa có số đo GPU 96 GB.** Dự toán giả định mỗi câu dài trung bình 128 token với `fast` hoặc 192 token với `main`. Tốc độ hữu hiệu giả định là 150–600 token/s cho 3B và 50–200 token/s cho 7B. Tốc độ này bằng tổng token sinh chia thời gian toàn lượt, gồm backward, lịch sử, nhánh bị loại và đánh giá. Dung lượng VRAM không xác định tốc độ. Mỗi phương pháp, seed và lượt đánh giá bổ sung đều phát sinh chi phí riêng. Tải 35,66 GB qua đường truyền 100 Mbps cần tối thiểu khoảng 48 phút.

**Đo trên server trước** bằng lượt rút ngắn cùng cấu hình. Lệnh sau lấy độ dài chuỗi và tốc độ từ `results.json` của lượt đo. Phân bố độ dài câu trả lời và tỷ lệ thời gian đánh giá có thể thay đổi giữa các task.

```bash
python run.py train --download --benchmark geometry3k --backbone 7b --profile main \
  --steps 10 --eval-limit 32 --history 8 --output-dir runs/meter-7b
python run.py plan --benchmark icml7 --backbone 7b --profile main --from-run runs/meter-7b
python run.py plan --benchmark icml7 --backbone 7b --profile main --tokens-per-sec 100 --mean-tokens 160
```

### 5. Bộ nhớ, checkpoint và kết quả

- Dành riêng một GPU 96 GB. Đề xuất RAM máy chủ 64 GB cho 3B và 96–128 GB cho 7B, SSD trống khoảng 150 GB cho dữ liệu, model và một lượt 7B, thêm 36 GB nếu giữ Parquet. Lịch sử Fisher theo tọa độ dùng FP32, có thể tốn hơn 20 GB cho 7B. Lúc ghi checkpoint cần chỗ cho cả bản cũ và mới.
- Runner dùng BF16, SDPA, gradient checkpointing, KV cache khi sinh, chỉ tính logits phần trả lời và lưu một phần thống kê trên CPU. Chỉ các hàng/cột MLP được chọn có trọng số chính FP32 và trạng thái AdamW. Mỗi nhánh thử dùng lại model từ cùng mốc. Một bản tham chiếu cố định đầu task phục vụ KL.
- Tính từ số phần tử của hai kiến trúc Qwen2.5-VL, hai bản model BF16 cộng gradient Text BF16 và bộ đệm bước FP32 cần khoảng **27,6 GiB cho 3B** hoặc **62,8 GiB cho 7B** khi hiệu chuẩn. Phép tính chưa gồm activation, KV cache, tensor tạm, CUDA context và phân mảnh. Fisher trên CPU tương ứng 10,6 và 22,8 GiB.
- Trước khi nạp model, runner yêu cầu tối thiểu 42 GiB VRAM trống cho 3B hoặc 76 GiB cho 7B. Đây là ngưỡng dự phòng. Chưa đo đỉnh thực tế. Mặc định `--gen-batch` là 16/8 và `--micro-batch` là 2/1 tương ứng 3B/7B. Nếu thiếu VRAM, giảm còn `--gen-batch 4 --micro-batch 1`. Hai cờ này giữ nguyên số prompt và rollout mỗi bước nhưng có thể làm đổi chuỗi ngẫu nhiên. Nếu vẫn thiếu bộ nhớ, hạ trần ảnh và độ dài sinh cho một lượt mới.
- Thư mục mặc định `runs/<benchmark>-<backbone>-<method>-<profile>-s<seed>/` có `config.json`, `events.jsonl` và `results.json`. Theo dõi `effective_tok_s`, `peak_allocated_gib`, `peak_reserved_gib`, `truncated`, `extracted` và `contrast`. Khi `no_answer_contrast` xuất hiện thường xuyên, kiểm tra tỷ lệ trả lời bị cắt và trích được đáp án trước khi diễn giải kết quả.
- `accuracy` chứa hàng ban đầu rồi một hàng sau mỗi task, cột theo `tasks`. `percent` báo AvgAcc, FM, Learn và Forget theo điểm phần trăm cùng MFT, MFN, MTA cho MRCL. `reports` ghi số tham số mở, ứng viên, kết quả cổng và nhánh thắng. Nếu `winner` luôn là `text`, chưa có bằng chứng về lợi ích của mở Vision.
- Giữ nguyên thư mục chạy. `ticket-XX.pt` lưu phần trọng số đã đổi theo thứ tự task. `last.pt` chứa lịch sử và tiến độ cuối task. `progress.pt` lưu sau chọn nhánh, mỗi 32 bước của chặng sau và cuối chặng. Gián đoạn trước khi chọn xong phải chạy lại phần đầu task. Lệnh `--resume` cần cùng checkpoint gốc và cấu hình. Không chạy hai tiến trình cùng thư mục.

```bash
python run.py train --benchmark icml7 --backbone 7b --profile fast --resume
tail -f runs/icml7-7b-matc-fast-s42/events.jsonl
```

### 6. Phạm vi phương pháp

Dùng GRPO on-policy một bước với LR `1e-6`, KL `0.01` so với đầu task, nhiệt độ sinh train 1 và đánh giá 0,5. Ngân sách mỗi nhánh bằng 0,5% tổng trọng số MLP đủ điều kiện. MATC tái sử dụng kênh, giữ chặng Text đầu, chấm bước Adam trên hai nửa độc lập, dùng độ nhạy token ảnh riêng khi đề cử Vis và áp dụng cổng ở mức 0,05. Chi phí dùng Fisher hành vi theo tọa độ và độ nhạy biểu diễn theo kênh Vision.

Prompt yêu cầu `<think>...</think>` và `\boxed{...}`. Train dùng 90% điểm đáp án và 10% định dạng. Cổng và test chỉ dùng điểm đáp án lấy từ khung. [Bộ chấm của runner](scripts/v7/policy.py) chuẩn hóa chữ, khoảng trắng, số và phân số đơn giản, có xử lý từng ô We-Math2 và dung sai FinMME. Không chạy biểu thức do model sinh. Bộ chấm này có thể bỏ sót các biểu thức tương đương mà [bộ chấm gốc](https://github.com/zhhvvv/rft_vs_sft/blob/c97d5639a931324e9e4ff8ec1e1c4fb3a46c83d4/EasyR1/examples/reward_function/math.py) chấp nhận. Chưa kiểm chứng toàn bộ ảnh MRCL. So sánh với số công bố cần đối chiếu thêm các khác biệt này.

<a id="diagnostics"></a>
### 7. Đo chẩn đoán mà vẫn giữ nguyên MATC

```bash
python run.py train --download --benchmark p1 --backbone 3b --profile fast --diagnostics
python run.py report runs/p1-3b-matc-fast-s42-diag
```

Khi chạy tiếp, dùng `python run.py train --benchmark p1 --backbone 3b --profile fast --diagnostics --resume`. Với dữ liệu mẫu cục bộ, có thể kiểm tra nhanh qua `python run.py train --benchmark p1 --backbone 3b --profile smoke --sample --diagnostics` sau `python run.py data --benchmark p1 --sample`. Thư mục mặc định khi đó có đuôi `-sample-diag`.

**Chi phí.** Các lệnh `plan` và `train` nhận `--diagnostics` hoặc `--diag-images N` với N từ 2 trở lên. Giới hạn mặc định cho mỗi nhóm ảnh là 4/32/128 theo `smoke/fast/main`. Probe trước và sau Text dùng tối đa số ảnh calibration Vision. Ở ICML7 fast, MATC có thể sinh thêm 4.928 câu trên dự toán 30.576 câu và chạy thêm forward ViT để đo drift. `reports[].diagnostics` lưu số token, câu sinh, câu bị cắt và thời gian của các lượt suy luận phụ. Tổng chi phí đã bao gồm các lượt này. Ước lượng ở mục 4 áp dụng khi tắt đo.

**Đọc theo từng task.** Trong `results.json`, mở `reports[i].diagnostics`. Điểm và tỷ lệ JSON trong thang 0–1, chênh lệch có thể âm. `report` đổi các chênh lệch điểm sang điểm phần trăm (pp).

| Phép đo | Diễn giải |
|---|---|
| `before_text`, `after_text` | Cùng câu hỏi từ phần hiệu chuẩn Vision, G rollout, nhiệt độ 1, cùng seed. `zero`, `full`, `mixed` đếm nhóm có mọi đáp án 0, mọi đáp án 1 hoặc có điểm đáp án khác nhau. Các trường `*_rate` chia cho số ảnh. `constant_partial` tách nhóm cùng điểm từng phần. `format_only` đếm nhóm chỉ khác định dạng, có thể trùng nhóm toàn sai. |
| `image_gap` hay D_img | Điểm đáp án với ảnh thật trừ điểm khi xoay vòng ảnh giữa các câu hỏi. Xem cả hai điểm và `extracted`. Tráo ảnh có thể tạo đầu vào lạ. Tăng D_img riêng lẻ chưa xác nhận ticket được xếp tốt hơn. |
| `trials.gain`, `trials.vis` | Sau H bước của từng ứng viên, `vision_update` so sánh đúng các tọa độ ViT được mở với ViT đầu task. `master_fraction` và `model_fraction` là tỷ lệ thực sự đổi ở FP32 và dtype model. Có thêm chuẩn L2. Nếu cả hai ứng viên trùng mask, chỉ còn một dòng. Khi không có ứng viên, xem `skip` trong báo cáo task hoặc calibration. |
| `trials.*.cost` | Tổng chi phí dự kiến và từng phần `pi` (hành vi), `z` (biểu diễn). `overlap_fraction` là phần kênh của đề cử thật còn nằm trong mask nếu xếp lại với duy nhất nguồn phạt đó. Mask xếp lại chỉ được đếm, không tham gia học hoặc quyết định mở. Cần ablation huấn luyện mới kết luận được tác động lên quên. |
| `trials.*.gate` và `audit` | Điểm chỉ Text, điểm ứng viên, chênh lệch và số cụm thắng/hòa/thua. Sau khi khóa quyết định, chấm lại tại H bước trên các ảnh khác cùng task, mỗi ảnh một prompt, số lần sinh như cổng. Loại mọi ảnh của calibration, cổng, các bước học đến H và nhóm ảnh dành cho neo. Các ảnh từ tập học có thể được dùng ở chặng học sau. Khi thiếu ảnh, `audit_skip` giải thích vì sao. |
| `drift.<task>` | Sau khi chốt checkpoint cuối task, đo trung bình bình phương khoảng cách giữa đặc trưng ảnh đã chuẩn hóa ở đầu và cuối task trên ảnh test duy nhất của các task đã học. `accuracy_delta` lấy từ hai hàng liên tiếp của ma trận đánh giá trên toàn split đang dùng. Dữ liệu test chỉ đi vào báo cáo. |

**Thống kê calibration.** Trong `reports[i].text_cal.gradient` và `vision_cal.gradient`, `rms` đo biên độ gradient theo tọa độ. Đặt S là tích vô hướng giữa gradient trung bình hai nửa A, B và E là trung bình bình phương chuẩn gradient minibatch. `signed_snr` bằng S/(E−S), trả về `null` nếu mẫu số không dương. S có thể âm do nhiễu hữu hạn. Đây là ước lượng theo minibatch của từng pha. Text và Vision dùng checkpoint và tập câu hỏi khác nhau, nên cần E2 ghép cặp để kết luận về bất đối xứng. `vision_cal.batches[].top10_share` đo tỷ phần tổng độ nhạy tuyệt đối của 10% token nhạy nhất mỗi chuỗi trước khi cắt và chuẩn hóa. Loại padding, làm tròn số token lên, báo riêng số chuỗi có tổng độ nhạy bằng 0.

**Đọc tỷ lệ cổng từ chối.** `diagnostic_summary` tổng hợp theo ứng viên thực sự được thử. Với mỗi tập `gate` và `audit`, mẫu số là số ứng viên có điểm trung bình cao hơn chỉ Text trên tập đó. Tử số đếm các ứng viên trong nhóm này trượt cổng thật. Ứng viên qua cổng nhưng thua khi giải hòa được tính là qua. Mẫu số bằng 0 cho `null`. Tỷ lệ trên audit là thống kê mô tả ngắn hạn, chịu nhiễu lấy mẫu. Để kết luận cổng từ chối nhầm ticket có lợi dài hạn cần đánh giá độc lập và theo dõi đến cuối task như [E3](../proposal_v7.md#e3).

Các probe dùng RNG tách biệt và không thay đổi loss, ngưỡng cổng, mask, số bước giữ lại hay thứ tự prompt. Lệnh này chưa thực hiện toàn bộ E1–E3, gồm so Vision-only với Text-only ở cùng Learn, thư viện thay thế ticket hai chiều và huấn luyện dài cho nhánh bị loại.

---

## Pipeline MRCL và Qwen3-VL cũ

This repository implements **MATC (Modality-Aware Ticket Calibration)** for replay-free continual reinforcement learning with verifiable rewards (RLVR) on vision-language models, built on top of the **MRCL (Multimodal Reasoning Continual Learning)** benchmark and **CPO** baseline suite.

### MATC Quickstart (legacy)

```bash
# Run from the repository root (MATC/)
BASE_MODEL=/path/Qwen3-VL-2B-Instruct BASE_PATH=/path/MRCL bash scripts/MATC/run_matc.sh

# Qwen3-VL-4B
MODEL_TAG=Qwen3-VL-4B BASE_MODEL=/path/Qwen3-VL-4B-Instruct BASE_PATH=/path/MRCL bash scripts/MATC/run_matc.sh
```

See [scripts/MATC/README.md](scripts/MATC/README.md) for the full Algorithm 1 stage breakdown and environment knobs, and run the automated verification suite with:

```bash
pytest -v tests/
```

---

## Original Benchmark & Baselines (MRCL / CPO)

<p align="center">
  <a href="https://huggingface.co/datasets/MaolinLuo/MRCL"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-MRCL%20Dataset-FFD21E.svg" alt="Hugging Face Dataset"></a>
  &nbsp;&nbsp;
  <a href="https://arxiv.org/abs/2607.04364"><img src="https://img.shields.io/badge/arXiv-2607.04364-B31B1B.svg" alt="arXiv"></a>
</p>

This repository also includes the original implementations of **Continual Policy Optimization (CPO)**, **IAT-CL**, and all MRCL baselines. MRCL evaluates continual post-training on five diverse tasks (`MedBookVQA -> Navigation -> We-Math2 -> Puzzle -> FinMME`).

Experiments on Qwen3-VL-2B, Qwen3-VL-4B, and Qwen3-VL-8B consistently show that CPO improves final retention over standard RL baselines while maintaining strong task adaptation, demonstrating that the method scales across model sizes.

![Examples from the five MRCL tasks](assets/mrcl-examples.png)

<details>
<summary><strong>Qwen3-VL-4B results</strong></summary>

![MRCL continual-learning results on Qwen3-VL-4B](assets/qwen3-vl-4b-mrcl.png)

![External capability results on Qwen3-VL-4B](assets/qwen3-vl-4b-ood.png)

</details>

## Setup

The paper experiments use Linux, NVIDIA H100 GPUs, Python 3.12, and CUDA 12.8. RL launchers are configured for eight GPUs; restrict visible devices with `CUDA_VISIBLE_DEVICES` if needed.

Training:

```bash
conda create -n trlQwen python=3.12 -y
conda activate trlQwen
pip3 install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install psutil ninja einops
pip install flash-attn==2.8.3 --no-build-isolation
pip install -r requirements.txt
python -c "import nltk, sys, os; nltk_dir = os.path.join(sys.prefix, 'share', 'nltk_data'); os.makedirs(nltk_dir, exist_ok=True); nltk.download('punkt_tab', download_dir=nltk_dir)"
pip install deepspeed==0.16.4
```

Evaluation:

```bash
conda create -n vllmQwen python=3.12 -y
conda activate vllmQwen
pip3 install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements_eval.txt
python -c "import nltk, sys, os; nltk_dir = os.path.join(sys.prefix, 'share', 'nltk_data'); os.makedirs(nltk_dir, exist_ok=True); nltk.download('punkt_tab', download_dir=nltk_dir)"
pip install vllm==0.11.2
```

The GPU configurations used in the paper are:

| Model | LoRA-based methods | Full SFT | RL methods |
| --- | ---: | ---: | ---: |
| Qwen3-VL-2B | 1 | 2 | 8 |
| Qwen3-VL-4B | 1 | 2 | 8 |
| Qwen3-VL-8B | 2 | 4 | 8 |

All numbers refer to NVIDIA H100 GPUs. RL methods include GRPO, GSPO, and CPO.

## Data

Set `BASE_PATH` in the launch script to the MRCL root:

```text
MRCL/
├── MedBookVQA/
├── Navigation/
├── We-Math2/
├── Puzzle/
└── FinMME/

<TASK>/
├── images/
└── jsons/
    ├── train/data.json
    └── test/data.json
```

Each `data.json` is a JSON array. A record contains `conversations` and an `image` field; FinMME numerical records also contain `tolerance`.

<details>
<summary><strong>External evaluation data</strong></summary>

Download [MMMU-Pro](https://huggingface.co/datasets/MMMU/MMMU_Pro/tree/main), [MathVerse](https://huggingface.co/datasets/AI4Math/MathVerse/blob/main/testmini.parquet), [MathVision](https://huggingface.co/datasets/MathLLMs/MathVision/blob/main/data/test-00000-of-00001-3532b8d3f1b4047a.parquet), [MathVista](https://huggingface.co/datasets/AI4Math/MathVista/blob/main/data/testmini-00000-of-00001-725687bf7a18d64b.parquet), [RealWorldQA](https://huggingface.co/datasets/xai-org/RealworldQA/tree/main/data), [MMStar](https://huggingface.co/datasets/Lin-Chen/MMStar/blob/main/mmstar.parquet), [DocVQA](https://huggingface.co/datasets/lmms-lab/DocVQA/tree/main/DocVQA), [CharXiv](https://huggingface.co/datasets/princeton-nlp/CharXiv/blob/main/val.parquet), [CountBenchQA](https://huggingface.co/datasets/vikhyatk/CountBenchQA/blob/main/data/test-00000-of-00001.parquet), and [POPE](https://github.com/AoiDragon/POPE/tree/main/output/coco).

```text
Eval_OOD_Datasets/
├── MMMU_pro/
│   ├── standard (4 options)/
│   ├── standard (10 options)/
│   └── vision/
├── POPE/
│   ├── coco_pope.json
│   └── coco/image/
├── MathVerse/
├── MathVision/
├── MathVista/
├── RealworldQA/
├── MMStar/
├── DocVQA/
├── Charxiv/
└── CountBenchQA/
```

#### Note:

- For MathVerse: Download the `testmini.parquet` and rename it as `test-00000-of-00001.parquet`.
- For MathVision and MathVista: Rename the file to `test-00000-of-00001.parquet`.
- For MMStar: Rename the file to `test-00000-of-00001.parquet` (original filename: `mmstar.parquet`).
- For POPE: Download the `coco_pope_adversarial.json` and rename it as `coco_pope.json`. Download and extract the [COCO](https://www.modelscope.cn/datasets/OmniData/COCO_2014/file/view/master/raw%2Fval2014.zip?id=28705&status=2) image files to the path `/POPE/coco/`.
- For DocVQA: Download the `validation-00000-of-00006.parquet` to `validation-00005-of-00006.parquet`.
- For Charxiv: Download the `val.parquet` and rename it as `validation-00000-of-00001.parquet`.

</details>

## Training and evaluation

Run commands from the repository root. First edit `BASE_MODEL` and `BASE_PATH` of the selected launcher.

```bash
# Qwen3-VL-2B: CPO
bash scripts/GSPO-CL/run_cpo.sh

# Qwen3-VL-4B: CPO
bash scripts/GSPO-CL-4B/run_cpo.sh

# Qwen3-VL-8B: CPO
bash scripts/GSPO-CL-8B/run_cpo.sh
```

<details>
<summary><strong>Baseline launchers</strong></summary>

```bash
# Qwen3-VL-2B: Full SFT
bash scripts/SFT-CL/run_all_FFT.sh
# Qwen3-VL-2B: LoRA
bash scripts/LoRA-CL/run_all.sh
# Qwen3-VL-2B: O-LoRA
bash scripts/OLoRA-CL/run_all.sh
# Qwen3-VL-2B: RegLoRA
bash scripts/RegLoRA-CL/run_all.sh
# Qwen3-VL-2B: KeepLoRA
bash scripts/KeepLoRA-CL/run_all.sh
# Qwen3-VL-2B: GRPO
bash scripts/GRPO-CL/run_cl.sh
# Qwen3-VL-2B: GSPO
bash scripts/GSPO-CL/run_cl.sh

# Qwen3-VL-4B: Full SFT
bash scripts/SFT-CL-4B/run_all_FFT.sh
# Qwen3-VL-4B: LoRA
bash scripts/LoRA-CL-4B/run_all.sh
# Qwen3-VL-4B: O-LoRA
bash scripts/OLoRA-CL-4B/run_all.sh
# Qwen3-VL-4B: RegLoRA
bash scripts/RegLoRA-CL-4B/run_all.sh
# Qwen3-VL-4B: KeepLoRA
bash scripts/KeepLoRA-CL-4B/run_all.sh
# Qwen3-VL-4B: GRPO
bash scripts/GRPO-CL-4B/run_cl.sh
# Qwen3-VL-4B: GSPO
bash scripts/GSPO-CL-4B/run_cl.sh

# Qwen3-VL-8B: Full SFT
bash scripts/SFT-CL-8B/run_all_FFT.sh
# Qwen3-VL-8B: LoRA
bash scripts/LoRA-CL-8B/run_all.sh
# Qwen3-VL-8B: O-LoRA
bash scripts/OLoRA-CL-8B/run_all.sh
# Qwen3-VL-8B: RegLoRA
bash scripts/RegLoRA-CL-8B/run_all.sh
# Qwen3-VL-8B: KeepLoRA
bash scripts/KeepLoRA-CL-8B/run_all.sh
# Qwen3-VL-8B: GRPO
bash scripts/GRPO-CL-8B/run_cl.sh
# Qwen3-VL-8B: GSPO
bash scripts/GSPO-CL-8B/run_cl.sh
```

</details>

For standalone zero-shot or external evaluation, edit the model and data paths in the corresponding script:

```bash
bash scripts/eval_zeroshot.sh
bash scripts/eval_zeroshot_ood.sh
```

## Citation

```bibtex
@article{luo2026rl,
    title={RL Forgets! Towards Continual Policy Optimization},
    author={Luo, Mao-Lin and Wang, Zhe-Xu and Zhou, Zi-Hao and Ye, Bo and Zhao, Jian and Zhang, Min-Ling and Wei, Tong},
    journal={arXiv preprint arXiv:2607.04364},
    year={2026}
}
```
