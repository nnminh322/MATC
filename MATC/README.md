# MATC: Modality-Aware Ticket Calibration for Continual VLM Reasoning

## MATC V7 trên một GPU 96 GB

**Lần đầu chạy từ GitHub** · Xem [hướng dẫn A–Z](../README.md) để clone, cài đặt, kiểm tra GPU, chạy ba phương pháp và in bảng kết quả. Phần dưới mô tả chi tiết cấu hình và dữ liệu.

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
