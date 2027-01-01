# MATC · Hướng dẫn chạy từ A đến Z

## V8-A · Full Text và MATC trên Vision

[Xem benchmark hai GPU, cấu hình GSPO, bộ nhớ và hướng dẫn chạy V8-A](../MATC/README.md#v8a). Các lệnh V7 bên dưới vẫn dùng ticket cho cả Text và Vision.

## Benchmark riêng trên hai GPU

[Kiểm tra gradient và bước AdamW trên cả năm task](../MATC/README.md#kernel-bench) trước khi chọn cấu hình train. Chạy từ thư mục có `run.py`. Lệnh này dừng sau khi ghi báo cáo.

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/mrcl_kernel_bench.sh
```

## Giới hạn 15 giờ cho một hàng MATC

Chạy từ thư mục có `run.py` trên server Linux đã cài vLLM.

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/mrcl_15h.sh turbo
```

[Chế độ turbo](../MATC/README.md#mrcl-15h) đo rollout và đối chiếu gradient trên 5 task trước khi chốt số bước. Nếu tiếp tục run cũ, giữ `auto` hoặc bỏ đối số cho lịch cố định 224 bước. Tính đủ năm accuracy, MFT, MFN và MTA nếu hoàn tất. Thời hạn không tự gia hạn khi resume. Kết quả dùng ngân sách thấp hơn CPO 4B, có thể chưa hoàn tất trong 15 giờ.

## Chạy riêng MATC trên 2 × RTX PRO 6000 96 GB

[Hướng dẫn cấu hình 1.900 bước, đo GPU và đọc bảng](../MATC/README.md#rtx96). Sau khi cài môi trường vLLM, chạy từ thư mục có `run.py`.

```bash
CUDA_VISIBLE_DEVICES=0,1 GPUS=2 METHODS=matc SEEDS=42 bash scripts/mrcl_rtx.sh train --rtx96
```

Kết quả ở `runs/mrcl-rtx96-2gpu/table-s42.md`. Vẫn chấm đủ năm task và ba metric tổng hợp. Lịch 300/400 bước giảm ngân sách so với 300/600 của CPO 4B. Lệnh không có `--rtx96` giữ lịch 2.700 bước.

## Đo tốc độ MRCL trên RTX PRO 6000

[Hướng dẫn vLLM cho một hoặc hai GPU](../MATC/README.md#mrcl-rtx) có lệnh cài riêng, đo cả bước học trên 5 task, chạy bảng và phương án HF dự phòng. Đây là backend thử nghiệm cho Qwen3-VL-4B. Chưa đo trên phần cứng 96 GB. Sau khi cài, chạy từ thư mục chứa `run.py`.

```bash
CUDA_VISIBLE_DEVICES=0,1 GPUS=2 bash scripts/mrcl_rtx.sh speed
CUDA_VISIBLE_DEVICES=0,1 GPUS=2 METHODS="matc text raw2" bash scripts/mrcl_rtx.sh train
```

Đổi thành `CUDA_VISIBLE_DEVICES=0 GPUS=1` khi dùng một GPU. Bỏ `METHODS` để chạy đủ sáu hàng. Giữ 32 prompt × 8 rollout mỗi bước toàn cụm, trần 2.048 token, lịch 300/600 bước và test đầy đủ.

## MRCL · chạy lại checkpoint 3B và lập bảng Qwen3-VL-4B

Chạy từ thư mục `MATC/` có `run.py`. Server dùng repo cũ có thể cập nhật ngay tại đây. Nếu cài mới, làm mục 1–2 bên dưới trước.

```bash
git pull --ff-only origin main
source .venv-v7/bin/activate
python -m pip install -r requirements-v7.txt
RUN=/data/matc/runs/mrcl-3b-matc-fast-s42
ls "$RUN"/{config.json,results.json,ticket-0{1..5}.pt}
```

**Chẩn đoán trước.** Lệnh đầu chỉ đánh giá lại T0–T5, so 256 với 1.024 token, ảnh đúng với ảnh tráo và prompt trả lời ngắn. Lệnh sau khôi phục đến trước Puzzle, chạy lại chặng Text của riêng Puzzle và theo dõi cả các ứng viên Vision bị loại.

```bash
python run.py audit "$RUN" --caps 256 1024 --modes original shuffle short
python run.py branch "$RUN" --task Puzzle --horizons 4 8 16 32
```

Xem `$RUN-audit/audit.md` và `$RUN-branch-4/branches.md`, trong đó `$RUN` là đường dẫn đã đặt. Các file log ZIP không chứa trọng số. Cần thư mục checkpoint trên server. [Hướng dẫn chi tiết cho từng phép đo](../MATC/README.md#mrcl-replay).

**Một lệnh cho bảng đầy đủ** trên một GPU. Script tải dữ liệu, chạy tuần tự MATC và năm đối chứng, tự tiếp tục từng run khi gọi lại cùng lệnh. Nên dùng tmux. Đọc dự toán RAM và SSD cho hàng dense trước khi khởi chạy.

```bash
CUDA_VISIBLE_DEVICES=0 GPUS=1 SEEDS=42 bash scripts/mrcl_full.sh
```

Để chạy MATC trước rồi bổ sung các hàng khác, dùng `METHODS=matc bash scripts/mrcl_full.sh`. Để chia cùng batch trên tám GPU của một máy, dùng `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 GPUS=8 OUT=runs/mrcl-8gpu bash scripts/mrcl_full.sh`. Cần cùng số GPU khi resume. Giữ cùng `OUT` và cấu hình khi bổ sung hàng. Không dùng chung thư mục giữa các cấu hình khác nhau.

- Mặc định dùng Qwen3-VL-4B-Instruct, 300 bước cho MedBookVQA và 600 bước cho mỗi task sau, 32 prompt × 8 rollout mỗi bước, LR 5e-6, tối đa 2.048 token sinh. Test đủ 6.258 prompt ở mỗi mốc với prompt và evaluator MRCL. Mô hình 4B phải bắt đầu từ trọng số gốc. Ticket 3B chỉ dùng được với đúng backbone 3B.
- `runs/mrcl-full-q3-4b/matc-s42/live.md` cập nhật sau từng task. `table-s42.md` ở thư mục cha cập nhật sau từng hàng hoàn tất. `table.md` tổng hợp sau mỗi seed. Điểm công bố của CPO nằm riêng. Chỉ các hàng tự chạy cùng giao thức tham gia so thắng/thua.
- Hàng `dense` mở cả LLM, ViT và merger, dùng nhiều RAM hệ thống và SSD. Với máy chưa đủ tài nguyên, chọn `METHODS="matc text recal raw2 answer"`. [Cấu hình, tài nguyên và khác biệt so với CPO](../MATC/README.md#mrcl-full).


MATC chọn các kênh MLP để cập nhật khi học liên tục trên mô hình Vision–Language. Mỗi task bắt đầu bằng việc học Text. Sau đó MATC thử các ticket Vision và chỉ giữ nhánh vượt qua phép so với tiếp tục học Text trên một tập ảnh riêng.

**Lượt đầu trên một GPU 96 GB** nên chạy Geometry3K để kiểm tra cài đặt, sau đó chạy `icml7` với Qwen2.5-VL-7B-Instruct và `fast`. Mục 1–5 là đường chạy chính. Mục 6–8 hướng dẫn tiếp tục sau khi ngắt, đọc bảng kết quả và lập lịch dài.

[Script chính](../MATC/run.py) · [Cấu hình và giao thức V7](../MATC/README.md) · [Phiên bản dữ liệu](../MATC/scripts/v7/icml7.json) · [Bài ICML 2026](https://proceedings.mlr.press/v306/lai26h.html)

## Chạy chẩn đoán hai research gap

Sau khi cài môi trường ở mục 1–2, chạy thử GQA → Geometry3K với một GPU. Nếu server đã có repo, cập nhật bằng `git pull --ff-only origin main` trên nhánh `main` rồi vào thư mục chứa `run.py`.

```bash
python run.py plan --benchmark p1 --backbone 3b --profile fast --diagnostics
python run.py train --download --benchmark p1 --backbone 3b --profile fast --method matc --seed 42 --diagnostics
python run.py report runs/p1-3b-matc-fast-s42-diag
```

Để so sánh ba phương pháp trên cả bảy task, chạy tuần tự sau khi đã tải dữ liệu ở mục 4. Có thể dùng bước này thay cho các lượt không bật đo ở mục 5.

```bash
for method in text recal matc; do
  python run.py train --benchmark icml7 --backbone 7b --profile fast \
    --method "$method" --seed 42 --diagnostics || break
  python run.py report "runs/icml7-7b-$method-fast-s42-diag"
done
```

- **Gap 1 · Modality mismatch.** Xem `D_z` trên ảnh cũ cùng mức đổi điểm từng task. So `text`, `recal` và `matc` ở mức Learn tương đương. Hai cột `pi alone` và `z alone` cho biết từng nguồn lịch sử làm thay đổi đề cử ra sao khi xếp lại cùng các kênh.
- **Gap 2 · Rollout calibration blind spot.** Đọc `0/G`, `mixed` và `D_img` trước và sau Text-First. Khi không mở Vision, kiểm tra lần lượt tương phản đáp án, tỷ lệ trọng số thực sự đổi trong BF16 và chênh lệch điểm của từng ứng viên trên `gate` và `audit`.
- `--diagnostics` mặc định tắt. Thư mục mặc định khi bật có đuôi `-diag`. Dùng lại đúng cờ và cấu hình khi thêm `--resume`. `--diag-images 16` tự bật đo và giới hạn mỗi nhóm ở 16 ảnh. Chọn `--output-dir` mới khi đổi giới hạn.
- `run.py report` chạy trên CPU, đọc các task đã hoàn tất từ `results.json`. Trong khi chạy, xem sự kiện `text_probe`, `trial_audit` và `diagnostics` trong `events.jsonl`. [Cách tính, chi phí và giới hạn](../MATC/README.md#diagnostics) giúp phân biệt phép đo nhanh với các thí nghiệm đầy đủ trong [proposal V7](../proposal_v7.md).

## 1. Chuẩn bị server và clone

Dùng Bash trên Linux, Git, curl, Python 3.11 hoặc 3.12 có `venv` và một GPU NVIDIA hỗ trợ BF16. Ví dụ dưới đây dùng Python 3.11. Với 7B nên dự trù 96–128 GB RAM hệ thống và khoảng 150 GB SSD trống cho dữ liệu, model và một lượt chạy. Nếu giữ cả ba lượt để so sánh, nên có khoảng 220 GB trống.

```bash
git clone https://github.com/nnminh322/MATC.git matc-v7
cd matc-v7/MATC
git rev-parse HEAD
python3.11 --version
curl --version
nvidia-smi
df -h .
free -h
```

**Các lệnh tiếp theo chạy ở `matc-v7/MATC/`, nơi có `run.py`.** Nếu đã clone, vào thư mục gốc repo, chạy `git pull --ff-only origin main` trên nhánh `main` rồi `cd MATC`. Ghi lại mã commit để đối chiếu các lượt chạy.

## 2. Cài môi trường V7 và kiểm tra GPU

Tạo môi trường riêng cho Qwen2.5-VL. Ví dụ dùng [bộ wheel PyTorch CUDA 12.8](https://pytorch.org/get-started/previous-versions/). Nếu server có nhiều GPU, thay số `0` bằng ID GPU muốn sử dụng.

```bash
python3.11 -m venv .venv-v7
source .venv-v7/bin/activate
export CUDA_VISIBLE_DEVICES=0
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-v7.txt pytest
python -m pip check
python - <<'PY'
import torch
assert torch.cuda.is_available(), "PyTorch chưa nhận GPU CUDA"
assert torch.cuda.is_bf16_supported(), "GPU chưa hỗ trợ BF16"
free, total = torch.cuda.mem_get_info()
print(torch.cuda.get_device_name(0), f"{free/2**30:.1f}/{total/2**30:.1f} GiB VRAM trống")
PY
python -m pytest -q tests/test_v7.py
python run.py train --help
```

Bộ kiểm tra V7 dùng mô hình thu nhỏ và dữ liệu giả lập, chạy được trên CPU. Lệnh `train` kiểm tra VRAM trống trước khi nạp model, tối thiểu 42 GiB cho 3B và 76 GiB cho 7B. Đỉnh sử dụng thực tế còn phụ thuộc độ dài prompt, ảnh và câu trả lời.

## 3. Chạy thử một task

Lệnh sau tải khoảng 54 MB dữ liệu Geometry3K. Lần đầu chạy, Transformers còn tải trọng số 7B vào cache Hugging Face. Nếu đã có model, thêm `--model-path /models/Qwen2.5-VL-7B-Instruct` vào lệnh train và dùng cùng đường dẫn cho các lần chạy tiếp.

```bash
python run.py train --download --benchmark geometry3k --backbone 7b --profile smoke --seed 42
python -m json.tool runs/geometry3k-7b-matc-smoke-s42/results.json
```

Khi hoàn tất, `results.json` có hai hàng `accuracy`, trước và sau task, cùng trường `percent`. `smoke` chỉ dùng bốn ảnh để xác nhận nên cổng không thể mở Vision. Nếu các rollout nhận cùng điểm đáp án, có thể không có ticket nào được cập nhật. Dùng `fast` để kiểm tra hiệu quả học.

## 4. Tải và kiểm tra bảy task

Chuỗi chính là **ScienceQA → TextVQA → VizWiz → GQA → Geometry3K → PathVQA → Super-CLEVR**. Bản [công khai của đồng tác giả](https://huggingface.co/zhhxte) có 171.098 dòng train và 31.876 dòng test trước lọc, tổng dung lượng tải khoảng 35,66 GB. Dữ liệu nằm trong `data/icml7/` và được dùng lại giữa các phương pháp.

```bash
python run.py data --benchmark icml7 --workers 3
python run.py check --benchmark icml7 --profile main
python run.py plan --benchmark icml7 --backbone 7b --profile fast --local
```

- Nếu tải bị ngắt, chạy lại lệnh `data`. Script kiểm tra mã băm từng shard, dùng lại phần đã xong và nối tiếp tệp `.part` khi nguồn cho phép.
- `check` giải mã ảnh, kiểm tra hash và báo số dòng train bị loại do trùng byte ảnh. `plan --local` tính lịch theo tập học sau khi tách riêng ảnh cho calibration và cổng xác nhận.
- Muốn lưu dữ liệu trên ổ khác, thêm cùng một `--data-dir /ssd/matc-data` cho `data`, `check`, `plan --local` và `train`. Có thể tải trước trên máy CPU có `curl`, `pyarrow` và `Pillow`.
- Muốn thử hai task trước, dùng `--benchmark p1` cho GQA → Geometry3K hoặc `--benchmark p2` cho PathVQA → Super-CLEVR. `--benchmark mrcl` là chuỗi bổ sung riêng. Dùng cùng benchmark khi tải và chạy. Cờ `--download` trên `train` sẽ chuẩn bị phần còn thiếu.

## 5. Chạy MATC và hai đối chứng

Lệnh dưới đây chạy **một lượt MATC**. Có thể thêm `--download` nếu muốn gộp luôn bước tải.

```bash
python run.py train --benchmark icml7 --backbone 7b --method matc --profile fast --seed 42
```

Để lập bảng so sánh, chạy tiếp hai đối chứng trên cùng GPU, giữ nguyên seed, backbone và profile. Mỗi phương pháp bắt đầu từ cùng model gốc và ghi kết quả vào thư mục riêng.

```bash
for method in text recal; do
  python run.py train --benchmark icml7 --backbone 7b --method "$method" --profile fast --seed 42 || break
done
```

| Phương pháp | Câu hỏi kiểm chứng |
|---|---|
| `text` | Học được bao nhiêu nếu chỉ cập nhật Text? |
| `recal` | Khi đã học Text, chỉ dùng Gain và Cost để đề cử Vision có đủ không? |
| `matc` | Thêm đề cử theo độ nhạy của token với ảnh có cải thiện học mới và giữ kiến thức cũ không? |

Nếu cần tiết kiệm thời gian, đổi `--backbone 7b` thành `--backbone 3b` nhất quán cho các lượt so sánh và thay `7b` bằng `3b` trong đường dẫn bên dưới. Mỗi cấu hình mới có thể đặt tên riêng bằng `--output-dir runs/ten-luot`.

## 6. Theo dõi qua SSH và chạy tiếp

Với phiên SSH dài, có thể mở `tmux new -s matc` trước khi chạy train. Trong shell mới, vào thư mục chứa `run.py`, kích hoạt lại môi trường và đặt GPU. Nhấn `Ctrl+B` rồi `D` để tách phiên. Dùng `tmux attach -t matc` để quay lại.

Trong terminal thứ hai, từ thư mục chứa `run.py`, xem log sau khi runner đã nạp model và bắt đầu ghi sự kiện.

```bash
tail -f runs/icml7-7b-matc-fast-s42/events.jsonl
```

Theo dõi `effective_tok_s`, `peak_allocated_gib`, `peak_reserved_gib` và số câu bị cắt `truncated`. Khi tiến trình **đã dừng**, giữ lại thư mục chạy, kích hoạt lại môi trường và thêm `--resume` vào đúng lệnh ban đầu.

```bash
source .venv-v7/bin/activate
export CUDA_VISIBLE_DEVICES=0
python run.py train --benchmark icml7 --backbone 7b --method matc --profile fast --seed 42 --resume
```

Runner lưu tiến độ sau quyết định mở Vision, mỗi 32 bước của chặng sau và khi kết thúc chặng. Nếu ngắt trước khi chọn xong, phần đầu task sẽ chạy lại. Giữ cả `last.pt`, `ticket-*.pt`, `progress.pt` nếu có và `config.json`. Khi chưa có `config.json`, chạy lại lệnh ban đầu không kèm `--resume`.

## 7. Đọc kết quả và in bảng so sánh

`results.json` cập nhật sau mỗi task. Trường `accuracy` của ICML7 hoàn chỉnh có tám hàng và bảy cột. Hàng đầu là điểm ban đầu, bảy hàng sau là điểm sau từng task. Cột theo thứ tự `tasks`. Đoạn sau cũng chạy được khi mới hoàn thành một phương pháp.

```bash
python - <<'PY'
import json
from pathlib import Path

print("Method    AvgAcc      FM   Learn  Forget   ViT mở")
for method in ("text", "recal", "matc"):
    path = Path(f"runs/icml7-7b-{method}-fast-s42/results.json")
    if not path.exists():
        print(method, "chưa có kết quả")
        continue
    r = json.loads(path.read_text())
    if "percent" not in r:
        print(method, "đã xong", len(r["reports"]), "/", len(r["tasks"]), "task")
        continue
    scores = r["percent"]
    values = [scores[k] for k in ("AvgAcc", "FM", "Learn", "Forget")]
    opened = sum(t["winner"] != "text" for t in r["reports"])
    print(f"{method:8}", " ".join(f"{v:7.2f}" for v in values), f"{opened:5}/{len(r['tasks'])}")
PY
```

**AvgAcc** là điểm cuối trung bình. **FM** là chênh lệch giữa điểm cuối và điểm tốt nhất kể từ khi học task, càng gần 0 càng tốt. **Learn** đo mức tăng ngay sau khi học. **Forget** đo mức giảm từ lúc vừa học đến cuối chuỗi trên các task cũ, càng thấp càng tốt. Các chênh lệch được tính theo điểm phần trăm.

Đọc thêm `reports[].winner` và `reports[].opened_parameters`. Nếu MATC luôn chọn `text`, lượt đó chưa cho thấy lợi ích của mở Vision. Nếu thấy nhiều `no_answer_contrast`, kiểm tra tỷ lệ trích được đáp án `extracted` và số câu bị cắt trong log.

## 8. Ước lượng và chạy lịch chính

| Một seed cho MATC | Dự toán chưa tính tải dữ liệu và model |
|---|---:|
| ICML7 · 3B · fast | 1,8–7,3 giờ |
| ICML7 · 7B · fast | 5,4–21,7 giờ |
| ICML7 · 7B · main | 18–73 ngày |

Đây là [ước lượng theo giả định về tốc độ và độ dài câu trả lời](../MATC/README.md), chưa đo trên GPU 96 GB. `fast` giữ 64 bước mỗi task và đánh giá tối đa 128 câu mỗi task. `main` dùng lịch theo số câu học còn lại, ít nhất 64 bước và đánh giá toàn bộ test ở mọi mốc.

Đo một lượt rút ngắn trên đúng GPU định dùng. `--from-run` lấy độ dài và tốc độ trung bình thực từ lượt đo. Geometry3K có thể có phân bố độ dài khác các task còn lại.

```bash
python run.py train --benchmark geometry3k --backbone 7b --profile main \
  --steps 10 --eval-limit 32 --history 8 --output-dir runs/meter-7b
python run.py plan --benchmark icml7 --backbone 7b --profile main --local --from-run runs/meter-7b
```

Khi đã chọn ngân sách, chạy lịch chính bằng lệnh riêng.

```bash
python run.py train --benchmark icml7 --backbone 7b --method matc --profile main --seed 42
```

Đây là giao thức V7 với bước lọc trùng ảnh và [bộ chấm riêng](../MATC/scripts/v7/policy.py). Chưa xác minh split và verifier trùng hoàn toàn với thí nghiệm công bố. Chỉ so điểm giữa các lượt chạy cùng giao thức. Một seed cho phép kiểm tra ban đầu. Kết luận nghiên cứu cần nhiều seed ghép cặp.

## Xử lý lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `python: can't open file 'run.py'` | Kiểm tra `pwd` rồi vào thư mục con `MATC/` trong repo. |
| `Missing .../full/...` | Chạy `data` đúng benchmark và `--data-dir`. Bản `--sample` chỉ dùng cùng `--profile smoke`. |
| `CUDA OOM` | Kiểm tra `nvidia-smi`, dừng tiến trình trùng của chính bạn nếu cần. Giảm `--gen-batch 4 --micro-batch 1` và dùng `--resume` nếu đã có cấu hình. Thay đổi batch có thể đổi chuỗi ngẫu nhiên. |
| `Existing run` hoặc `Incompatible resume settings` | Để tiếp tục, dùng lại cấu hình, checkpoint gốc và đường dẫn output ban đầu. Để thử cấu hình khác, chọn `--output-dir` mới. |
| Thiếu dung lượng | Kiểm tra cả ổ chứa cache model và ổ chứa `runs/`. Khi ghi checkpoint cần đủ chỗ cho cả bản cũ và bản mới. |
