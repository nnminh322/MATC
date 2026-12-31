#!/bin/bash
set -e

echo "=== 1. Cài đặt PyTorch và các công cụ hỗ trợ ==="
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || pip install torch torchvision torchaudio
pip install psutil ninja einops packaging setuptools wheel nltk

echo "=== 2. Cài đặt các thư viện phụ thuộc của CPO ==="
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
pip install -r requirements.txt
pip install deepspeed==0.16.4

echo "=== 3. Tải tài nguyên NLTK punkt_tab ==="
python -c "import nltk, sys, os; d=os.path.join(sys.prefix,'share','nltk_data'); os.makedirs(d,exist_ok=True); nltk.download('punkt_tab',download_dir=d)"

echo "=== 4. Cài đặt Flash-Attention 2 (nếu hỗ trợ GPU/CUDA) ==="
pip install flash-attn==2.8.3 --no-build-isolation || echo ">> Flash-attn không tương thích, hệ thống sẽ tự fallback sang SDPA."

echo "=== Hoàn tất cài đặt môi trường cho CPO / IAT-CL! ==="
