import os
import glob
import zipfile
import tarfile
from huggingface_hub import snapshot_download

def download_all():
    print("=== 1. Tải Model Qwen3-VL-2B-Instruct ===")
    model_dir = os.path.abspath("./models/Qwen3-VL-2B-Instruct")
    snapshot_download("Qwen/Qwen3-VL-2B-Instruct", local_dir=model_dir)
    print(f"✅ Model đã lưu tại: {model_dir}")

    print("\n=== 2. Tải Dataset MaolinLuo/MRCL ===")
    data_dir = os.path.abspath("./data/MRCL")
    snapshot_download("MaolinLuo/MRCL", repo_type="dataset", local_dir=data_dir)
    print(f"✅ Dataset đã lưu tại: {data_dir}")

    print("\n=== 3. Giải nén dữ liệu ảnh nếu có ===")
    archives = glob.glob(f"{data_dir}/**/*.zip", recursive=True) + glob.glob(f"{data_dir}/**/*.tar*", recursive=True)
    for a in archives:
        marker = a + ".extracted"
        if not os.path.exists(marker):
            print(f"-> Đang giải nén: {os.path.basename(a)}...")
            if a.endswith(".zip"):
                with zipfile.ZipFile(a) as z:
                    z.extractall(os.path.dirname(a))
            else:
                with tarfile.open(a) as t:
                    t.extractall(os.path.dirname(a))
            open(marker, "w").close()

    print("\n🎉 Dữ liệu và Model đã sẵn sàng để train!")

if __name__ == "__main__":
    download_all()
