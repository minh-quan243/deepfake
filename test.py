import pandas as pd
import glob
import os

# ✅ Dùng raw string để tránh lỗi escape ký tự (\Q, \n, v.v.)
path = r"D:\Quân\project\deepfake\dataprocess"

# ✅ Lấy danh sách file batch, sắp xếp theo tên
files = sorted(glob.glob(os.path.join(path, "video_batch_*.pkl")))

# ✅ Kiểm tra có file nào không
if not files:
    raise FileNotFoundError(f"Không tìm thấy file batch trong {path}")

print(f"🔍 Tìm thấy {len(files)} file batch. Đang ghép...")

# ✅ Ghép các file lại thành 1 DataFrame lớn
df = pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)

print(f"✅ Ghép xong: {df.shape[0]} dòng, {df.shape[1]} cột")

# ✅ Lưu lại thành 1 file duy nhất
output_path = os.path.join(path, "video_only.pkl")
df.to_pickle(output_path)

print(f"💾 Đã lưu file tổng hợp → {output_path}")