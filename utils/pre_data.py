import os, json
import cv2
import torch
import numpy as np
import pandas as pd
import logging
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO
import warnings
warnings.filterwarnings('ignore')


class RobustMultiModalDatasetManager:
    def __init__(self, base_path=r"D:\Quân\project\deepfake\dataset", device=None):
        self.base_path = base_path
        self.processed_data_path = r"D:\Quân\project\deepfake\dataprocess"
        os.makedirs(self.processed_data_path, exist_ok=True)

        # === Logging setup ===
        logging.basicConfig(
            filename=os.path.join(self.processed_data_path, "process_log.txt"),
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s"
        )

        # === Device ===
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🧠 Using device: {self.device}")

        # === YOLOv10 Face Detector ===
        self.detector = YOLO("yolov10n-face.pt")

        # === Image Transform ===
        self.image_transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor()
        ])

    # ===============================================================
    # 💾 CHECKPOINT THEO BATCH (AN TOÀN, TỰ RESUME)
    # ===============================================================
    def save_checkpoint(self, data, batch_idx, prefix="video"):
        try:
            batch_path = os.path.join(self.processed_data_path, f"{prefix}_batch_{batch_idx}.pkl")
            pd.DataFrame(data).to_pickle(batch_path)
            print(f"💾 Saved {prefix} batch {batch_idx} → {batch_path}")
            logging.info(f"Saved {prefix} batch {batch_idx} → {batch_path}")  # <-- thêm đây

            checkpoint_path = os.path.join(self.processed_data_path, f"{prefix}_checkpoint.json")
            with open(checkpoint_path, "w") as f:
                json.dump({"last_batch": batch_idx}, f)
            logging.info(f"Updated checkpoint {checkpoint_path}")
        except Exception as e:
            logging.error(f"Error saving checkpoint (batch {batch_idx}): {e}")

    def load_checkpoint(self, prefix="video"):
        """Đọc checkpoint để biết batch cuối đã xử lý."""
        checkpoint_path = os.path.join(self.processed_data_path, f"{prefix}_checkpoint.json")
        if os.path.exists(checkpoint_path):
            try:
                with open(checkpoint_path, "r") as f:
                    data = json.load(f)
                    print(f"🔁 Resuming from {prefix} batch {data.get('last_batch', -1)}")
                    return data.get("last_batch", -1)
            except Exception as e:
                logging.error(f"Error loading checkpoint: {e}")
        return -1

    def cleanup_memory(self):
        """Dọn sạch RAM và GPU VRAM."""
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    # ===============================================================
    # 🔍 GPU WATCHDOG
    # ===============================================================
    def gpu_watchdog(self, threshold_mb=6000):
        """Theo dõi VRAM — nếu vượt ngưỡng thì reload model để tránh crash."""
        if torch.cuda.is_available():
            mem = torch.cuda.memory_allocated() / (1024 ** 2)
            if mem > threshold_mb:
                print(f"⚠️ GPU memory {mem:.1f} MB > {threshold_mb} MB → reloading YOLO model...")
                del self.detector
                self.cleanup_memory()
                self.detector = YOLO("yolov10n-face.pt").to(self.device)

    # ===============================================================
    # 🎥 VIDEO: LẤY FACE FRAME
    # ===============================================================
    def get_face_frame(self, cap, frame_idx, target_size=(128, 128)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            return None, None

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.detector(frame_rgb, conf=0.25, verbose=False)

        if len(results) == 0 or results[0].boxes is None or len(results[0].boxes.xyxy) == 0:
            return None, None

        boxes = results[0].boxes.xyxy.cpu().numpy()
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        best_idx = int(np.argmax(areas))
        x1, y1, x2, y2 = boxes[best_idx].astype(int)

        h, w, _ = frame_rgb.shape
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        face_crop = frame_rgb[y1:y2, x1:x2]
        if face_crop.size == 0:
            return None, None

        face_crop = cv2.resize(face_crop, target_size)
        bbox = (x2 - x1, y2 - y1)
        return face_crop, bbox

    def extract_faces_from_video(self, video_path, num_frames=16, target_size=(128, 128), search_range=5):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return [], []

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count < num_frames:
            cap.release()
            return [], []

        frame_indices = np.linspace(0, frame_count - 1, num_frames, dtype=int)
        faces, bbox_stats = [], []

        last_valid_face, last_valid_bbox = None, None

        for idx in frame_indices:
            face, bbox = self.get_face_frame(cap, idx, target_size)

            # Nếu không tìm thấy mặt, thử tìm quanh frame hiện tại
            if face is None:
                found = False
                for offset in range(1, search_range + 1):
                    for new_idx in [idx - offset, idx + offset]:
                        if 0 <= new_idx < frame_count:
                            face, bbox = self.get_face_frame(cap, new_idx, target_size)
                            if face is not None:
                                found = True
                                break
                    if found:
                        break

            # Nếu vẫn không có, dùng lại frame gần nhất có face
            if face is None:
                if last_valid_face is not None:
                    face = last_valid_face
                    bbox = last_valid_bbox
                else:
                    # Nếu đầu video không có mặt nào cả, tạo frame đen
                    face = np.zeros((*target_size, 3), dtype=np.uint8)
                    bbox = (0, 0)

            # Cập nhật danh sách
            faces.append(face)
            bbox_stats.append(bbox)

            # Lưu lại frame valid gần nhất
            last_valid_face, last_valid_bbox = face, bbox

        cap.release()
        return faces, bbox_stats

    # ===============================================================
    # 📽️ XỬ LÝ CHỈ VIDEO (FACE FRAMES)
    # ===============================================================
    def process_video_only(self, num_frames=16, batch_size=4800):  # batch_size = số frame / batch
        print("🎥 Processing only video frames (faces)...")
        dataset_path = os.path.join(self.base_path, "FaceForensics++_C23")
        categories = ['original', 'Face2Face', 'FaceSwap', 'NeuralTextures', 'FaceShifter']

        # Resume từ checkpoint
        last_batch = self.load_checkpoint(prefix="video")
        batch_idx = last_batch + 1

        video_count = 0  # số video đã xử lý
        frame_count = 0  # số frame đã thu thập
        video_data = []

        for category in categories:
            cat_path = os.path.join(dataset_path, category)
            if not os.path.exists(cat_path):
                continue

            label = 0 if category == 'original' else 1

            for file in os.listdir(cat_path):
                if not file.endswith(".mp4"):
                    continue

                video_count += 1
                # Resume logic vẫn theo số video
                if video_count <= batch_idx * 100:  # giả sử mỗi batch cũ ~100 video, tùy bạn chỉnh
                    continue

                video_path = os.path.join(cat_path, file)

                try:
                    with torch.no_grad():
                        faces, bbox_stats = self.extract_faces_from_video(video_path, num_frames)
                    if not faces:
                        continue

                    for i, face in enumerate(faces):
                        tensor = self.image_transform(Image.fromarray(face))
                        video_data.append({
                            'video_file': file,
                            'category': category,
                            'label': label,
                            'frame_idx': i,
                            'face': tensor
                        })
                        frame_count += 1

                    # 🔹 Khi đủ số frame cho 1 batch -> save
                    if frame_count >= batch_size:
                        self.save_checkpoint(video_data, batch_idx, prefix="video")
                        print(f"✅ Saved {frame_count} frames in batch {batch_idx}")
                        video_data.clear()
                        frame_count = 0
                        batch_idx += 1
                        self.cleanup_memory()

                except Exception as e:
                    logging.error(f"Error processing video {file}: {e}")

                del faces
                self.cleanup_memory()

        # Lưu phần còn lại
        if video_data:
            self.save_checkpoint(video_data, batch_idx, prefix="video")

        print("✅ All videos processed & checkpointed (each face = 1 row).")

if __name__ == "__main__":
    manager = RobustMultiModalDatasetManager()
    video_data = manager.process_video_only(num_frames=16)