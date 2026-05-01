import os
import warnings
import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
from ultralytics import YOLO

warnings.filterwarnings('ignore')


class VisualVideoPipelineFull:
    def __init__(self, base_path=r"D:\Quân\project\deepfake\dataset"):
        self.base_path = base_path
        self.detector = YOLO("yolov10n-face.pt")  # YOLO face detector
        self.image_transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    # ===============================================================
    # 🎞️ TRÍCH XUẤT FRAME NGẪU NHIÊN (GỐC)
    # ===============================================================
    def extract_frames(self, video_path, num_frames=16, target_size=(128, 128)):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return [], [], []

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_indices = np.linspace(0, frame_count - 1, num_frames, dtype=int)

        frames_bgr = []
        frames_rgb = []
        frames_cropped = []

        last_valid_face = np.zeros((*target_size, 3), dtype=np.uint8)

        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                frame = np.zeros((*target_size, 3), dtype=np.uint8)

            frame_resized = cv2.resize(frame, target_size)
            frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)

            face_crop = self.get_face(frame)
            if face_crop is None:
                face_crop = last_valid_face
            else:
                last_valid_face = face_crop

            frames_bgr.append(frame_resized)
            frames_rgb.append(frame_rgb)
            frames_cropped.append(face_crop)

        cap.release()
        return frames_bgr, frames_rgb, frames_cropped

    # ===============================================================
    # 🎞️ TRÍCH XUẤT TOÀN BỘ FRAME TRONG 1 GIÂY
    # ===============================================================
    def extract_first_second_frames(self, video_path, target_size=(128, 128)):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Không thể mở video: {video_path}")
            return []

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        num_frames = min(fps, frame_count)  # chỉ lấy 1 giây đầu

        frames = []
        for i in range(num_frames):
            ret, frame = cap.read()
            if not ret:
                break
            frame_resized = cv2.resize(frame, target_size)
            frames.append(frame_resized)

        cap.release()
        print(f"✅ Đã trích xuất {len(frames)} frame trong 1 giây đầu (FPS={fps})")
        return frames

    # ===============================================================
    # 🧠 CẮT MẶT TỪ FRAME
    # ===============================================================
    def get_face(self, frame, target_size=(128, 128)):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.detector(frame_rgb, conf=0.25, verbose=False)

        if len(results) == 0 or results[0].boxes is None or len(results[0].boxes.xyxy) == 0:
            return None

        boxes = results[0].boxes.xyxy.cpu().numpy()
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        best_idx = int(np.argmax(areas))
        x1, y1, x2, y2 = boxes[best_idx].astype(int)
        h, w, _ = frame_rgb.shape
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        face_crop = frame_rgb[y1:y2, x1:x2]
        if face_crop.size == 0:
            return None
        face_crop = cv2.resize(face_crop, target_size)
        return face_crop

    # ===============================================================
    # 🖼️ HIỂN THỊ 16x2: ẢNH GỐC VÀ ẢNH SAU CROP
    # ===============================================================
    def show_frames_matrix(self, frames_bgr, frames_cropped, category_name="video"):
        num_frames = len(frames_bgr)
        fig, axes = plt.subplots(2, num_frames, figsize=(num_frames * 2, 5))

        for i in range(num_frames):
            axes[0, i].imshow(cv2.cvtColor(frames_bgr[i], cv2.COLOR_BGR2RGB))
            axes[0, i].axis('off')
            axes[1, i].imshow(frames_cropped[i])
            axes[1, i].axis('off')

        axes[0, 0].set_ylabel("Before Crop", fontsize=12)
        axes[1, 0].set_ylabel("After Crop", fontsize=12)
        plt.suptitle(f"{category_name} | 16 frames: Before vs After Face Crop", fontsize=14)
        plt.tight_layout()
        plt.show()

    # ===============================================================
    # 🖼️ HIỂN THỊ GRID FRAME TRONG 1 GIÂY
    # ===============================================================
    def show_frames_grid(self, frames, cols=8, title="All Frames in 1 Second"):
        rows = int(np.ceil(len(frames) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
        axes = axes.flatten()

        for i, frame in enumerate(frames):
            axes[i].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            axes[i].axis('off')

        for j in range(i + 1, len(axes)):
            axes[j].axis('off')

        plt.suptitle(title, fontsize=14)
        plt.tight_layout()
        plt.show()

    # ===============================================================
    # 🎨 HIỂN THỊ SO SÁNH BGR vs RGB
    # ===============================================================
    def show_bgr_vs_rgb(self, frame_rgb, title="Compare BGR vs RGB"):
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(frame_bgr)
        axes[0].set_title("BGR (màu sai)")
        axes[0].axis('off')
        axes[1].imshow(frame_rgb)
        axes[1].set_title("RGB (đúng màu)")
        axes[1].axis('off')
        plt.suptitle(title, fontsize=14)
        plt.show()

    # ===============================================================
    # 🔬 HIỂN THỊ MA TRẬN CƯỜNG ĐỘ & TRỌNG SỐ
    # ===============================================================
    def show_frame_intensity(self, frame_rgb, title="Frame Intensity Visualization"):
        frame_rgb_f = frame_rgb.astype(np.float32)
        frame_div255 = frame_rgb_f / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        frame_norm = (frame_div255 - mean) / std

        gray_intensity = 0.299 * frame_rgb_f[:, :, 0] + 0.587 * frame_rgb_f[:, :, 1] + 0.114 * frame_rgb_f[:, :, 2]
        gray_small = cv2.resize(gray_intensity, (16, 16), interpolation=cv2.INTER_AREA)

        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        axes[0].imshow(frame_rgb)
        axes[0].set_title("RGB gốc (0–255)")
        axes[0].axis("off")

        axes[1].imshow(frame_div255)
        axes[1].set_title("Sau chia 255 (0–1)")
        axes[1].axis("off")

        norm_disp = (frame_norm - frame_norm.min()) / (frame_norm.max() - frame_norm.min())
        axes[2].imshow(norm_disp)
        axes[2].set_title("Sau chuẩn hóa (mean/std)")
        axes[2].axis("off")

        axes[3].imshow(gray_intensity.astype(np.uint8), cmap='gray')
        axes[3].set_title("Cường độ ánh sáng (Gray)")
        axes[3].axis("off")

        plt.suptitle(title)
        plt.tight_layout()
        plt.show()

    # ===============================================================
    # 🔁 HIỂN THỊ ẢNH GỐC – FLIP – ROTATION
    # ===============================================================
    def show_flip_and_rotation(self, frame_rgb, title="Flip & Rotation"):
        flipped = cv2.flip(frame_rgb, 1)
        h, w = frame_rgb.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), 30, 1.0)
        rotated = cv2.warpAffine(frame_rgb, M, (w, h))

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(frame_rgb)
        axes[0].set_title("Ảnh gốc")
        axes[0].axis("off")

        axes[1].imshow(flipped)
        axes[1].set_title("Flip (Lật ngang)")
        axes[1].axis("off")

        axes[2].imshow(rotated)
        axes[2].set_title("Rotation (Xoay 30°)")
        axes[2].axis("off")

        plt.suptitle(title)
        plt.tight_layout()
        plt.show()


# ===============================================================
# 🚀 MAIN
# ===============================================================
if __name__ == "__main__":
    base_path = r"D:\Quân\project\deepfake\dataset"
    dataset_path = os.path.join(base_path, "FaceForensics++_C23")
    categories = ['original', 'Face2Face', 'FaceSwap', 'NeuralTextures', 'FaceShifter']

    manager = VisualVideoPipelineFull()

    for category in categories:
        cat_path = os.path.join(dataset_path, category)
        files = [f for f in os.listdir(cat_path) if f.endswith(".mp4")]
        if not files:
            continue

        video_path = os.path.join(cat_path, files[0])
        print(f"🎬 Processing: {video_path}")

        # ===========================================================
        # 🟢 PHẦN 1: HIỂN THỊ TOÀN BỘ FRAME TRONG 1 GIÂY ĐẦU
        # ===========================================================
        frames_one_sec = manager.extract_first_second_frames(video_path)
        if frames_one_sec:
            manager.show_frames_grid(frames_one_sec, title=f"{category} - Frames in First Second")

        # ===========================================================
        # 🔵 PHẦN 2: GIỮ NGUYÊN CODE GỐC (16 FRAME, CROP, ...)
        # ===========================================================
        frames_bgr, frames_rgb, frames_cropped = manager.extract_frames(video_path)
        manager.show_frames_matrix(frames_bgr, frames_cropped, category_name=category)
        manager.show_bgr_vs_rgb(frames_cropped[0], title=f"{category} - Face RGB Conversion")
        manager.show_frame_intensity(frames_cropped[0], title=f"{category} - Face Crop Intensity")
        manager.show_flip_and_rotation(frames_cropped[0], title=f"{category} - Flip & Rotation Demo")

        break  # chỉ demo 1 video đầu tiên
