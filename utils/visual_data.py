import matplotlib.pyplot as plt
import pandas as pd
import os
import random
import cv2

class Imblance_final_data:
    def __init__(self):
        self.kaggle_input_path = "D:\Quân\project\deepfake\dataset"

    # --------------------------------------------------------------------------
    def _get_video_info(self, video_path):
        """Trích xuất FPS và duration của video"""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return None, None
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            duration = frame_count / fps if fps > 0 else 0
            cap.release()
            return fps, duration
        except Exception:
            return None, None

    # --------------------------------------------------------------------------
    def _print_dataset_stats(self, stats, dataset_name):
        """Hiển thị tổng số real/fake và biểu đồ tổng cho dataset"""
        if not stats:
            print(f"⚠️ No data found for {dataset_name}")
            return

        df_stats = pd.DataFrame(stats)
        total_real = df_stats[df_stats['label'] == 'real']['count'].sum()
        total_fake = df_stats[df_stats['label'] == 'fake']['count'].sum()

        print("=" * 60)
        print(f"📊 Stats for {dataset_name}")
        print(f"✅ Total items: {total_real + total_fake}")
        print(f"🟩 Total Real: {total_real}")
        print(f"🟥 Total Fake: {total_fake}")
        print(f"⚖️ Ratio (real:fake) = {total_real}:{total_fake}")
        print("=" * 60)

        plt.figure(figsize=(6, 5))
        plt.bar(['Real', 'Fake'], [total_real, total_fake], color=['green', 'red'])
        plt.ylabel('Count')
        plt.title(f"📊 Total Real vs Fake in {dataset_name}")
        plt.tight_layout()
        plt.show()

    # --------------------------------------------------------------------------
    def _print_video_stats(self, processed_data, dataset_name, fps_low=15, fps_high=60, dur_low=1, dur_high=30):
        """Tính toán và hiển thị thống kê FPS và duration"""
        df = pd.DataFrame(processed_data)
        if 'fps' not in df.columns or df['fps'].isna().all():
            print(f"⚠️ No FPS info found for {dataset_name}")
            return

        avg_fps = df['fps'].mean()
        avg_dur = df['duration'].mean()

        low_fps_count = (df['fps'] < fps_low).sum()
        high_fps_count = (df['fps'] > fps_high).sum()
        short_count = (df['duration'] < dur_low).sum()
        long_count = (df['duration'] > dur_high).sum()

        print(f"\n📽️ Video Quality Stats for {dataset_name}")
        print(f"➡️ Avg FPS: {avg_fps:.2f}")
        print(f"➡️ Avg Duration: {avg_dur:.2f} sec")
        print(f"⚠️ FPS too low (<{fps_low}): {low_fps_count}")
        print(f"⚠️ FPS too high (>{fps_high}): {high_fps_count}")
        print(f"⚠️ Too short (<{dur_low}s): {short_count}")
        print(f"⚠️ Too long (>{dur_high}s): {long_count}")

        # Biểu đồ phân bố FPS
        plt.figure(figsize=(8, 4))
        plt.hist(df['fps'].dropna(), bins=20, color='skyblue', edgecolor='black')
        plt.title(f"📈 FPS Distribution ({dataset_name})")
        plt.xlabel('FPS')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.show()

        # Biểu đồ phân bố Duration
        plt.figure(figsize=(8, 4))
        plt.hist(df['duration'].dropna(), bins=20, color='lightcoral', edgecolor='black')
        plt.title(f"⏱️ Duration Distribution ({dataset_name})")
        plt.xlabel('Duration (s)')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.show()

    # --------------------------------------------------------------------------
    def _process_dataset_template(self, dataset_path, categories, dataset_name, real_categories):
        """Mẫu xử lý dùng chung"""
        processed_data = []
        stats = []

        for category in categories:
            category_path = os.path.join(dataset_path, category)
            if os.path.exists(category_path):
                label = 0 if category in real_categories else 1
                files = [f for f in os.listdir(category_path) if f.endswith('.mp4')]
                for video_file in files:
                    video_path = os.path.join(category_path, video_file)
                    fps, duration = self._get_video_info(video_path)
                    processed_data.append({
                        'video_file': video_file,
                        'category': category,
                        'label': label,
                        'video_path': video_path,
                        'fps': fps,
                        'duration': duration
                    })
                stats.append({'category': category, 'label': 'real' if label == 0 else 'fake', 'count': len(files)})

        self._print_dataset_stats(stats, dataset_name)
        self._print_video_stats(processed_data, dataset_name)
        return processed_data

    # --------------------------------------------------------------------------
    def process_ff_c23_dataset(self):
        dataset_path = os.path.join(self.kaggle_input_path, "FaceForensics++_C23")
        categories = ['original', 'Face2Face', 'FaceSwap', 'NeuralTextures', 'FaceShifter']
        return self._process_dataset_template(dataset_path, categories, "FF-C23", ['original'])

    def downsample_videos_by_category(self):
        """
        Giữ lại tối đa 200 video cho 'original' và 100 video cho các category fake.
        Xóa các video còn lại trong thư mục.
        """
        dataset_path = os.path.join(self.kaggle_input_path, "FaceForensics++_C23")
        categories = [
            'original', 'Face2Face', 'FaceSwap',
            'NeuralTextures', 'FaceShifter'
        ]

        # Giới hạn số video mỗi category
        max_videos = {'original': 600}
        for cat in categories:
            if cat not in max_videos:
                max_videos[cat] = 150

        total_removed = 0

        for category in categories:
            cat_path = os.path.join(dataset_path, category)
            if not os.path.exists(cat_path):
                continue

            files = [f for f in os.listdir(cat_path) if f.endswith('.mp4')]
            if len(files) <= max_videos[category]:
                print(f"✅ Category '{category}': {len(files)} video, không cần xóa.")
                continue

            # Chọn video giữ lại
            videos_to_keep = set(random.sample(files, max_videos[category]))

            # Xóa các video không giữ
            removed_count = 0
            for f in files:
                if f not in videos_to_keep:
                    try:
                        os.remove(os.path.join(cat_path, f))
                        removed_count += 1
                    except Exception as e:
                        print(f"⚠️ Không thể xóa {f}: {e}")

            total_removed += removed_count
            print(f"✅ Category '{category}': giữ {max_videos[category]}, xóa {removed_count} video.")

        print(f"⚠️ Tổng số video đã xóa: {total_removed}")


if __name__ == "__main__":
    pre = Imblance_final_data()
    # pre.downsample_videos_by_category()
    pre.process_ff_c23_dataset()