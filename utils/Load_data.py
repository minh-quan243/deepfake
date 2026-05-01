import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

# ===============================================================
# 🖼️ DATASET CHO FILE PKL MỚI (MỖI HÀNG = 1 FACE)
# ===============================================================
class FaceFrameDataset(Dataset):
    def __init__(self, dataframe, image_transform=None):
        self.data = dataframe.reset_index(drop=True)
        self.image_transform = image_transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data.iloc[idx]
        label = torch.tensor(item["label"], dtype=torch.float32)

        # ✅ Mỗi hàng giờ chỉ có 1 ảnh face (tensor hoặc ndarray)
        face_data = item["face"]

        # Nếu face là tensor (đã được transform trước)
        if isinstance(face_data, torch.Tensor):
            face_tensor = face_data.float()

        # Nếu face là numpy array (RGB)
        elif isinstance(face_data, (list, tuple)):
            face_data = torch.tensor(face_data, dtype=torch.float32)
            face_tensor = face_data.permute(2, 0, 1)  # HWC → CHW

        elif isinstance(face_data, Image.Image):
            face_tensor = transforms.ToTensor()(face_data)

        else:
            face = Image.fromarray(face_data.copy())
            if self.image_transform:
                face_tensor = self.image_transform(face)
            else:
                face_tensor = transforms.ToTensor()(face)

        return face_tensor, label
