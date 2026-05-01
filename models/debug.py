import os
import torch
import torch.nn as nn
from torchvision import transforms
import pandas as pd
import timm
from utils.Load_data import VideoOnlyDataset

# ===========================================================
# ⚙️ CONFIG
# ===========================================================
BATCH_SIZE = 2
IMG_SIZE = 128
MODEL_NAMES = ["efficientnet_b0", "efficientnet_b2"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Device: {device}")

# ===========================================================
# 🧾 LOAD DATA
# ===========================================================
video_df = pd.read_pickle(r"D:\\Quân\\project\\deepfake\\dataprocess\\video_only.pkl")
video_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])
video_dataset = VideoOnlyDataset(video_df, video_transform=video_transform)

# Lấy 1 batch nhỏ để debug
frames, labels = [], []
for i, (video_tensor, label) in enumerate(video_dataset):
    for frame in video_tensor:
        frames.append(frame)
        labels.append(label)
    if len(frames) >= BATCH_SIZE:
        break

frames = torch.stack(frames[:BATCH_SIZE])
labels = torch.tensor(labels[:BATCH_SIZE], dtype=torch.float32)
print(f"✅ Loaded sample batch: {frames.shape}")

# ===========================================================
# 🧩 MODEL
# ===========================================================
def create_efficientnet_feature_extractor(model_name="efficientnet_b0"):
    backbone = timm.create_model(model_name, pretrained=True, features_only=True)
    feat_dim = backbone.feature_info.channels()[-1]

    class Wrapper(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.flatten = nn.Flatten()

        def forward(self, x):
            feats = self.backbone(x)
            if isinstance(feats, (list, tuple)):
                feats = feats[-1]
            pooled = self.pool(feats)
            flattened = self.flatten(pooled)
            return flattened

    return Wrapper(backbone), feat_dim


class WeightedEnsembleEfficientNet(nn.Module):
    def __init__(self, model_names=MODEL_NAMES, dropout_rate=0.4):
        super().__init__()
        self.models = nn.ModuleList()
        self.proj = nn.ModuleList()
        self.weights = nn.Parameter(torch.ones(len(model_names)))

        for name in model_names:
            m, dim = create_efficientnet_feature_extractor(name)
            self.models.append(m)
            self.proj.append(nn.Sequential(
                nn.Linear(dim, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate)
            ))

        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        outs = []
        for i, m in enumerate(self.models):
            f = m(x)
            f = self.proj[i](f)
            outs.append(f)
        outs = torch.stack(outs, dim=0)
        weights = torch.softmax(self.weights, dim=0).view(-1, 1, 1)
        f = (weights * outs).sum(dim=0)
        out = self.fc(f)
        return out


# ===========================================================
# 🧠 CHẠY 1 BATCH VÀ IN MA TRẬN TRỌNG SỐ
# ===========================================================
model = WeightedEnsembleEfficientNet().to(device)
model.eval()

# Forward 1 batch
frames = frames.to(device)
with torch.no_grad():
    outputs = model(frames)

print("\n✅ Forward pass done.")
print(f"🔹 Output logits: {outputs.shape}\n")

# ===========================================================
# 🧾 IN MA TRẬN TRỌNG SỐ CHI TIẾT
# ===========================================================
print("🎯 ====== MODEL WEIGHTS SUMMARY ======")

# 1️⃣ Trọng số học được giữa các backbone
print("\n🔹 Ensemble Weights (Softmax):")
soft_weights = torch.softmax(model.weights, dim=0).detach().cpu().numpy()
for name, w in zip(MODEL_NAMES, soft_weights):
    print(f"   {name}: {float(w):.4f}")

# 2️⃣ Các lớp projection (Linear)
for i, proj in enumerate(model.proj):
    linear_layer = proj[0]
    w = linear_layer.weight.detach().cpu().numpy()
    b = linear_layer.bias.detach().cpu().numpy()
    print(f"\n🔸 Projection Layer [{MODEL_NAMES[i]}]")
    print(f"   Weight shape: {w.shape}")
    print(f"   Bias shape:   {b.shape}")
    print(f"   Weight mean: {w.mean():.6f}, std: {w.std():.6f}")
    print(f"   Bias mean:   {b.mean():.6f}, std: {b.std():.6f}")
    print("   Sample weights (5x5):")
    print(w[:5, :5])

# 3️⃣ Các lớp fully-connected cuối cùng
print("\n🔹 Fully Connected (Classifier) Layers:")
for idx, layer in enumerate(model.fc):
    if isinstance(layer, nn.Linear):
        w = layer.weight.detach().cpu().numpy()
        b = layer.bias.detach().cpu().numpy()
        print(f"\n   FC[{idx}] — Linear({layer.in_features}->{layer.out_features})")
        print(f"      Weight mean: {w.mean():.6f}, std: {w.std():.6f}")
        print(f"      Bias mean:   {b.mean():.6f}, std: {b.std():.6f}")
        print(f"      Sample weights (5x5):\n{w[:5, :5]}")

print("\n✅ All weight matrices displayed.")
