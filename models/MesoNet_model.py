# ===========================================================
# 📦 IMPORTS
# ===========================================================
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, Subset
from torchvision import transforms
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve
)
import seaborn as sns
import os

# ===========================================================
# 🧩 MODEL DEFINITION – MesoInception4 for Image Detection
# ===========================================================
class InceptionModule(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 4, kernel_size=1),
            nn.BatchNorm2d(out_channels // 4),
            nn.ReLU(inplace=True)
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels // 4),
            nn.ReLU(inplace=True)
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 4, kernel_size=5, padding=2),
            nn.BatchNorm2d(out_channels // 4),
            nn.ReLU(inplace=True)
        )
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(3, stride=1, padding=1),
            nn.Conv2d(in_channels, out_channels // 4, kernel_size=1),
            nn.BatchNorm2d(out_channels // 4),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return torch.cat([
            self.branch1(x),
            self.branch2(x),
            self.branch3(x),
            self.branch4(x)
        ], dim=1)


class MesoInception4Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = InceptionModule(3, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.layer2 = InceptionModule(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.layer4 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.global_pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        x = self.pool1(self.layer1(x))
        x = self.pool2(self.layer2(x))
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.global_pool(x)
        return x.view(x.size(0), -1)


class MesoInception4Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = MesoInception4Backbone()
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.fc(self.backbone(x))

# ===========================================================
# 🧾 LOAD DATASET
# ===========================================================
from utils.Load_data import VideoOnlyDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Device: {device}")

video_df = pd.read_pickle(r"D:\\Quân\\project\\deepfake\\dataprocess\\video_only.pkl")
video_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])
video_dataset = VideoOnlyDataset(video_df, video_transform=video_transform)

# ===========================================================
# 🔹 4D → 3D Frames
# ===========================================================
all_frames, all_labels = [], []
print("🧩 Converting video tensors (T,C,H,W) → (C,H,W)...")
for video_tensor, label in tqdm(video_dataset, total=len(video_dataset)):
    for frame in video_tensor:
        all_frames.append(frame)
        all_labels.append(label)

all_frames = torch.stack(all_frames)
all_labels = torch.tensor(all_labels, dtype=torch.float32)
print(f"✅ Done! Total frames: {len(all_frames)}, shape: {all_frames.shape}")

# ===========================================================
# 📊 PHÂN BỐ REAL / FAKE
# ===========================================================
label_counts = pd.Series(all_labels.numpy()).value_counts().sort_index()
plt.figure(figsize=(5,4))
sns.barplot(x=["Real(0)", "Fake(1)"], y=label_counts.values, palette="mako")
plt.title("📊 Phân bố Real/Fake trong Dataset")
plt.ylabel("Số lượng ảnh")
plt.show()
print(f"🔹 Real: {int(label_counts.get(0,0))}, 🔹 Fake: {int(label_counts.get(1,0))}")

# ===========================================================
# 🔹 Split Dataset
# ===========================================================
idx = torch.arange(len(all_frames))
train_idx, temp_idx, y_train, y_temp = train_test_split(
    idx, all_labels.numpy(), test_size=0.3, stratify=all_labels.numpy(), random_state=42
)
val_idx, test_idx, y_val, y_test = train_test_split(
    temp_idx, y_temp, test_size=0.33, stratify=y_temp, random_state=42
)

dataset = TensorDataset(all_frames, all_labels)
train_ds = Subset(dataset, train_idx)
val_ds = Subset(dataset, val_idx)
test_ds = Subset(dataset, test_idx)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

# ===========================================================
# ⚙️ TRAINING
# ===========================================================
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("results", exist_ok=True)

model = MesoInception4Classifier().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)

num_epochs = 50
best_model_info = {"metric": None, "value": -1, "path": None}
history = []

# ===========================================================
# 🚀 TRAIN LOOP (CHỈ LƯU MODEL TỐT NHẤT THEO ACC, PREC, REC)
# ===========================================================
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", ncols=100):
        imgs, labels = imgs.to(device), labels.to(device).unsqueeze(1)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    train_loss = total_loss / len(train_loader)

    # Validation
    model.eval()
    val_loss, preds, gts = 0, [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device).unsqueeze(1)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            preds.extend(torch.sigmoid(outputs).cpu().numpy().flatten())
            gts.extend(labels.cpu().numpy().flatten())

    val_loss /= len(val_loader)
    preds_bin = (np.array(preds) > 0.5).astype(int)
    acc = accuracy_score(gts, preds_bin)
    prec = precision_score(gts, preds_bin, zero_division=0)
    rec = recall_score(gts, preds_bin, zero_division=0)
    f1 = f1_score(gts, preds_bin, zero_division=0)
    auc = roc_auc_score(gts, preds) if len(np.unique(gts)) > 1 else 0

    print(f"\n📊 Epoch {epoch+1}: Train {train_loss:.4f} | Val {val_loss:.4f} | "
          f"Acc {acc:.4f} | Prec {prec:.4f} | Rec {rec:.4f} | F1 {f1:.4f} | AUC {auc:.4f}")

    metrics = {"epoch": epoch+1, "train_loss": train_loss, "val_loss": val_loss,
               "acc": acc, "prec": prec, "rec": rec, "f1": f1, "auc": auc}
    history.append(metrics)

    scores = {"Auc": auc}
    for metric, value in scores.items():
        if value > best_model_info["value"]:
            best_model_info = {
                "metric": metric,
                "value": value,
                "path": f"checkpoints/best_mesoinception4_{metric}.pth",
                "stats": metrics  # lưu lại toàn bộ thông số của epoch tốt nhất
            }
            torch.save(model.state_dict(), best_model_info["path"])
            print(f"💾 Saved new best model ({metric}: {value:.4f})")

# ===========================================================
# 🏆 MODEL TỐT NHẤT – HIỂN THỊ TOÀN BỘ CHỈ SỐ
# ===========================================================
print("\n🏆 MODEL TỐT NHẤT:")
print(f"🔹 Tiêu chí chọn: {best_model_info['metric']}")
print(f"🔹 Giá trị tốt nhất: {best_model_info['value']:.4f}")
print(f"🔹 Lưu tại: {best_model_info['path']}")
print("\n📈 Các thông số tại epoch tốt nhất:")
for k, v in best_model_info["stats"].items():
    if k != "epoch":
        print(f"   {k:<12}: {v:.4f}")
print(f"🕒 Epoch tốt nhất: {best_model_info['stats']['epoch']}")

# ===========================================================
# 📈 TRAINING CURVES
# ===========================================================
h = pd.DataFrame(history)
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(h["train_loss"], label="Train Loss")
plt.plot(h["val_loss"], label="Val Loss")
plt.legend(); plt.title("Loss")
plt.subplot(1,2,2)
plt.plot(h["auc"], label="AUC")
plt.plot(h["acc"], label="Accuracy")
plt.plot(h["f1"], label="F1")
plt.legend(); plt.title("Validation Metrics")
plt.tight_layout(); plt.show()

# ===========================================================
# 🧪 TEST & VISUALIZATION
# ===========================================================
print("\n🚀 Evaluating best model...")
model.load_state_dict(torch.load(best_model_info["path"]))
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for imgs, labels in tqdm(test_loader, desc="Testing", ncols=100):
        imgs, labels = imgs.to(device), labels.to(device).unsqueeze(1)
        outputs = model(imgs)
        all_preds.extend(torch.sigmoid(outputs).cpu().numpy().flatten())
        all_labels.extend(labels.cpu().numpy().flatten())

preds_bin = (np.array(all_preds) > 0.5).astype(int)
acc = accuracy_score(all_labels, preds_bin)
prec = precision_score(all_labels, preds_bin, zero_division=0)
rec = recall_score(all_labels, preds_bin, zero_division=0)
f1 = f1_score(all_labels, preds_bin, zero_division=0)
auc = roc_auc_score(all_labels, all_preds)
print(f"\n📊 Test Results | Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

# Confusion Matrix
cm = confusion_matrix(all_labels, preds_bin)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="crest", cbar=False)
plt.title("Confusion Matrix (Test Set)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# ROC Curve
fpr, tpr, _ = roc_curve(all_labels, all_preds)
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"AUC={auc:.4f}")
plt.plot([0,1],[0,1],'--',color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(); plt.title("ROC Curve (Test Set)")
plt.show()
