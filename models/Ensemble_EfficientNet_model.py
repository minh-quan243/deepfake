import os
import torch
import torch.nn as nn
from torch.nn import SiLU
from torchvision import transforms
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset, DataLoader, TensorDataset
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
import timm
from utils.Load_data import VideoOnlyDataset

# ===========================================================
# ⚙️ CONFIG
# ===========================================================
BATCH_SIZE = 8
IMG_SIZE = 128
NUM_EPOCHS = 5
LR = 1e-4
WEIGHT_DECAY = 1e-5
MODEL_NAMES = ["efficientnet_b0", "efficientnet_b2"]  # ✅ đổi sang EfficientNet
CHECKPOINT_DIR = "checkpoints"
RESULTS_DIR = "results"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Training on device: {device}")

# ===========================================================
# 🧾 LOAD VIDEO DATASET & CONVERT FRAMES
# ===========================================================
video_df = pd.read_pickle(r"D:\\Quân\\project\\deepfake\\dataprocess\\video_only.pkl")
video_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])
video_dataset = VideoOnlyDataset(video_df, video_transform=video_transform)

print("🧩 Converting video tensors (T,C,H,W) → (C,H,W)...")
all_frames, all_labels = [], []
for video_tensor, label in tqdm(video_dataset, total=len(video_dataset)):
    for frame in video_tensor:
        all_frames.append(frame)
        all_labels.append(label)
all_frames = torch.stack(all_frames)
all_labels = torch.tensor(all_labels, dtype=torch.float32)
print(f"✅ Done! Total frames: {len(all_frames)}, shape: {all_frames.shape}")

# ===========================================================
# 📊 DATA DISTRIBUTION (REAL/FAKE)
# ===========================================================
label_counts = pd.Series(all_labels.numpy()).value_counts().sort_index()
plt.figure(figsize=(5,4))
sns.barplot(x=["Real(0)", "Fake(1)"], y=label_counts.values, palette="mako")
plt.title("📊 Phân bố Real/Fake trong Dataset")
plt.ylabel("Số lượng ảnh")
plt.show()
print(f"🔹 Real: {int(label_counts.get(0,0))}, 🔹 Fake: {int(label_counts.get(1,0))}")

# ===========================================================
# 🔹 SPLIT DATASET
# ===========================================================
indices = np.arange(len(all_frames))
train_idx, temp_idx, y_train, y_temp = train_test_split(
    indices, all_labels.numpy(), test_size=0.3, stratify=all_labels.numpy(), random_state=42
)
val_idx, test_idx, y_val, y_test = train_test_split(
    temp_idx, y_temp, test_size=0.33, stratify=y_temp, random_state=42
)

dataset = TensorDataset(all_frames, all_labels)
train_ds = Subset(dataset, train_idx)
val_ds = Subset(dataset, val_idx)
test_ds = Subset(dataset, test_idx)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

# ===========================================================
# 🧠 MODEL: WEIGHTED ENSEMBLE EFFICIENTNET
# ===========================================================
def create_efficientnet_feature_extractor(model_name="efficientnet_b0"):
    backbone = timm.create_model(model_name, pretrained=True, features_only=True)
    feat_dim = backbone.feature_info.channels()[-1]

    class Wrapper(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone
            self.pool = nn.AdaptiveAvgPool2d((1,1))
            self.flatten = nn.Flatten()

        def forward(self, x):
            feats = self.backbone(x)
            if isinstance(feats, (list, tuple)):
                feats = feats[-1]
            feats = self.pool(feats)
            feats = self.flatten(feats)
            return feats

    return Wrapper(backbone), feat_dim

class WeightedEnsembleEfficientNet(nn.Module):
    def __init__(self, model_names=MODEL_NAMES):
        super().__init__()
        self.models = nn.ModuleList()
        self.proj = nn.ModuleList()
        self.weights = nn.Parameter(torch.ones(len(model_names)))  # ✅ learnable weights

        for name in model_names:
            m, dim = create_efficientnet_feature_extractor(name)
            self.models.append(m)
            self.proj.append(nn.Linear(dim, 512))  # unify to 512-d

        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        outs = []
        for i, m in enumerate(self.models):
            f = m(x)
            f = self.proj[i](f)
            outs.append(f)

        outs = torch.stack(outs, dim=0)  # (n_models, batch, 512)
        weights = torch.softmax(self.weights, dim=0).view(-1, 1, 1)
        f = (weights * outs).sum(dim=0)  # weighted avg features
        return self.fc(f)

# ===========================================================
# ⚙️ TRAINING SETUP
# ===========================================================
model = WeightedEnsembleEfficientNet().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

best_model_info = {"metric": "AUC", "value": -1, "path": None, "stats": None}
history = []

# ===========================================================
# 🚀 TRAIN LOOP
# ===========================================================
for epoch in range(NUM_EPOCHS):
    print(f"\n🟢 Epoch [{epoch+1}/{NUM_EPOCHS}]")
    model.train()
    train_loss = 0.0
    for imgs, labels in tqdm(train_loader, ncols=100):
        imgs, labels = imgs.to(device), labels.to(device).unsqueeze(1)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    train_loss /= len(train_loader)

    # Validation
    model.eval()
    val_loss, preds, gts = 0, [], []
    with torch.no_grad():
        for imgs, labels in tqdm(val_loader, ncols=100):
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

    metrics = {"epoch": epoch+1, "train_loss": train_loss, "val_loss": val_loss,
               "acc": acc, "prec": prec, "rec": rec, "f1": f1, "auc": auc}
    history.append(metrics)

    print(f"📊 Train {train_loss:.4f} | Val {val_loss:.4f} | Acc {acc:.4f} | Prec {prec:.4f} | Rec {rec:.4f} | F1 {f1:.4f} | AUC {auc:.4f}")

    if auc > best_model_info["value"]:
        best_model_info = {"metric": "AUC", "value": auc,
                           "path": os.path.join(CHECKPOINT_DIR, "best_weighted_efficientnet_AUC.pth"),
                           "stats": metrics}
        torch.save(model.state_dict(), best_model_info["path"])
        print(f"💾 Saved new best model (AUC: {auc:.4f})")

# ===========================================================
# 🏆 MODEL TỐT NHẤT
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
# 🧪 TEST EVALUATION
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

pd.DataFrame(history).to_csv(os.path.join(RESULTS_DIR, "weighted_efficientnet_training_log.csv"), index=False)
print(f"📝 Training log saved to {os.path.join(RESULTS_DIR, 'weighted_efficientnet_training_log.csv')}")
