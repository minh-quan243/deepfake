import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve
)
import seaborn as sns

from models.MesoNet_model import TemporalMesoNet
from utils.Load_data import VideoOnlyDataset


# ==============================
# ⚙️ Thiết lập thiết bị
# ==============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Training on device: {device}")


# ========================================
# ⚙️ Load dữ liệu gốc
# ========================================
video_df = pd.read_pickle(r"D:\\Quân\\project\\deepfake\\dataprocess\\video_only.pkl")
print(f"✅ Data loaded: {len(video_df)} samples")
print(video_df['label'].value_counts().rename({0: 'Real', 1: 'Fake'}))

# ========================================
# ⚙️ Chia dữ liệu cân bằng class (Stratified Split)
# ========================================
labels = video_df['label'].values
indices = np.arange(len(video_df))

# Chia train (70%) và phần còn lại (30%)
train_idx, temp_idx, y_train, y_temp = train_test_split(
    indices, labels, test_size=0.3, stratify=labels, random_state=42
)

# Chia phần còn lại thành val (20%) và test (10%) theo tỉ lệ 2:1
val_idx, test_idx, y_val, y_test = train_test_split(
    temp_idx, y_temp, test_size=0.33, stratify=y_temp, random_state=42
)

# ========================================
# 🧠 Tạo Subset dataset
# ========================================
video_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

video_dataset = VideoOnlyDataset(video_df, video_transform=video_transform)
video_train_ds = Subset(video_dataset, train_idx)
video_val_ds = Subset(video_dataset, val_idx)
video_test_ds = Subset(video_dataset, test_idx)

# ========================================
# 📊 Thống kê class cho từng tập
# ========================================
def class_distribution(dataset, indices):
    labels = [dataset[i][1] for i in indices]
    unique, counts = np.unique(labels, return_counts=True)
    return dict(zip(unique, counts))

def print_distribution(name, dist):
    total = sum(dist.values())
    print(f"\n📦 {name} set: total = {total}")
    for k, v in dist.items():
        label_name = "🟩 Real" if k == 0 else "🟥 Fake"
        print(f"   {label_name}: {v} ({v/total:.2%})")

train_dist = class_distribution(video_dataset, train_idx)
val_dist = class_distribution(video_dataset, val_idx)
test_dist = class_distribution(video_dataset, test_idx)

print_distribution("Train", train_dist)
print_distribution("Val", val_dist)
print_distribution("Test", test_dist)

# ========================================
# 🚀 DataLoader
# ========================================

video_train_loader = DataLoader(video_train_ds, batch_size=4, shuffle=True, num_workers=0)
video_val_loader = DataLoader(video_val_ds, batch_size=4, shuffle=False, num_workers=0)
video_test_loader = DataLoader(video_test_ds, batch_size=4, shuffle=False, num_workers=0)

# ==============================
# 🧠 Model + Loss + Optimizer
# ==============================
model = TemporalMesoNet().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-5, weight_decay=1e-5)

best_val_auc = 0.0
save_path = "checkpoints/best_temporal_mesonet.pth"

# Lưu log
history = {
    "train_loss": [],
    "val_loss": [],
    "val_acc": [],
    "val_precision": [],
    "val_recall": [],
    "val_f1": [],
    "val_auc": []
}


# ==============================
# 🔁 Train + Validation Loop
# ==============================
num_epochs = 50

for epoch in range(num_epochs):
    print(f"\n🟢 Epoch [{epoch+1}/{num_epochs}]")

    # ---- TRAIN ----
    model.train()
    train_loss = 0.0
    for videos, labels in tqdm(video_train_loader, desc="Training", ncols=100):
        videos, labels = videos.to(device), labels.to(device).unsqueeze(1)

        optimizer.zero_grad()
        outputs = model(videos)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    avg_train_loss = train_loss / len(video_train_loader)


    # ---- VALIDATION ----
    model.eval()
    val_loss = 0.0
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for videos, labels in tqdm(video_val_loader, desc="Validating", ncols=100):
            videos, labels = videos.to(device), labels.to(device).unsqueeze(1)
            outputs = model(videos)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            preds = torch.sigmoid(outputs).cpu().numpy().flatten()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy().flatten())

    avg_val_loss = val_loss / len(video_val_loader)

    # ---- METRICS ----
    preds_bin = (np.array(all_preds) > 0.5).astype(int)
    labels_np = np.array(all_labels)

    acc = accuracy_score(labels_np, preds_bin)
    precision = precision_score(labels_np, preds_bin, zero_division=0)
    recall = recall_score(labels_np, preds_bin, zero_division=0)
    f1 = f1_score(labels_np, preds_bin, zero_division=0)
    auc = roc_auc_score(labels_np, all_preds) if len(np.unique(labels_np)) > 1 else 0.0

    print(f"📊 Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
    print(f"🏁 Acc: {acc:.4f} | Prec: {precision:.4f} | Rec: {recall:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

    # ---- SAVE BEST MODEL ----
    if auc > best_val_auc:
        best_val_auc = auc
        torch.save(model.state_dict(), save_path)
        print(f"💾 Saved new best model at {save_path} (AUC={auc:.4f})")

    # ---- Lưu log ----
    history["train_loss"].append(avg_train_loss)
    history["val_loss"].append(avg_val_loss)
    history["val_acc"].append(acc)
    history["val_precision"].append(precision)
    history["val_recall"].append(recall)
    history["val_f1"].append(f1)
    history["val_auc"].append(auc)

print("\n✅ Training completed!")
print(f"🏆 Best Validation AUC: {best_val_auc:.4f}")


# ==============================
# 📈 Vẽ biểu đồ
# ==============================
epochs = range(1, num_epochs + 1)

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(epochs, history["train_loss"], label="Train Loss")
plt.plot(epochs, history["val_loss"], label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training & Validation Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs, history["val_auc"], label="Validation AUC", color="orange")
plt.xlabel("Epoch")
plt.ylabel("AUC")
plt.title("Validation ROC-AUC")
plt.legend()

plt.tight_layout()
plt.show()


# ==============================
# 💾 Lưu log ra CSV
# ==============================
log_path = "results/training_log.csv"
pd.DataFrame(history).to_csv(log_path, index=False)
print(f"📝 Saved training log to {log_path}")


# ==============================
# 🧪 Evaluate on Test Set
# ==============================
print("\n🚀 Evaluating on Test Set...")

# Load best model
model.load_state_dict(torch.load(save_path))
model.eval()

test_loss = 0.0
all_labels = []
all_preds = []

with torch.no_grad():
    for videos, labels in tqdm(video_test_loader, desc="Testing", ncols=100):
        videos, labels = videos.to(device), labels.to(device).unsqueeze(1)
        outputs = model(videos)
        loss = criterion(outputs, labels)
        test_loss += loss.item()

        preds = torch.sigmoid(outputs).cpu().numpy().flatten()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy().flatten())

avg_test_loss = test_loss / len(video_test_loader)
preds_bin = (np.array(all_preds) > 0.5).astype(int)
labels_np = np.array(all_labels)

test_acc = accuracy_score(labels_np, preds_bin)
test_precision = precision_score(labels_np, preds_bin, zero_division=0)
test_recall = recall_score(labels_np, preds_bin, zero_division=0)
test_f1 = f1_score(labels_np, preds_bin, zero_division=0)
test_auc = roc_auc_score(labels_np, all_preds) if len(np.unique(labels_np)) > 1 else 0.0

print(f"\n📊 Test Loss: {avg_test_loss:.4f}")
print(f"🏁 Acc: {test_acc:.4f} | Prec: {test_precision:.4f} | Rec: {test_recall:.4f} | F1: {test_f1:.4f} | AUC: {test_auc:.4f}")


# ==============================
# 💾 Lưu kết quả dự đoán Test
# ==============================
results_df = pd.DataFrame({
    "label": all_labels,
    "pred_prob": all_preds,
    "pred_label": preds_bin
})
results_df.to_csv("results/test_predictions.csv", index=False)
print("📝 Saved test predictions to test_predictions.csv")


# ==============================
# 📊 Confusion Matrix + ROC Curve
# ==============================
cm = confusion_matrix(labels_np, preds_bin)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("🧩 Confusion Matrix (Test Set)")
plt.tight_layout()
plt.show()

# Vẽ ROC Curve
fpr, tpr, _ = roc_curve(labels_np, all_preds)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"AUC = {test_auc:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (Test Set)")
plt.legend()
plt.tight_layout()
plt.show()
