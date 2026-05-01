import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import timm
from transformers import Wav2Vec2Model

# ============================================================
# 🎥 Video Encoder
# ============================================================
class VideoEncoder(nn.Module):
    def __init__(self, embed_dim=256):
        super(VideoEncoder, self).__init__()
        # Dùng ResNet18 pretrained để trích đặc trưng frame
        base_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.feature_extractor = nn.Sequential(*list(base_model.children())[:-2])  # bỏ FC, pooling

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, embed_dim)

    def forward(self, x):
        """
        x: (B, T, C, H, W)
        """
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        features = self.feature_extractor(x)  # (B*T, 512, h, w)
        features = self.pool(features).view(B, T, 512)
        features = features.mean(dim=1)  # trung bình theo thời gian
        return self.fc(features)  # (B, embed_dim)

# ============================================================
# 🎧 Audio Encoder
# ============================================================
class AudioEncoder(nn.Module):
    def __init__(self, embed_dim=256):
        super(AudioEncoder, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, embed_dim)

    def forward(self, x):
        """
        x: (B, 1, n_mels, T)
        """
        x = self.conv(x)
        x = self.pool(x).view(x.size(0), -1)
        return self.fc(x)

# ============================================================
# 🔗 Fusion Head
# ============================================================
class FusionHead(nn.Module):
    def __init__(self, embed_dim=256, num_classes=2):
        super(FusionHead, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, video_feat, audio_feat):
        fused = torch.cat([video_feat, audio_feat], dim=1)
        return self.classifier(fused)

# ============================================================
# 🧠 Full Fusion Model
# ============================================================
class MultiModalDeepfakeModel(nn.Module):
    def __init__(self, embed_dim=256, num_classes=2):
        super().__init__()

        # === Visual ===
        self.appearance = timm.create_model("efficientnet_b0", pretrained=True, num_classes=0)
        self.temporal = nn.LSTM(input_size=1280, hidden_size=512, batch_first=True)
        self.freq_fc = nn.Linear(512, 256)

        # === Audio ===
        self.wav2vec = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")
        self.prosody_fc = nn.Linear(20, 128)  # handcrafted prosody features

        # === Fusion ===
        self.fusion_attn = nn.MultiheadAttention(embed_dim=512, num_heads=8)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
        )

    def forward(self, video_frames, audio_waveform, prosody_feats=None):
        # 1️⃣ Visual
        B, T, C, H, W = video_frames.shape
        frame_feats = []
        for t in range(T):
            feat = self.appearance(video_frames[:, t])
            frame_feats.append(feat)
        frame_feats = torch.stack(frame_feats, dim=1)
        temporal_out, _ = self.temporal(frame_feats)
        freq_feats = torch.fft.fft2(temporal_out.mean(dim=1)).real
        freq_feats = self.freq_fc(freq_feats)

        # 2️⃣ Audio
        audio_feat = self.wav2vec(audio_waveform).last_hidden_state.mean(dim=1)
        prosody_feat = self.prosody_fc(prosody_feats)
        audio_combined = torch.cat([audio_feat, prosody_feat], dim=1)

        # 3️⃣ Fusion
        fusion_in = torch.stack([freq_feats, audio_combined], dim=0)
        fusion_out, _ = self.fusion_attn(fusion_in, fusion_in, fusion_in)
        fused = fusion_out.mean(dim=0)

        # 4️⃣ Classification
        return self.classifier(fused)

