import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os, time, random
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, roc_curve, confusion_matrix

class DeepfakeTrainer:
    def __init__(self,
                 model,
                 optimizer,
                 criterion,
                 train_loader=None,
                 val_loader=None,
                 video_loader=None,
                 audio_loader=None,
                 val_video_loader=None,
                 val_audio_loader=None,
                 device='cuda',
                 log_dir='runs/deepfake',
                 ckpt_dir='checkpoints',
                 patience=10,
                 min_delta=1e-3):

        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion

        # Accept either fusion loaders (train_loader/val_loader) OR separate video/audio loaders
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.video_loader = video_loader
        self.audio_loader = audio_loader
        self.val_video_loader = val_video_loader
        self.val_audio_loader = val_audio_loader

        self.device = device
        self.patience = patience
        self.min_delta = min_delta

        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(ckpt_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir)
        self.ckpt_dir = ckpt_dir

        self.best_auc = 0.0
        self.patience_counter = 0
        self.prev_params = {n: p.clone().detach() for n, p in model.named_parameters() if p.requires_grad}

        # Activation hooks
        self.activations = {}
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                module.register_forward_hook(self._save_activation(name))

        self.print_model_stats()

    # ---------------- Metric utilities ----------------
    def compute_eer(self, labels, scores):
        fpr, tpr, _ = roc_curve(labels, scores)
        fnr = 1 - tpr
        idx = np.nanargmin(np.abs(fpr - fnr))
        return float((fpr[idx] + fnr[idx]) / 2.0)

    def fpr_at_tpr(self, labels, scores, target_tpr=0.95):
        fpr, tpr, _ = roc_curve(labels, scores)
        mask = tpr >= target_tpr
        return float(np.min(fpr[mask])) if mask.any() else float("nan")

    def evaluate_metrics(self, labels, scores):
        auc = float(roc_auc_score(labels, scores))
        fpr, tpr, thr = roc_curve(labels, scores)
        threshold = thr[np.argmax(tpr - fpr)]
        preds = (scores >= threshold).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary', zero_division=0)
        cm = confusion_matrix(labels, preds)
        eer = self.compute_eer(labels, scores)
        fpr95 = self.fpr_at_tpr(labels, scores)
        return {
            "AUC": auc, "Precision": float(precision),
            "Recall": float(recall), "F1": float(f1),
            "EER": eer, "FPR@TPR=0.95": fpr95,
            "Threshold": float(threshold),
            "ConfusionMatrix": cm.tolist()
        }

    # ---------------- Activation hooks ----------------
    def _save_activation(self, name):
        def hook(module, input, output):
            if isinstance(output, torch.Tensor):
                self.activations[name] = output.detach().cpu()
        return hook

    # ---------------- Print stats ----------------
    def print_model_stats(self):
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"\n🧠 Model Stats:")
        print(f"   Total params: {total_params:,}")
        print(f"   Trainable:    {trainable_params:,}")
        self.writer.add_scalar("params/total", total_params)
        self.writer.add_scalar("params/trainable", trainable_params)

    # ---------------- Filter viz ----------------
    def visualize_filters(self, epoch):
        try:
            for name, module in self.model.named_modules():
                if isinstance(module, nn.Conv2d):
                    w = module.weight.data.clone().cpu()
                    grid = torchvision.utils.make_grid(w, nrow=8, normalize=True, scale_each=True)
                    self.writer.add_image(f"filters/{name}", grid, epoch)
                    break
            if hasattr(self.model, "audio_encoder"):
                first_conv = self.model.audio_encoder.conv[0]
                w = first_conv.weight.data.clone().cpu()
                grid = torchvision.utils.make_grid(w, nrow=8, normalize=True, scale_each=True)
                self.writer.add_image("filters/audio_conv1", grid, epoch)
        except Exception as e:
            print(f"[⚠️ Filter viz skipped] {e}")

    # ---------------- Helper to merge two loaders' batches ----------------
    def _merge_video_audio_batch(self, v_batch, a_batch):
        """
        v_batch: {'video': tensor, 'label': tensor, ...}
        a_batch: {'audio': tensor, 'label': tensor, ...}
        Return unified dict {'video','audio','label', ...}
        """
        # common keys
        video = v_batch.get('video')
        audio = a_batch.get('audio')
        # label check: prefer video label if present
        v_label = v_batch.get('label')
        a_label = a_batch.get('label')
        if v_label is None and a_label is None:
            raise ValueError("Both video and audio batches miss 'label'")
        label = v_label if v_label is not None else a_label

        merged = {'video': video, 'audio': audio, 'label': label}
        # pass through any extra fields (e.g., prosody stored in audio or video)
        for k in ('prosody',):
            if k in v_batch:
                merged[k] = v_batch[k]
            if k in a_batch:
                merged[k] = a_batch[k]
        return merged

    # ---------------- Train one epoch ----------------
    def train_one_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        grad_norms = []
        # Determine iteration source
        if self.train_loader is not None:
            iterator = enumerate(tqdm(self.train_loader, desc=f"Epoch {epoch+1}"))
            zip_mode = False
        elif (self.video_loader is not None) and (self.audio_loader is not None):
            # zip two loaders (stops at shortest)
            iterator = enumerate(tqdm(zip(self.video_loader, self.audio_loader), desc=f"Epoch {epoch+1}"))
            zip_mode = True
        else:
            raise ValueError("Provide either train_loader OR both video_loader and audio_loader")

        for batch_idx, batch in iterator:
            # If zipped, batch is (v_batch, a_batch)
            if zip_mode:
                v_batch, a_batch = batch
                batch = self._merge_video_audio_batch(v_batch, a_batch)

            # move to device
            try:
                video = batch['video'].to(self.device)
            except Exception as e:
                raise RuntimeError(f"Missing 'video' in batch: {e}")
            try:
                audio = batch['audio'].to(self.device)
            except Exception as e:
                raise RuntimeError(f"Missing 'audio' in batch: {e}")
            labels = batch['label'].to(self.device)

            # optional prosody
            prosody = batch.get('prosody')
            if prosody is not None:
                prosody = prosody.to(self.device)

            self.optimizer.zero_grad()
            # Support model signatures with (video, audio) or (video, audio, prosody)
            try:
                if prosody is not None:
                    outputs = self.model(video, audio, prosody)
                else:
                    outputs = self.model(video, audio)
            except TypeError:
                # fallback: sometimes model expects audio waveform first, try swapped
                try:
                    outputs = self.model(audio, video)
                except Exception as e:
                    raise

            loss = self.criterion(outputs, labels)
            loss.backward()

            # log small histograms (wrap in try to avoid OOM or dtype issues)
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    try:
                        self.writer.add_histogram(f"weights/{name}", param.data.cpu().numpy(), epoch)
                        if param.grad is not None:
                            self.writer.add_histogram(f"grads/{name}", param.grad.cpu().numpy(), epoch)
                    except Exception:
                        pass

            # safe grad norm
            grads = [p.grad.norm(2) for p in self.model.parameters() if p.grad is not None]
            if len(grads) > 0:
                grad_norm = torch.norm(torch.stack(grads)).item()
            else:
                grad_norm = 0.0
            grad_norms.append(grad_norm)

            if grad_norm > 1e3:
                print(f"⚠️ High grad_norm={grad_norm:.2f} (possible explosion)")
            if grad_norm < 1e-6 and grad_norm > 0:
                print(f"⚠️ Very low grad_norm={grad_norm:.2e} (vanishing risk)")

            self.optimizer.step()
            total_loss += loss.item()

            step = epoch * (len(self.train_loader) if self.train_loader is not None else len(self.video_loader)) + batch_idx
            self.writer.add_scalar("train/loss_step", loss.item(), step)
            self.writer.add_scalar("train/grad_norm_step", grad_norm, step)

        avg_loss = total_loss / (len(self.train_loader) if self.train_loader is not None else len(self.video_loader))
        self.writer.add_scalar("train/loss_epoch", avg_loss, epoch)
        self.writer.add_scalar("train/grad_norm_epoch", float(np.mean(grad_norms)) if grad_norms else 0.0, epoch)
        return avg_loss

    # ---------------- Validate ----------------
    def validate(self, epoch):
        self.model.eval()
        all_labels, all_scores = [], []
        val_loss = 0.0

        # choose validation source
        if self.val_loader is not None:
            val_iter = self.val_loader
            zip_mode = False
        elif (self.val_video_loader is not None) and (self.val_audio_loader is not None):
            val_iter = zip(self.val_video_loader, self.val_audio_loader)
            zip_mode = True
        elif (self.video_loader is not None) and (self.audio_loader is not None):
            # fallback to using train's separate loaders for val if val not provided
            val_iter = zip(self.video_loader, self.audio_loader)
            zip_mode = True
        else:
            raise ValueError("Provide either val_loader OR val_video_loader+val_audio_loader (or video/audio loaders)")

        with torch.no_grad():
            for batch in tqdm(val_iter, desc="Validation"):
                if zip_mode:
                    v_batch, a_batch = batch
                    batch = self._merge_video_audio_batch(v_batch, a_batch)

                video = batch['video'].to(self.device)
                audio = batch['audio'].to(self.device)
                labels = batch['label'].to(self.device)
                prosody = batch.get('prosody')
                if prosody is not None:
                    prosody = prosody.to(self.device)

                # forward
                try:
                    if prosody is not None:
                        outputs = self.model(video, audio, prosody)
                    else:
                        outputs = self.model(video, audio)
                except TypeError:
                    outputs = self.model(audio, video)

                loss = self.criterion(outputs, labels)
                val_loss += loss.item()

                probs = torch.softmax(outputs, dim=1)[:, 1]
                all_labels.extend(labels.cpu().numpy())
                all_scores.extend(probs.cpu().numpy())

        n_batches = (len(self.val_loader) if self.val_loader is not None else
                     (len(self.val_video_loader) if self.val_video_loader is not None else len(self.video_loader)))
        val_loss /= max(n_batches, 1)

        metrics = self.evaluate_metrics(np.array(all_labels), np.array(all_scores))

        # logging
        self.writer.add_scalar("val/loss", val_loss, epoch)
        for k, v in metrics.items():
            if k != "ConfusionMatrix":
                try:
                    self.writer.add_scalar(f"val/{k}", v, epoch)
                except Exception:
                    pass

        print(f"🧾 [Val] Epoch {epoch}: AUC={metrics['AUC']:.4f}, F1={metrics['F1']:.4f}, "
              f"EER={metrics['EER']:.4f}, Loss={val_loss:.4f}")

        return val_loss, metrics

    # ---------------- Checkpoint ----------------
    def save_checkpoint(self, epoch, val_auc):
        torch.save(self.model.state_dict(), os.path.join(self.ckpt_dir, "best_model.pth"))
        save_path = os.path.join(self.ckpt_dir, f"epoch_{epoch+1}_auc_{val_auc:.4f}.pth")
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_auc': val_auc,
        }, save_path)
        print(f"💾 Saved checkpoint: {save_path}")

    # ---------------- Full training loop ----------------
    def train(self, num_epochs=50):
        for epoch in range(num_epochs):
            train_loss = self.train_one_epoch(epoch)
            val_loss, metrics = self.validate(epoch)

            val_auc = metrics['AUC']
            if val_auc > self.best_auc + self.min_delta:
                self.best_auc = val_auc
                self.patience_counter = 0
                self.save_checkpoint(epoch, val_auc)
                print("✅ New best model saved!")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print("⏹️ Early stopping triggered.")
                    break

        self.writer.close()
