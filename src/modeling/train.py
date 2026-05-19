import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import sys
from torch.optim.lr_scheduler import LambdaLR
from modeling.utils import center_trim
import config

# class STFTLoss(nn.Module):
#     def __init__(self, fft_sizes=[1024, 2048, 512], hop_sizes=[256, 512, 128], win_lengths=[1024, 2048, 512]):
#         super().__init__()
#         self.fft_sizes = fft_sizes
#         self.hop_sizes = hop_sizes
#         self.win_lengths = win_lengths

#     def forward(self, estimate, target):
#         B, S, C, T = target.shape
#         total_mag = 0.0
#         total_sc = 0.0
#         count = 0

#         est = estimate.reshape(B * S * C, T)
#         tgt = target.reshape(B * S * C, T)

#         for fft, hop, win in zip(self.fft_sizes, self.hop_sizes, self.win_lengths):
#             est_stft = torch.stft(
#                 est, n_fft=fft, hop_length=hop, win_length=win,
#                 window=torch.hann_window(win, device=est.device),
#                 return_complex=True
#             )
#             tgt_stft = torch.stft(
#                 tgt, n_fft=fft, hop_length=hop, win_length=win,
#                 window=torch.hann_window(win, device=est.device),
#                 return_complex=True
#             )

#             est_mag = est_stft.abs()
#             tgt_mag = tgt_stft.abs()

#             mag_loss = F.l1_loss(est_mag, tgt_mag)
#             sc_loss = torch.norm(tgt_mag - est_mag, p='fro') / (torch.norm(tgt_mag, p='fro') + 1e-8)

#             total_mag += mag_loss
#             total_sc += sc_loss
#             count += 1

#         return (total_mag + total_sc) / count


# class DemucsWaveformSTFTLoss(nn.Module):
#     def __init__(self, stft_weight=0.5, l1_weight=1.0):
#         super().__init__()
#         self.stft_loss = STFTLoss()
#         self.stft_weight = stft_weight
#         self.l1_weight = l1_weight

#     def forward(self, estimate, target):
#         l1 = F.l1_loss(estimate, target)
#         stft = self.stft_loss(estimate, target)
#         loss = self.l1_weight * l1 + self.stft_weight * stft
#         return loss, l1, stft

def stack_estimate(reference):
        # 1. Nếu reference là dict, stack các value lại thành [B, 4, C, T]
    if isinstance(reference, dict):
        # Lấy list các tensor theo thứ tự SOURCES
        # Mỗi phần tử trong list có shape [B, C, T]
        ref_list = [reference[s] for s in config.SOURCES if s in reference]
        
        if len(ref_list) == len(config.SOURCES):
            # Stack theo chiều dim=1 để được shape [B, 4, C, T]
            reference = torch.stack(ref_list, dim=1)
        else:
            raise ValueError("Reference dict trống hoặc không chứa các source cần thiết.")
        
        return reference
    
def get_scheduler(optimizer, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.1415926535)))
    return LambdaLR(optimizer, lr_lambda)


def train_model_demucs(epoch,
                       train_loader,
                       val_loader,
                       model,
                       criterion,
                       optimizer,
                       scheduler,
                       repeat=1,
                       device="cpu",
                       checkpoint_dir="checkpoints",
                       best_val_loss=float("inf")):
    os.makedirs(checkpoint_dir, exist_ok=True)
    model.train()
    total_train_loss = 0.0

    for repetition in range(repeat):
        tq = tqdm(train_loader,
                  ncols=120,
                  desc=f"[{epoch:03d}] train ({repetition + 1}/{repeat})",
                  leave=False,
                  file=sys.stdout,
                  unit=" batch")

        for idx, (mix, sources) in enumerate(tq):
            mix = mix.to(device)
            sources = sources.to(device)

            estimates = model(mix)
            if isinstance(estimates, dict):
                estimates = stack_estimate(estimates)
            sources = center_trim(sources, estimates)

            loss = criterion(estimates, sources)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # if scheduler is not None:
            #     scheduler.step()

            total_train_loss += loss.item()
            avg_train_loss = total_train_loss / (idx + 1)
            
            tq.set_postfix(
                l1_loss=f"{avg_train_loss:.4f}",
                lr=f"{optimizer.param_groups[0]['lr']}"
            )

            del mix, sources, estimates, loss

    model.eval()
    total_val_loss = 0.0

    with torch.no_grad():
        tq = tqdm(val_loader,
                  ncols=120,
                  desc=f"[{epoch:03d}] valid",
                  leave=False,
                  file=sys.stdout,
                  unit=" batch")

        for idx, (mix, sources) in enumerate(tq):
            mix = mix.to(device)
            sources = sources.to(device)

            estimates = model(mix)
            if isinstance(estimates, dict):
                estimates = stack_estimate(estimates)
            sources = center_trim(sources, estimates)
            loss = criterion(estimates, sources)

            total_val_loss += loss.item()
            avg_val_loss = total_val_loss / (idx + 1)

            tq.set_postfix(
                l1_loss=f"{avg_val_loss:.4f}",
            )

            del mix, sources, estimates, loss

    avg_train_loss = total_train_loss / len(train_loader)
    avg_val_loss = total_val_loss / len(val_loader)
    if scheduler is not None:
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(avg_val_loss)
        else:
            scheduler.step()

    checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch:03d}.pt")
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loss": avg_train_loss,
        "val_loss": avg_val_loss
    }, checkpoint_path)
    print(f"💾 Saved checkpoint: {checkpoint_path}")

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        best_path = os.path.join(checkpoint_dir, "best_model.pt")
        torch.save(model.state_dict(), best_path)
        print(f"🏆 New best model saved! (val_loss={best_val_loss:.4f})")

    return {
        "train_loss": avg_train_loss,
        "val_loss": avg_val_loss,
        "best_val_loss": best_val_loss
    }


def main_training_loop(model, train_loader, val_loader, criterion, optimizer, scheduler, checkpoint_dir, num_epochs=50, device="cuda", resume=False):
    start_epoch = 1
    best_val_loss = float("inf")

    if resume and os.path.exists(os.path.join(checkpoint_dir, "best_model.pt")):
        latest_ckpt = sorted(os.listdir(checkpoint_dir))[-1]
        ckpt = torch.load(os.path.join(checkpoint_dir, latest_ckpt), map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt["val_loss"]
        print(f"🔄 Resumed from {latest_ckpt} (epoch {start_epoch - 1})")

    for epoch in range(start_epoch, num_epochs + 1):
        results = train_model_demucs(
            epoch, train_loader, val_loader,
            model, criterion, optimizer, scheduler,
            checkpoint_dir=checkpoint_dir,
            device=device,
            best_val_loss=best_val_loss
        )

        best_val_loss = results["best_val_loss"]
        print(f"Epoch {epoch:03d} | Train Loss: {results['train_loss']:.4f} | Val Loss: {results['val_loss']:.4f}")
