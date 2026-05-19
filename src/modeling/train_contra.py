import sys
import os
import itertools
import torch
import torch.nn as nn
import torch.nn.functional as F 
from tqdm import tqdm
import math
# ---> THÊM IMPORT AMP Ở ĐÂY <---
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from data_loader.loader import train_loader, val_loader
from contragan import DemucsContra, discriminator_loss, generator_loss, ProjectionHead, feature_loss
from config import DEVICE

print("Imports completed")

CHECKPOINT_PATH = os.path.join(current_dir, "checkpoints_contra_new")
os.makedirs(CHECKPOINT_PATH, exist_ok=True)
number_check = 5
save_point = []


def train_contra(model, projection_head, dataloader, optimizer_G, optimizer_D, device, num_epochs=100, val_dataloader=val_loader):
    print("Bắt đẩu đẩy model lên gpu", flush=True)
    model.to(device)
    projection_head.to(device)
    print("Model và projection head đã được đẩy lên gpu", flush=True)
    
    scheduler_G = ReduceLROnPlateau(optimizer_G, mode='min', factor=0.5, patience=2)
    scheduler_D = ReduceLROnPlateau(optimizer_D, mode='min', factor=0.5, patience=2)
    
    best_val_loss = float('inf') # KHỞI TẠO BIẾN KỶ LỤC

    if os.path.exists(os.path.join(CHECKPOINT_PATH, "demucs_contra_latest.pt")):
        checkpoint = torch.load(os.path.join(CHECKPOINT_PATH, "demucs_contra_latest.pt"), map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        projection_head.load_state_dict(checkpoint["projection_head_state_dict"])
        optimizer_G.load_state_dict(checkpoint["optimizer_G_state_dict"])
        optimizer_D.load_state_dict(checkpoint["optimizer_D_state_dict"])
        
        if "scheduler_G_state_dict" in checkpoint:
            print("already reduce lr")
            scheduler_G.load_state_dict(checkpoint["scheduler_G_state_dict"])
            scheduler_D.load_state_dict(checkpoint["scheduler_D_state_dict"])
            
        if "best_val_loss" in checkpoint:
            best_val_loss = checkpoint["best_val_loss"]
            
        start_epoch = checkpoint["epoch"]
        if start_epoch == 66:
            print("Manually adjusting learning rates at epoch 66")
            for param_group in optimizer_G.param_groups:
                param_group['lr'] = 1e-4
            for param_group in optimizer_D.param_groups:
                param_group['lr'] = 5e-5
            scheduler_G.num_bad_epochs = 0
            scheduler_G.best = float('inf')
            scheduler_D.num_bad_epochs = 0
            scheduler_D.best = float('inf')
        print(f"Resuming training from epoch {start_epoch}. Best Val L1 so far: {best_val_loss:.4f}")
    else:
        print("No checkpoint found, starting training from scratch.")
        start_epoch = 0
        
    for epoch in range(start_epoch, num_epochs):
        model.train()
        total_loss_G = 0.0
        total_loss_D = 0.0

        tq = tqdm(dataloader, ncols=120, desc=f"[{epoch:03d}] train", file=sys.stdout, unit=" batch")

        for idx, (mix, sources) in enumerate(tq):
            mix = mix.to(device)
            sources = sources.to(device)
            source_dis = sources.view(sources.size(0)*4, sources.size(2), sources.size(3)) # [B*4, 2, T]

            for p in model.discriminators.parameters():
                p.requires_grad = True
            optimizer_D.zero_grad()
            
            gen_dis, bottleneck_out, gen_full = model.generator(mix)
            mpd_r, mpd_g, _, _, msd_r, msd_g, _, _, stems_r, stems_g = model.discriminators(source_dis, gen_dis.detach())
            disc_real_outputs = mpd_r + msd_r
            disc_generated_outputs = mpd_g + msd_g
            loss_D, r_losses, g_losses, loss_stem_r, loss_stem_g = discriminator_loss(disc_real_outputs, disc_generated_outputs, stems_r, stems_g)            
            
            loss_D.backward()
            torch.nn.utils.clip_grad_norm_(model.discriminators.parameters(), max_norm=1.0)
            optimizer_D.step()
            
            del disc_real_outputs, disc_generated_outputs, msd_r, msd_g, mpd_r, mpd_g

            for p in model.discriminators.parameters():
                p.requires_grad = False
            
            optimizer_G.zero_grad()
            
            mpd_r, mpd_g, fmap_r_mpd, fmap_g_mpd, msd_r, msd_g, fmap_r_msd, fmap_g_msd, stems_r, stems_g = model.discriminators(source_dis, gen_dis)
            disc_generated_outputs = mpd_g + msd_g
            feature_loss_value = feature_loss(fmap_r_mpd + fmap_r_msd, fmap_g_mpd + fmap_g_msd)
            loss_G, l1_loss, loss_adv, loss_contra, loss_stem = generator_loss(gen_full, sources, disc_generated_outputs, projection_head, stems_g)
            loss_G += feature_loss_value * 0.5
            
            loss_G.backward()
            gen_params = itertools.chain(model.generator.parameters(), projection_head.parameters())
            torch.nn.utils.clip_grad_norm_(gen_params, max_norm=1.0)
            optimizer_G.step()

            if not (math.isnan(loss_G.item()) or math.isinf(loss_G.item())):
                total_loss_G += loss_G.item()
                
            if not (math.isnan(loss_D.item()) or math.isinf(loss_D.item())):
                total_loss_D += loss_D.item()

            avg_loss_G = total_loss_G / (idx + 1)
            avg_loss_D = total_loss_D / (idx + 1)
            tq.set_postfix(
                gen_loss=f"{avg_loss_G:.4f}",
                disc_loss=f"{avg_loss_D:.4f}",
            )
            
            print_loss = f"""DISCRIMINATOR: disc_real = {sum(r_losses)/len(r_losses):.4f}, disc_fake = {sum(g_losses)/len(g_losses):.4f}, disc_stem_r = {loss_stem_r:.4f}, disc_stem_g = {loss_stem_g:.4f} \n 
GENERATOR: gen_L1 = {l1_loss:.4f}, gen_adv = {loss_adv:.4f}, gen_contra = {loss_contra:.4f}, gen_feature = {feature_loss_value.item():.4f}, gen_stem = {loss_stem:.4f}
            """
            tq.write(print_loss)
            del mix, sources, gen_dis, gen_full, bottleneck_out, disc_generated_outputs, fmap_r_mpd, fmap_g_mpd, msd_r, msd_g, fmap_r_msd, fmap_g_msd
        
        model.eval()
        val_loss_L1 = 0.0
        
        with torch.no_grad():
            val_pbar = tqdm(val_dataloader, ncols=120, desc=f"[{epoch:03d}] validating", file=sys.stdout, unit=" batch")
            for val_mix, val_sources in val_pbar:
                val_mix = val_mix.to(device)
                val_sources = val_sources.to(device)
                
                _, _, val_gen_full = model.generator(val_mix)
                
                weight = torch.tensor([1.0, 1.0, 1.0, 5.0]).to(device).view(1, 4, 1, 1)
                val_gen_w = val_gen_full * weight
                val_src_w = val_sources * weight
                
                loss = torch.nn.functional.l1_loss(val_gen_w, val_src_w)
                val_loss_L1 += loss.item()
                val_pbar.set_postfix(val_L1=f"{val_loss_L1 / (val_pbar.n + 1):.4f}")

        avg_val_L1 = val_loss_L1 / len(val_dataloader)
        print(f"[INFO] Validation L1 Loss: {avg_val_L1:.4f}")

        if scheduler_G is not None:
            current_lr_G = optimizer_G.param_groups[0]['lr']
            
            scheduler_G.step(avg_val_L1)
            scheduler_D.step(avg_val_L1)
            
            new_lr_G = optimizer_G.param_groups[0]['lr']
            if new_lr_G < current_lr_G:
                print(f"\n[!!!] SCHEDULER TRIGGERED: Learning Rate reduced from {current_lr_G} to {new_lr_G} [!!!]\n")

        model.train()
        
        # ==============================================================
        # LƯU BEST MODEL (Phá kỷ lục Validation L1)
        # ==============================================================
        if avg_val_L1 < best_val_loss:
            best_val_loss = avg_val_L1
            best_path = os.path.join(CHECKPOINT_PATH, "demucs_contra_best.pt")
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "projection_head_state_dict": projection_head.state_dict(),
                "optimizer_G_state_dict": optimizer_G.state_dict(),
                "optimizer_D_state_dict": optimizer_D.state_dict(),
                "scheduler_G_state_dict": scheduler_G.state_dict(),
                "scheduler_D_state_dict": scheduler_D.state_dict(),
                "best_val_loss": best_val_loss
            }, best_path)
            print(f"*** NEW BEST MODEL SAVED! Val Loss: {best_val_loss:.4f} ***\n")
            
        if (epoch + 1) % 5 == 0 or epoch == num_epochs - 1 or epoch <= 5:
            checkpoint_path = os.path.join(CHECKPOINT_PATH, f"demucs_contra_epoch_{epoch+1:03d}.pt")
            
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "projection_head_state_dict": projection_head.state_dict(),
                "optimizer_G_state_dict": optimizer_G.state_dict(),
                "optimizer_D_state_dict": optimizer_D.state_dict(),
            }, checkpoint_path)
            
            print(f"[INFO] Checkpoint saved at {checkpoint_path}")
            
            save_point.append(checkpoint_path)
            
            if len(save_point) > number_check:
                oldest_ckpt = save_point.pop(0)
                if os.path.exists(oldest_ckpt):
                    os.remove(oldest_ckpt)
                    print(f"[INFO] Deleted old checkpoint: {oldest_ckpt}")
            
        latest_path = os.path.join(CHECKPOINT_PATH, "demucs_contra_latest.pt")
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "projection_head_state_dict": projection_head.state_dict(),
            "optimizer_G_state_dict": optimizer_G.state_dict(),
            "optimizer_D_state_dict": optimizer_D.state_dict(),
            "scheduler_G_state_dict": scheduler_G.state_dict(),
            "scheduler_D_state_dict": scheduler_D.state_dict(),
            "best_val_loss": best_val_loss
        }, latest_path)

if __name__ == '__main__':
    model = DemucsContra()
    projection_head = ProjectionHead()
    dataloader = train_loader
    print("Model, projection head, and dataloader initialized.", flush=True)
    optimizer_G = torch.optim.Adam(itertools.chain(model.generator.parameters(), projection_head.parameters()), lr=1e-4, betas=(0.8, 0.99))
    optimizer_D = torch.optim.Adam(model.discriminators.parameters(), lr=5e-5, betas=(0.8, 0.99))
    print("Starting training...", flush=True)
    train_contra(model, projection_head, dataloader, optimizer_G, optimizer_D, DEVICE)