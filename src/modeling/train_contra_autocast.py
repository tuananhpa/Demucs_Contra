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

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from data_loader.loader import train_loader
from contragan import DemucsContra, discriminator_loss, generator_loss, ProjectionHead, feature_loss
from config import DEVICE

print("Imports completed")

CHECKPOINT_PATH = os.path.join(current_dir, "checkpoints_contra")
os.makedirs(CHECKPOINT_PATH, exist_ok=True)
number_check = 5
save_point = []


def train_contra(model, projection_head, dataloader, optimizer_G, optimizer_D, device, num_epochs=50):
    print("Bắt đẩu đẩy model lên gpu", flush=True)
    model.to(device)
    projection_head.to(device)
    print("Model và projection head đã được đẩy lên gpu", flush=True)
    scaler_D = torch.cuda.amp.GradScaler()
    scaler_G = torch.cuda.amp.GradScaler()
    print("GradScaler initialized.", flush=True)
    if os.path.exists(os.path.join(CHECKPOINT_PATH, "demucs_contra_latest.pt")):
        checkpoint = torch.load(os.path.join(CHECKPOINT_PATH, "demucs_contra_latest.pt"), map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        projection_head.load_state_dict(checkpoint["projection_head_state_dict"])
        optimizer_G.load_state_dict(checkpoint["optimizer_G_state_dict"])
        optimizer_D.load_state_dict(checkpoint["optimizer_D_state_dict"])
        scaler_G.load_state_dict(checkpoint["scaler_gen_dict"])
        scaler_D.load_state_dict(checkpoint["scaler_dis_dict"])
        start_epoch = checkpoint["epoch"]
        print(f"Resuming training from epoch {start_epoch}")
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
            
            with autocast():
                gen_dis, bottleneck_out, gen_full = model.generator(mix)
                mpd_r, mpd_g, _, _, msd_r, msd_g, _, _, stems_r, stems_g = model.discriminators(source_dis, gen_dis.detach())
                disc_real_outputs = mpd_r + msd_r
                disc_generated_outputs = mpd_g + msd_g
                loss_D, r_losses, g_losses, loss_stem_r, loss_stem_g = discriminator_loss(disc_real_outputs, disc_generated_outputs, stems_r, stems_g)            
            
            scaler_D.scale(loss_D).backward()
            scaler_D.unscale_(optimizer_D)
            torch.nn.utils.clip_grad_norm_(model.discriminators.parameters(), max_norm = 1.0)
            scaler_D.step(optimizer_D)
            scaler_D.update()
            del disc_real_outputs, disc_generated_outputs, msd_r, msd_g, mpd_r, mpd_g

            for p in model.discriminators.parameters():
                p.requires_grad = False
            
            optimizer_G.zero_grad()
            with autocast():
                mpd_r, mpd_g, fmap_r_mpd, fmap_g_mpd, msd_r, msd_g, fmap_r_msd, fmap_g_msd, stems_r, stems_g = model.discriminators(source_dis, gen_dis)
                disc_generated_outputs = mpd_g + msd_g
                feature_loss_value = feature_loss(fmap_r_mpd + fmap_r_msd, fmap_g_mpd + fmap_g_msd)
                loss_G, l1_loss, loss_adv, loss_contra, loss_stem = generator_loss(gen_full, sources, disc_generated_outputs, projection_head, stems_g)
                loss_G += feature_loss_value * 2.0
                
            scaler_G.scale(loss_G).backward()
            scaler_G.unscale_(optimizer_G)
            gen_params = itertools.chain(model.generator.parameters(), projection_head.parameters())
            torch.nn.utils.clip_grad_norm_(gen_params, max_norm = 1.0)
            scaler_G.step(optimizer_G)

            scaler_G.update()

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
            
        if (epoch + 1) % 5 == 0 or epoch == num_epochs - 1 or epoch <= 5:
            checkpoint_path = os.path.join(CHECKPOINT_PATH, f"demucs_contra_epoch_{epoch+1:03d}.pt")
            
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "projection_head_state_dict": projection_head.state_dict(),
                "optimizer_G_state_dict": optimizer_G.state_dict(),
                "optimizer_D_state_dict": optimizer_D.state_dict(),
                "scaler_gen_dict": scaler_G.state_dict(), 
                "scaler_dis_dict": scaler_D.state_dict(), 
            }, checkpoint_path)
            
            print(f"\n[INFO] Checkpoint saved at {checkpoint_path}")
            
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
                "scaler_gen_dict": scaler_G.state_dict(), 
                "scaler_dis_dict": scaler_D.state_dict(), 
            }, latest_path)

if __name__ == '__main__':
    model = DemucsContra()
    projection_head = ProjectionHead()
    dataloader = train_loader
    print("Model, projection head, and dataloader initialized.", flush=True)
    optimizer_G = torch.optim.Adam(itertools.chain(model.generator.parameters(), projection_head.parameters()), lr=1e-4, betas=(0.5, 0.9))
    optimizer_D = torch.optim.Adam(model.discriminators.parameters(), lr=5e-5, betas=(0.5, 0.9))
    print("Starting training...", flush=True)
    train_contra(model, projection_head, dataloader, optimizer_G, optimizer_D, DEVICE)