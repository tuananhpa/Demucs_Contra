import os
import torch
import torch.nn as nn
import argparse
import config
from modeling.train import main_training_loop
from data_loader.loader import train_loader, val_loader
parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default='v1', choices=['v1', 'v2', 'unet', 'tas'])
parser.add_argument('--gpu', type=str, default='0')
args = parser.parse_args()

config.MODEL_VERSION = args.model
config.INDEX_CUDA = args.gpu

model, ckpt_dir = config.load_model()
optimizer = torch.optim.Adam(model.parameters(), lr=config.LR)
criterion = nn.L1Loss()
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, 
    mode='min', 
    factor=0.9,    
    patience=2,     
    # verbose=False    
)
os.makedirs(ckpt_dir, exist_ok=True)

main_training_loop(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    criterion=criterion,
    optimizer=optimizer,
    scheduler=scheduler,
    checkpoint_dir=ckpt_dir,
    num_epochs=config.NUM_EPOCHS,
    device=config.DEVICE,
    resume=config.RESUME
)
