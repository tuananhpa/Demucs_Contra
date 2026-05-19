import os
import torch
import config

model, ckpt_dir = config.load_model()
optimizer = torch.optim.Adam(model.parameters(), lr=config.LR)
print(config.LR)
print(optimizer.param_groups[0]['lr'])