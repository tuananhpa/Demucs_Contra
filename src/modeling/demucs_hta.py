import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import math

class GLU(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out, gate = x.chunk(2, dim=self.dim)
        return out * torch.sigmoid(gate)

    
class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=8, stride=4):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, 
                               padding=kernel_size // 2 - stride // 2)
        self.norm1 = nn.GroupNorm(4, out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(out_channels, 2 * out_channels, 1, 1)
        self.norm2 = nn.GroupNorm(4, 2 * out_channels)
        self.glu = GLU(dim=1)
        
        # Residual connection
        if in_channels != out_channels:
            self.residual_conv = nn.Conv1d(in_channels, out_channels, 1, stride)
        else:
            self.residual_conv = None
        
    def forward(self, x):
        residual = x
        
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.glu(x)
        
        # Add residual
        if self.residual_conv is not None:
            residual = self.residual_conv(residual)
        if residual.size(-1) != x.size(-1):
            residual = F.interpolate(residual, size=x.size(-1), mode='linear', align_corners=False)
        x = x + residual
        
        return x

    
class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=8, stride=4):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, in_channels, 3, 1, padding=1)
        self.norm1 = nn.GroupNorm(4, in_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(2 * in_channels, 2 * in_channels, 1, 1)
        self.norm2 = nn.GroupNorm(4, 2 * in_channels)
        self.glu = GLU(dim=1)
        self.convTr1d = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride,
                                           padding=kernel_size // 2 - stride // 2,
                                           output_padding=stride // 2)
        
        # Residual connection
        if in_channels != out_channels:
            self.residual_conv = nn.ConvTranspose1d(in_channels, out_channels, 1, stride,
                                                    output_padding=stride // 2)
        else:
            self.residual_conv = None
    
    def center_crop_1d(self, x, target_len):
        cur = x.size(-1)
        if cur == target_len:
            return x
        if cur < target_len:
            return x
        start = (cur - target_len) // 2
        return x[..., start:start + target_len]

    def center_pad_1d(self, x, target_len):
        cur = x.size(-1)
        if cur >= target_len:
            return x
        diff = target_len - cur
        left = diff // 2
        right = diff - left
        return F.pad(x, (left, right))

    def match_length_1d(self, x, target_len):
        cur = x.size(-1)
        if cur == target_len:
            return x
        if cur < target_len:
            return self.center_pad_1d(x, target_len)
        else:
            return self.center_crop_1d(x, target_len)
            
    def forward(self, x, skip_connection):
        residual = x
        
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu(x)
        x = self.match_length_1d(x, skip_connection.size(2))
        x = torch.cat([x, skip_connection], dim=1)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.glu(x)
        x = self.convTr1d(x)
        
        # Add residual
        if self.residual_conv is not None:
            residual = self.residual_conv(residual)
        residual = self.match_length_1d(residual, x.size(-1))
        x = x + residual
        
        return x


class Demucs_v2(nn.Module):
    def __init__(self, normalize=True):
        super().__init__()
        self.normalize = normalize
        # self.encoder1 = EncoderBlock(2, 48)       
        # self.encoder2 = EncoderBlock(48, 96)     
        # self.encoder3 = EncoderBlock(96, 192)     
        # self.encoder4 = EncoderBlock(192, 384)   
        # self.encoder5 = EncoderBlock(384, 768)    
        # self.encoder6 = EncoderBlock(768, 1536)   
        
        # self.bilstm = nn.LSTM(1536, 1536, num_layers=2, bidirectional=True, batch_first=True)
        # self.bottleneck_conv = nn.Conv1d(3072, 1536, kernel_size=1)
        
        # self.decoder6 = DecoderBlock(1536, 768)   
        # self.decoder5 = DecoderBlock(768, 384)    
        # self.decoder4 = DecoderBlock(384, 192)
        # self.decoder3 = DecoderBlock(192, 96)
        # self.decoder2 = DecoderBlock(96, 48)
        # self.decoder1 = DecoderBlock(48, 8) 
        
        self.encoder1 = EncoderBlock(2, 32)       
        self.encoder2 = EncoderBlock(32, 64)     
        self.encoder3 = EncoderBlock(64, 128)     
        self.encoder4 = EncoderBlock(128, 256)   
        self.encoder5 = EncoderBlock(256, 512)    
        self.encoder6 = EncoderBlock(512, 1024)   
        
        # Sửa lại đầu vào của LSTM và Bottleneck
        self.bilstm = nn.LSTM(1024, 512, num_layers=2, bidirectional=True, batch_first=True)
        self.bottleneck_conv = nn.Conv1d(1024, 1024, kernel_size=1) 
        
        # Tương tự cho Decoder
        self.decoder6 = DecoderBlock(1024, 512)   
        self.decoder5 = DecoderBlock(512, 256)    
        self.decoder4 = DecoderBlock(256, 128)
        self.decoder3 = DecoderBlock(128, 64)
        self.decoder2 = DecoderBlock(64, 32)
        self.decoder1 = DecoderBlock(32, 8)
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights properly"""
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d)):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.GroupNorm):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)
        
        # Rescale weights
        rescale = 0.1
        self._rescale_module(self.encoder1.conv1, rescale ** 1)
        self._rescale_module(self.encoder2.conv1, rescale ** 2)
        self._rescale_module(self.encoder3.conv1, rescale ** 3)
        self._rescale_module(self.encoder4.conv1, rescale ** 4)
        self._rescale_module(self.encoder5.conv1, rescale ** 5)
        self._rescale_module(self.encoder6.conv1, rescale ** 6)
        
        self._rescale_module(self.decoder6.convTr1d, rescale ** 1)
        self._rescale_module(self.decoder5.convTr1d, rescale ** 2)
        self._rescale_module(self.decoder4.convTr1d, rescale ** 3)
        self._rescale_module(self.decoder3.convTr1d, rescale ** 4)
        self._rescale_module(self.decoder2.convTr1d, rescale ** 5)
        self._rescale_module(self.decoder1.convTr1d, rescale ** 6)
    
    def _rescale_module(self, module, reference):
        """Rescale module weights"""
        with torch.no_grad():
            scale = math.sqrt(reference / module.weight.pow(2).mean())
            module.weight.mul_(scale)
            if module.bias is not None:
                module.bias.mul_(scale)
        
    def center_crop_1d(self, x, target_len):
        cur = x.size(-1)
        if cur == target_len:
            return x
        if cur < target_len:
            return x
        start = (cur - target_len) // 2
        return x[..., start:start + target_len]

    def center_pad_1d(self, x, target_len):
        cur = x.size(-1)
        if cur >= target_len:
            return x
        diff = target_len - cur
        left = diff // 2
        right = diff - left
        return F.pad(x, (left, right))

    def match_length_1d(self, x, target_len):
        cur = x.size(-1)
        if cur == target_len:
            return x
        if cur < target_len:
            return self.center_pad_1d(x, target_len)
        else:
            return self.center_crop_1d(x, target_len)
            
    def forward(self, x):
        # x có shape: (batch_size, channels=2, num_samples=T)
        if self.normalize:
            mono = x.mean(dim=1, keepdim=True)
            mean = mono.mean(dim=-1, keepdim=True)
            std = mono.std(dim=-1, keepdim=True)
        else:
            mean = 0
            std = 1

        x = (x - mean) / (1e-5 + std)
        skip_connection = x  # Lưu lại độ dài ban đầu để sử dụng sau này
        
        # --- ENCODER PASS ---
        s1 = self.encoder1(x)
        s2 = self.encoder2(s1)
        s3 = self.encoder3(s2)
        s4 = self.encoder4(s3)
        s5 = self.encoder5(s4)
        s6 = self.encoder6(s5)
        
        # --- BOTTLENECK PASS ---
        # Chuyển đổi shape cho LSTM: (B, C, T) -> (B, T, C)
        s6_permuted = s6.permute(0, 2, 1)
        lstm_out, _ = self.bilstm(s6_permuted)
        # Chuyển đổi shape về lại: (B, T, C) -> (B, C, T)
        lstm_out_permuted = lstm_out.permute(0, 2, 1)
        bottleneck_out = self.bottleneck_conv(lstm_out_permuted)

        # --- DECODER PASS ---
        # Sử dụng skip connections đã lưu (s1, s2, ...)
        d6 = self.decoder6(bottleneck_out, s6)
        d5 = self.decoder5(d6, s5)
        d4 = self.decoder4(d5, s4)
        d3 = self.decoder3(d4, s3)
        d2 = self.decoder2(d3, s2)
        d1 = self.decoder1(d2, s1)
        
        output = d1 * std + mean
        # --- FINAL OUTPUT ---
        # d1 có shape [B, 8, T]. Ta cần reshape thành [B, 4, 2, T]
        # 8 channels = 4 stems * 2 channels (stereo)
        output = output.view(d1.size(0), 4, 2, -1) # -1 tự động tính toán T
        output = self.match_length_1d(output, skip_connection.size(2))
        # Lúc này để thuận tiện cho việc đưa vào Hifi Gan, ta sẽ reshape lại thành [B*4,2,T]
        output_dis = output.view(output.size(0) * 4, 2, output.size(-1))
        # Xuất output_dis cho Discriminator, Bottleneck_out cho Constraint Loss, và output cho inference và tính loss reconstruction
        return output_dis, bottleneck_out, output