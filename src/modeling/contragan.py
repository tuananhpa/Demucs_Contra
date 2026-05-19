import sys
from pathlib import Path
current_dir = Path(__file__).parent.resolve()
parent_dir = current_dir.parent
sys.path.append(str(parent_dir))

from modeling.demucs_hta import Demucs_v2
import torch
import torch.nn as nn
from torch.nn.utils import weight_norm
import torch.nn.functional as F
from torch.nn import Conv1d, Conv2d, AvgPool1d, AvgPool2d
def get_padding(kernel_size, dilation=1):
    """Tính toán padding để giữ nguyên chiều dài chuỗi âm thanh (Same Padding)"""
    return int((kernel_size * dilation - dilation) / 2)

def init_weights(m, mean=0.0, std=0.01):
    """Khởi tạo trọng số ngẫu nhiên theo phân phối chuẩn cho các lớp Tích chập"""
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        m.weight.data.normal_(mean, std)

class Generator(nn.Module):
    def __init__(self, model='demucs'):
        super().__init__()
        self.model = Demucs_v2(normalize=True)
    
    def forward(self, x):
        # output có shape [B, 8, T] (8 channels = 4 stems * 2 channels stereo)
        output_dis, bottleneck_out, output = self.model(x)
        return output_dis, bottleneck_out, output
    

class DiscriminatorP(torch.nn.Module):
    def __init__(self, period, kernel_size=5, stride=3):
        super(DiscriminatorP, self).__init__()
        self.period = period
        norm_f = weight_norm
        self.convs = nn.ModuleList([
            norm_f(Conv2d(2, 32, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
            norm_f(Conv2d(32, 128, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
            norm_f(Conv2d(128, 512, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
            norm_f(Conv2d(512, 1024, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
            norm_f(Conv2d(1024, 1024, (kernel_size, 1), 1, padding=(2, 0))),
        ])
        self.conv_post = norm_f(Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x):
        fmap = []

        # 1d to 2d
        b, c, t = x.shape
        if t % self.period != 0: # pad first
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            t = t + n_pad
        x = x.view(b, c, t // self.period, self.period)

        for l in self.convs:
            x = l(x)
            x = F.leaky_relu(x, 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)

        return x, fmap


class MultiPeriodDiscriminator(torch.nn.Module):
    def __init__(self):
        super(MultiPeriodDiscriminator, self).__init__()
        self.discriminators = nn.ModuleList([
            DiscriminatorP(2),
            DiscriminatorP(3),
            DiscriminatorP(5),
            # DiscriminatorP(7),
            # DiscriminatorP(11),
        ])

    def forward(self, y, y_hat):
        y_d_rs = []
        y_d_gs = []
        fmap_rs = []
        fmap_gs = []
        for i, d in enumerate(self.discriminators):
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            fmap_rs.append(fmap_r)
            y_d_gs.append(y_d_g)
            fmap_gs.append(fmap_g)

        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


class DiscriminatorS(torch.nn.Module):
    def __init__(self):
        super(DiscriminatorS, self).__init__()
        norm_f = weight_norm 
        self.convs = nn.ModuleList([
            norm_f(Conv1d(2, 128, 15, 1, padding=7)),
            norm_f(Conv1d(128, 128, 41, 2, groups=4, padding=20)),
            norm_f(Conv1d(128, 256, 41, 2, groups=16, padding=20)),
            norm_f(Conv1d(256, 512, 41, 4, groups=16, padding=20)),
            norm_f(Conv1d(512, 1024, 41, 4, groups=16, padding=20)),
            norm_f(Conv1d(1024, 1024, 41, 1, groups=16, padding=20)),
            norm_f(Conv1d(1024, 1024, 5, 1, padding=2)),
        ])
        self.conv_post = norm_f(Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x):
        fmap = []
        for l in self.convs:
            x = l(x)
            x = F.leaky_relu(x, 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)

        return x, fmap


class MultiScaleDiscriminator(torch.nn.Module):
    def __init__(self):
        super(MultiScaleDiscriminator, self).__init__()
        self.discriminators = nn.ModuleList([
            DiscriminatorS(),
            DiscriminatorS(),
            # DiscriminatorS(),
        ])
        self.meanpools = nn.ModuleList([
            AvgPool1d(4, 2, padding=2),
            # AvgPool1d(4, 2, padding=2)
        ])

    def forward(self, y, y_hat):
        y_d_rs = []
        y_d_gs = []
        fmap_rs = []
        fmap_gs = []
        for i, d in enumerate(self.discriminators):
            if i != 0:
                y = self.meanpools[i-1](y)
                y_hat = self.meanpools[i-1](y_hat)
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            fmap_rs.append(fmap_r)
            y_d_gs.append(y_d_g)
            fmap_gs.append(fmap_g)

        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


class Discriminators(nn.Module):
    def __init__(self, num_stems=4): # Thêm số lượng stems (ví dụ MUSDB có 4 stems)
        super().__init__()
        self.mpd = MultiPeriodDiscriminator()
        self.msd = MultiScaleDiscriminator()
        
        # CHÈN THÊM: Stem Classifier Head
        # Lấy kích thước channel của lớp cuối cùng trong DiscriminatorS (ví dụ: 1024)
        # và DiscriminatorP (ví dụ: 1024). Ta sẽ gộp chúng lại để dự đoán.
        self.stem_classifier = nn.Sequential(
            nn.Linear(1024, 256),
            nn.LeakyReLU(0.1),
            nn.Linear(256, num_stems)
            # Lưu ý: Không dùng nn.Softmax ở đây, vì Lệnh CrossEntropyLoss của PyTorch 
            # đã bao gồm sẵn LogSoftmax ở bên trong rồi.
        )

    def forward(self, y, y_hat):
        # 1. Tính toán qua MPD và MSD bình thường
        mpd_r, mpd_g, fmap_r_mpd, fmap_g_mpd = self.mpd(y, y_hat)
        msd_r, msd_g, fmap_r_msd, fmap_g_msd = self.msd(y, y_hat)

        # 2. XỬ LÝ STEM CLASSIFICATION TRÊN TÍN HIỆU DEMUCS (y_hat)
        # Lấy feature map cuối cùng trước lớp conv_post của một Discriminator 
        # (Ví dụ: Lấy từ MSD đầu tiên - scale gốc, vì nó chứa đặc trưng tổng quát nhất)
        
        # fmap_g_msd[0] là list các fmaps của DiscriminatorS đầu tiên
        # fmap_g_msd[0][-2] là feature map TƯỚC lớp conv_post (shape: [b*stems, 1024, time])
        feats_g = fmap_g_msd[0][-2] 
        
        # Global Average Pooling theo chiều thời gian (time) để gom thành vector 1D
        # shape sau khi pool: [b*stems, 1024]
        feats_g_pooled = torch.mean(feats_g, dim=2) 
        
        # Đưa qua bộ phân loại
        stem_preds_g = self.stem_classifier(feats_g_pooled) # Shape: [b*stems, 4]

        # Lặp lại tương tự cho tín hiệu thực (y) để huấn luyện Discriminator
        feats_r = fmap_r_msd[0][-2]
        feats_r_pooled = torch.mean(feats_r, dim=2)
        stem_preds_r = self.stem_classifier(feats_r_pooled) # Shape: [b*stems, 4]

        return (mpd_r, mpd_g, fmap_r_mpd, fmap_g_mpd, 
                msd_r, msd_g, fmap_r_msd, fmap_g_msd,
                stem_preds_r, stem_preds_g) # Trả về thêm dự đoán Stems
        
class DemucsContra(nn.Module):
    def __init__(self):
        super().__init__()
        self.generator = Generator()
        self.discriminators = Discriminators()
    

# def feature_loss(fmap_r, fmap_g):
#     loss = 0
#     for dr, dg in zip(fmap_r, fmap_g):
#         for rl, gl in zip(dr, dg):
#             loss += torch.mean(torch.abs(rl.float() - gl.float()))

#     return loss*2

def feature_loss(fmap_r, fmap_g):
    loss = 0
    num_maps = 0 
    
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss += torch.mean(torch.abs(rl.float() - gl.float()))
            num_maps += 1

    return loss / num_maps


def discriminator_loss(disc_real_outputs, disc_generated_outputs, stem_preds_r, stem_preds_g):
    loss = 0
    r_losses = []
    g_losses = []
    crition_stem = nn.CrossEntropyLoss()
    # Tính loss phân loại stem cho real và fake
    # stem_preds_r và stem_preds_g có shape [b*stems, 4], ta cần tạo nhãn tương ứng
    b_stems = stem_preds_r.shape[0] # b*stems
    num_stems = stem_preds_r.shape[1] # số lượng stems (ví dụ: 4)
    device = stem_preds_r.device
    batch_size = b_stems // num_stems
    # Tạo nhãn cho real và fake
    labels_r = torch.arange(num_stems).repeat(batch_size).to(device)
    labels_g = labels_r.clone()
    # Tính loss phân loại stem
    loss_stem_r = crition_stem(stem_preds_r, labels_r)
    loss_stem_g = crition_stem(stem_preds_g, labels_g)
    loss += (loss_stem_r + loss_stem_g) * 0.5 
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        r_loss = torch.mean((1-dr.float())**2)
        g_loss = torch.mean(dg.float()**2)
        loss += (r_loss + g_loss)
        r_losses.append(r_loss.item())
        g_losses.append(g_loss.item())

    return loss, r_losses, g_losses, loss_stem_r.item(), loss_stem_g.item()

class ProjectionHead(nn.Module):
    def __init__(self, in_channels = 2, latent_dim=256):
        super(ProjectionHead, self).__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=15, stride=4, padding=7),
            nn.GroupNorm(4, 64),
            nn.LeakyReLU(0.1),
            nn.Conv1d(64, 128, kernel_size=15, stride=4, padding=7),
            nn.GroupNorm(8, 128),
            nn.LeakyReLU(0.1),
            nn.Conv1d(128, latent_dim, kernel_size=15, stride=4, padding=7),
            nn.AdaptiveAvgPool1d(1) # Gom toàn bộ trục thời gian T về 1 điểm
        )

    def forward(self, x): # input đầu vào là từ [B, 2 , T] với chọn ra riêng của từng stems để đưa vào projection head
        z = self.net(x) # [B, latent_dim, 1] 
        z = z.squeeze(-1) # [B, latent_dim]
        return F.normalize(z, p=2, dim=1) 

def contrastive_loss(gen_features, real_features, proj, temperature=0.07):
    
    b, s, c, t = gen_features.shape
    gen_features = gen_features.view(-1, c, t) # [B*4, 2, T]
    real_features = real_features.view(-1, c, t)
    z_gen = proj(gen_features).float() # [B*4, latent_dim]
    z_real = proj(real_features).float() # [B*4, latent_dim]
    
    z_gen = z_gen.view(b, s, -1) # [B, 4, latent_dim]
    z_real = z_real.view(b, s, -1)
    
    total_loss = 0.0
    for i in range(s):
        anchor = z_gen[:, i, :] # gốc 
        positive = z_real[:, i, :] # cùng stem nhưng real
        neg_idx = [j for j in range(s) if j != i]
        negative = z_real[:, neg_idx, :]
        
        # pos_sim = torch.exp(F.cosine_similarity(anchor, positive) / temperature)
        # sims = F.cosine_similarity(anchor.unsqueeze(1), negative, dim=2) 
        # neg_sim = torch.sum(torch.exp(sims / temperature), dim=1)
        # loss = -torch.log((pos_sim + 1e-5) / (pos_sim + neg_sim + 1e-5))
        # total_loss += loss.mean()

        pos_logit = F.cosine_similarity(anchor, positive).unsqueeze(1) / temperature
        neg_logits = F.cosine_similarity(anchor.unsqueeze(1), negative, dim=2) / temperature
        
        logits = torch.cat([pos_logit, neg_logits], dim=1) 
        labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
        
        loss = F.cross_entropy(logits, labels)
        total_loss += loss
    return total_loss

def generator_loss(gen_fake, gen_real, disc_outputs, proj, stems_gen):
    b_stems = stems_gen.shape[0] # b*stems
    num_stems = stems_gen.shape[1] # số lượng stems (ví dụ: 4)
    device = stems_gen.device
    batch_size = b_stems // num_stems
    labels_r = torch.arange(num_stems).repeat(batch_size).to(device)
    crition_stem = nn.CrossEntropyLoss()

    
    loss_stem_gen = crition_stem(stems_gen, labels_r)
    
    # alpha for each stems [B, 4, C, T]
    weight = torch.tensor([1.0, 1.0, 1.0, 5.0]).to(device)
    gen_fake_w = gen_fake * weight.view(1, num_stems, 1, 1)
    gen_real_w = gen_real * weight.view(1, num_stems, 1, 1)
    l1_loss = F.l1_loss(gen_fake_w, gen_real_w)
    loss_adv = 0.0
    for d_out in disc_outputs:
        # Tính MSE cho từng tensor đầu ra của từng Discriminator
        loss_adv += F.mse_loss(d_out.float(), torch.ones_like(d_out).float())
    loss_contra = contrastive_loss(gen_fake, gen_real, proj)
    return (l1_loss * 15.0) + (loss_adv * 1.0) + (loss_contra * 0.3) + (loss_stem_gen * 0.5), l1_loss.item(), loss_adv.item(), loss_contra.item(), loss_stem_gen.item()

if __name__ == "__main__":
    print("This is contragan.py")
    print("Testing model instantiation...")
    model = DemucsContra()
    print("Model instantiated successfully")
    