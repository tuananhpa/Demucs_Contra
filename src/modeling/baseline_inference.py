import os
import torch
import torchaudio
import numpy as np
import soundfile as sf
import museval
import pandas as pd
from tqdm import tqdm
from modeling.contragan import DemucsContra
from modeling.demucs_v2 import Demucs
from modeling.waveunet import UnetAudioSeparator
from modeling.tasnet import ConvTasNet
from inference import normalize_estimates
from modeling.utils import match_length

# ==========================================
# HÀM XỬ LÝ LÕI (GIỮ NGUYÊN)
# ==========================================
def apply_model_overlap(model, mix_tensor, segment_sec, overlap_ratio, sr, contra=True):
    model.eval()
    window_length = int(segment_sec * sr)
    stride = int(window_length * (1.0 - overlap_ratio))
    
    batch, channels, total_length = mix_tensor.shape
    out_tensor = torch.zeros((batch, 4, channels, total_length), device=mix_tensor.device)
    sum_weight = torch.zeros((total_length,), device=mix_tensor.device)
    window = torch.hann_window(window_length, device=mix_tensor.device)
    
    with torch.no_grad():
        for start in tqdm(range(0, total_length, stride), desc="Processing Segments", leave=False):
            end = start + window_length
            pad_length = 0
            if end > total_length:
                pad_length = end - total_length
                end = total_length
                
            mix_chunk = mix_tensor[:, :, start:end]
            if pad_length > 0:
                mix_chunk = torch.nn.functional.pad(mix_chunk, (0, pad_length))
            outputs = model(mix_chunk)
            if contra:
                chunk_out = outputs[2]
            else:
                chunk_out = normalize_estimates(outputs)
                chunk_out = match_length(chunk_out, window_length)
            
            if pad_length > 0:
                chunk_out = chunk_out[:, :, :, :-pad_length]
                window_chunk = window[:-pad_length]
            else:
                window_chunk = window
                
            chunk_out = chunk_out * window_chunk.view(1, 1, 1, -1)
            out_tensor[:, :, :, start:end] += chunk_out
            sum_weight[start:end] += window_chunk

    out_tensor = out_tensor / (sum_weight.view(1, 1, 1, -1) + 1e-9)
    return out_tensor


def load_wav_as_numpy(path):
    wav, sr = sf.read(path, always_2d=True, dtype="float32")
    return wav


# ==========================================
# PIPELINE CHÍNH (SỬA Ở ĐÂY)
# ==========================================
def main(cfg):
    print(f"========== BẮT ĐẦU ĐÁNH GIÁ TẬP TEST ==========")
    print(f"Device: {cfg['DEVICE']} | Segment: {cfg['SEGMENT_SEC']}s | Overlap: {cfg['OVERLAP_RATIO']}")
    
    SOURCES = ["drums", "bass", "other", "vocals"]
    if cfg["MODEL_TYPE"] == "demucs_contra":
        model = DemucsContra()
        print("Đang sử dụng mô hình: DemucsContra")
    elif cfg["MODEL_TYPE"] == "demucs_v2":
        model = Demucs()
        print("Đang sử dụng mô hình: DemucsV2")
    elif cfg["MODEL_TYPE"] == "unet":
        model = UnetAudioSeparator(cfg["CONFIG"])
        print("Đang sử dụng mô hình: UnetAudioSeparator")
    elif cfg["MODEL_TYPE"] == "tas":
        model = ConvTasNet()
        print("Đang sử dụng mô hình: ConvTasNet")
    else:
        raise ValueError(f"Loại mô hình không hợp lệ: {cfg['MODEL_TYPE']}")
    checkpoint = torch.load(cfg["CHECKPOINT_PATH"], map_location=cfg["DEVICE"])
    
    # fix linh hoạt checkpoint
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
        
    model.load_state_dict(state_dict)
    model.to(cfg["DEVICE"])
    if cfg["MODEL_TYPE"] == "demucs_contra":
        model = model.generator

    print(f"Đã tải mô hình từ: {cfg['CHECKPOINT_PATH']}")

    track_names = [
        d for d in sorted(os.listdir(cfg["TEST_DIR"]))
        if os.path.isdir(os.path.join(cfg["TEST_DIR"], d))
    ]

    all_scores = []

    for track in tqdm(track_names, desc="Evaluating Songs"):
        track_dir = os.path.join(cfg["TEST_DIR"], track)
        mix_path = os.path.join(track_dir, "mixture.wav")
        
        if not os.path.exists(mix_path):
            continue

        mix_audio, sr = torchaudio.load(mix_path)
        mix_tensor = mix_audio.unsqueeze(0).to(cfg["DEVICE"])
        
        target_dict = {}
        for src in SOURCES:
            src_path = os.path.join(track_dir, f"{src}.wav")
            target_dict[src] = load_wav_as_numpy(src_path)

        estimates_tensor = apply_model_overlap(
            model,
            mix_tensor,
            cfg["SEGMENT_SEC"],
            cfg["OVERLAP_RATIO"],
            sr,
            contra=cfg["MODEL_TYPE"] == "demucs_contra"
        )

        estimates_tensor = estimates_tensor.squeeze(0).cpu().numpy()
        ref_stack = np.stack([target_dict[src] for src in SOURCES])
        
        est_stack = np.stack([
            np.transpose(estimates_tensor[i], (1, 0)) for i in range(4)
        ])

        sdr, isr, sir, sar = museval.evaluate(ref_stack, est_stack)

        for i, src in enumerate(SOURCES):
            all_scores.append({
                'track': track,
                'target': src,
                'SDR': np.nanmedian(sdr[i]),
                'SIR': np.nanmedian(sir[i]),
                'SAR': np.nanmedian(sar[i]),
                'ISR': np.nanmedian(isr[i])
            })
        
        print(f"  -> Xong: SDR Drums = {np.nanmedian(sdr[0]):.2f} dB, Vocals = {np.nanmedian(sdr[3]):.2f} dB")

    print("\n========== TỔNG HỢP KẾT QUẢ ==========")
    final_df = pd.DataFrame(all_scores)
    
    summary_df = final_df.groupby('target')[['SDR', 'SIR', 'SAR', 'ISR']].median()
    
    print("\n--- BẢNG ĐIỂM TRUNG VỊ ---")
    print(summary_df)
    
    summary_df.to_csv(cfg["OUTPUT_CSV"])
    print(f"\n[THÀNH CÔNG] Đã lưu: {cfg['OUTPUT_CSV']}")