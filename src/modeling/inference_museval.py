import os
import torch
import torchaudio
import numpy as np
import soundfile as sf
import museval
import pandas as pd
from tqdm import tqdm
from contragan import DemucsContra
from demucs_v2 import Demucs
from waveunet import UnetAudioSeparator
from tasnet import ConvTasNet

# ==========================================
# CẤU HÌNH ĐƯỜNG DẪN & THÔNG SỐ
# ==========================================
CHECKPOINT_PATH = "/workspace/music_demucs_contra/models/demucs_contra_latest.pt" # Dùng file BEST
model_name = "demucs_contra"  # Chọn model để đánh giá: "demucs_contra", "demucs_v2", "waveunet", "tasnet"
OVERLAP_RATIO = 0.75

TEST_DIR = "/workspace/music_demucs_contra/data/test"                   # Thư mục chứa tập test MUSDB18
SOURCES = ["drums", "bass", "other", "vocals"]
SAMPLE_RATE = 44100
SEGMENT_SEC = 4.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_CSV = f"/workspace/music_demucs_contra/eval_res/{model_name}_{OVERLAP_RATIO}.csv"

# ==========================================
# HÀM XỬ LÝ LÕI
# ==========================================
def apply_model_overlap(model, mix_tensor, segment_sec, overlap_ratio, sr):
    """ Tách nguồn bằng Overlap-Add chống méo tiếng ở mép nối """
    model.eval()
    window_length = int(segment_sec * sr)
    stride = int(window_length * (1.0 - overlap_ratio))
    
    batch, channels, total_length = mix_tensor.shape
    out_tensor = torch.zeros((batch, 4, channels, total_length), device=mix_tensor.device)
    sum_weight = torch.zeros((total_length,), device=mix_tensor.device)
    window = torch.hann_window(window_length, device=mix_tensor.device)
    
    with torch.no_grad():
        for start in range(0, total_length, stride):
            end = start + window_length
            pad_length = 0
            if end > total_length:
                pad_length = end - total_length
                end = total_length
                
            mix_chunk = mix_tensor[:, :, start:end]
            if pad_length > 0:
                mix_chunk = torch.nn.functional.pad(mix_chunk, (0, pad_length))
            
            if model_name == "demucs_contra":
                _, _, chunk_out = model(mix_chunk) # [1, 4, 2, win_len]
            else:
                chunk_out = model(mix_chunk) # [1, 4, 2, win_len]
            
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
    """ Load wav thẳng ra mảng Numpy [Time, Channels] cho museval """
    wav, sr = sf.read(path, always_2d=True, dtype="float32")
    return wav

# ==========================================
# PIPELINE CHÍNH
# ==========================================
def load_model(name = "demucs_contra", checkpoint_path = CHECKPOINT_PATH):
    if name == "demucs_contra":
        model = DemucsContra()
    elif name == "demucs_v2":
        model = Demucs()
    elif name == "waveunet":
        model = UnetAudioSeparator()
    elif name == "tasnet":
        model = ConvTasNet()
    else:
        raise ValueError(f"Model '{name}' không được hỗ trợ.")
    
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)
    
    if name == "demucs_contra":
        return model.generator  # Lấy phần Generator để tách nguồn
    return model
def main():
    print(f"========== BẮT ĐẦU ĐÁNH GIÁ TẬP TEST ==========")
    print(f"Device: {DEVICE} | Segment: {SEGMENT_SEC}s | Overlap: {OVERLAP_RATIO}")
    
    model = load_model(model_name, CHECKPOINT_PATH)
    print(f"Đã tải mô hình từ: {CHECKPOINT_PATH}")

    # Lấy danh sách các bài hát trong tập Test
    track_names = [d for d in sorted(os.listdir(TEST_DIR)) 
                   if os.path.isdir(os.path.join(TEST_DIR, d))]
    all_scores = []

    # 2. Vòng lặp chấm điểm từng bài hát
    for track in tqdm(track_names, desc="Evaluating Songs"):
        track_dir = os.path.join(TEST_DIR, track)
        mix_path = os.path.join(track_dir, "mixture.wav")
        
        if not os.path.exists(mix_path):
            continue

        # Đọc bản Mix và đưa lên GPU
        mix_audio, sr = torchaudio.load(mix_path)
        mix_tensor = mix_audio.unsqueeze(0).to(DEVICE) # [1, 2, Time]
        
        # Đọc Ground Truth (Bản chuẩn) vào Dictionary định dạng Numpy [Time, Channels]
        target_dict = {}
        for src in SOURCES:
            src_path = os.path.join(track_dir, f"{src}.wav")
            target_dict[src] = load_wav_as_numpy(src_path)

        # Chạy Inference bằng model
        estimates_tensor = apply_model_overlap(model, mix_tensor, SEGMENT_SEC, OVERLAP_RATIO, sr)
        # Biến đổi Output Tensor thành Dictionary định dạng Numpy [Time, Channels]
        estimates_tensor = estimates_tensor.squeeze(0).cpu().numpy() # [4, 2, Time]
        ref_stack = np.stack([target_dict[src] for src in SOURCES])
        
        # Transpose đầu ra dự đoán từ [Channels, Time] sang [Time, Channels] rồi stack
        est_stack = np.stack([np.transpose(estimates_tensor[i], (1, 0)) for i in range(4)])

        # Gọi hàm evaluate chuẩn. Nó trả về 4 ma trận: sdr, isr, sir, sar
        # Mỗi ma trận có shape là (4, số_frames_1_giây)
        sdr, isr, sir, sar = museval.evaluate(ref_stack, est_stack)
        # Lấy điểm trung vị (Median) bỏ qua các giá trị NaN và đưa vào danh sách tổng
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
    
    # 3. Tổng hợp số liệu và Lưu báo cáo
    print("\n========== TỔNG HỢP KẾT QUẢ ==========")
    final_df = pd.DataFrame(all_scores)
    
    # Tính Median trên toàn bộ 50 bài hát của tập Test
    summary_df = final_df.groupby('target')[['SDR', 'SIR', 'SAR', 'ISR']].median()
    
    print("\n--- BẢNG ĐIỂM TRUNG VỊ (MEDIAN) TRÊN TOÀN BỘ TẬP TEST ---")
    print(summary_df)
    
    summary_df.to_csv(OUTPUT_CSV)
    print(f"\n[THÀNH CÔNG] Đã lưu báo cáo ra file: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()