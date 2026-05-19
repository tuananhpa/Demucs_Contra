import torch.nn.functional as F
def center_trim(tensor, reference):
    """
    Cắt tensor (thường là x1 từ encoder) sao cho khớp với chiều dài 
    thời gian (T) của reference.
    """

    # 2. Lấy chiều dài thời gian (T) ở trục cuối cùng
    if hasattr(reference, "size"):
        reference_length = reference.size(-1)
    else:
        # Nếu reference truyền vào đã là một số nguyên (int)
        reference_length = reference
    
    # 3. Thực hiện trim (cắt) chiều dài thời gian của tensor
    current_length = tensor.size(-1)
    delta = current_length - reference_length
    
    if delta < 0:
        raise ValueError(f"Tensor đầu vào ({current_length}) nhỏ hơn reference ({reference_length}).")
    
    if delta > 0:
        start = delta // 2
        end = start + reference_length
        # Cắt ở chiều cuối cùng (Time)
        tensor = tensor[..., start:end]
        
    return tensor

def match_length(estimate, window_length):
    est_len = estimate.shape[-1]
    tgt_len = window_length

    if est_len < tgt_len:
        pad_amount = tgt_len - est_len
        # pad 2 bên cho cân (giống center_trim ngược lại)
        pad_left = pad_amount // 2
        pad_right = pad_amount - pad_left

        estimate = F.pad(estimate, (pad_left, pad_right))

    elif est_len > tgt_len:
        estimate = center_trim(estimate, tgt_len)

    return estimate