import torch
import torch.nn.functional as F


def dual_view_loss(y, periodic, residual, F_low):
    """双视图损失函数
    将预测结果分解为低频（周期性）和高频（残差）分量，分别计算损失
    
    Args:
        y (torch.Tensor): 最终预测结果 [B, T, N]
        periodic (torch.Tensor): 预测的周期性模式 [B, T, N]
        residual (torch.Tensor): 预测的残差 [B, T, N]
        F_low (int): 低频分量的频率阈值
        
    Returns:
        tuple: (低频损失, 高频损失)
    """
    # 对预测结果进行FFT，转换到频域 [B, T, N] -> [B, T/2+1, N]
    y_fft = torch.fft.rfft(y, dim=1)

    # 提取低频分量（前F_low个频率）
    low_fft = torch.zeros_like(y_fft)
    low_fft[:, :F_low] = y_fft[:, :F_low]

    # 提取高频分量（F_low及以上频率）
    high_fft = torch.zeros_like(y_fft)
    high_fft[:, F_low:] = y_fft[:, F_low:]

    # 将低频分量转换回时域 [B, T/2+1, N] -> [B, T, N]
    low_time = torch.fft.irfft(low_fft, n=y.size(1), dim=1)
    # 将高频分量转换回时域 [B, T/2+1, N] -> [B, T, N]
    high_time = torch.fft.irfft(high_fft, n=y.size(1), dim=1)

    # 计算周期性模式与低频分量的损失
    loss_low = F.mse_loss(periodic, low_time)
    # 计算残差与高频分量的损失
    loss_high = F.mse_loss(residual, high_time)

    return loss_low, loss_high


