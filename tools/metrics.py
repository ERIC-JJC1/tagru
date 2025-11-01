# 位置: tools/metrics.py
import torch
import numpy as np
import math

def theta_wrap(pred_rad, gt_rad):
    """
    计算角度的最小弧度差 (pred - gt), 范围 [-pi, pi].
    支持 torch.Tensor 和 np.ndarray
    """
    if isinstance(pred_rad, torch.Tensor):
        # 使用 torch.remainder 确保兼容性
        return torch.remainder(pred_rad - gt_rad + math.pi, 2 * math.pi) - math.pi
    else:
        # 假设为 numpy
        return (pred_rad - gt_rad + math.pi) % (2 * math.pi) - math.pi

# <<< MODIFIED: Added state_order_pred and state_order_true >>>
def rmse_metrics(x_pred, x_true, state_order_pred='vm_va', state_order_true='va_vm'):
    """
    使用 Numpy 计算 RMSE (仅用于评估，不可微分)
    x_pred, x_true: (..., 2*N)

    参数:
        state_order_pred (str): 预测值 x_pred 中 Vm 和 Va 的顺序 ('vm_va' 或 'va_vm')。
        state_order_true (str): 真值 x_true 中 Vm 和 Va 的顺序 ('vm_va' 或 'va_vm')。
    """
    # 确保在 CPU 和 Numpy 上
    x_pred_np = x_pred.detach().cpu().numpy() if isinstance(x_pred, torch.Tensor) else np.array(x_pred)
    x_true_np = x_true.detach().cpu().numpy() if isinstance(x_true, torch.Tensor) else np.array(x_true)

    # 处理可能的 NaN 值 (例如 WLS 失败) - 替换为 0 或其他策略?
    # 替换为 0 可能会低估误差，但避免计算失败。或者在调用处处理。
    # 这里暂时不处理，让 np.mean 忽略 NaN (如果 numpy 版本支持 nanmean)
    # 或者在计算前检查
    if np.isnan(x_pred_np).any():
        print("警告: 预测值 x_pred 中包含 NaN！RMSE 结果可能不准确。")
        #可以选择返回 NaN 或继续计算（可能出错）
        # return float('nan'), float('nan')
        # 暂时替换为 0 继续
        x_pred_np = np.nan_to_num(x_pred_np)


    N = x_true_np.shape[-1] // 2

    # --- 根据 state_order 解包预测值 ---
    if state_order_pred == 'va_vm':
        va_pred, vm_pred = x_pred_np[..., :N], x_pred_np[..., N:]
    elif state_order_pred == 'vm_va':
        vm_pred, va_pred = x_pred_np[..., :N], x_pred_np[..., N:]
    else:
        raise ValueError(f"未知的 state_order_pred: {state_order_pred}")

    # --- 根据 state_order 解包真值 ---
    if state_order_true == 'va_vm':
        va_true, vm_true = x_true_np[..., :N], x_true_np[..., N:]
    elif state_order_true == 'vm_va':
        vm_true, va_true = x_true_np[..., :N], x_true_np[..., N:]
    else:
        raise ValueError(f"未知的 state_order_true: {state_order_true}")

    # --- 计算误差 ---
    dth_rad = theta_wrap(va_pred, va_true)
    dv      = vm_pred - vm_true

    # --- 计算 RMSE ---
    # 使用 nanmean 忽略 NaN 值
    th_rmse_deg = np.sqrt(np.nanmean(dth_rad**2)) * 180.0 / math.pi
    vm_rmse_pu  = np.sqrt(np.nanmean(dv**2))

    return float(th_rmse_deg), float(vm_rmse_pu)
# <<< END MODIFIED >>>


class StateLoss(torch.nn.Module):
    """
    来自 train_refine_baseline.py 的监督损失 (MSE)
    """
    # <<< MODIFIED: Default state_order to 'va_vm' consistent with dataset >>>
    def __init__(self, bus_count: int, w_theta: float = 2.0, w_vm: float = 1.0, state_order='va_vm'):
        super().__init__()
        self.N = bus_count
        self.wt, self.wv = w_theta, w_vm
        self.state_order = state_order # Expected order of x_hat and x_true
        self.mse_loss = torch.nn.MSELoss(reduction='mean')
    # <<< END MODIFIED >>>

    def forward(self, x_hat, x_true):
        N = self.N

        # Assume x_hat and x_true have the SAME order specified by self.state_order
        if self.state_order == 'va_vm':
            va_hat, vm_hat = x_hat[..., :N], x_hat[..., N:]
            va_true, vm_true = x_true[..., :N], x_true[..., N:]
        elif self.state_order == 'vm_va':
            vm_hat, va_hat = x_hat[..., :N], x_hat[..., N:]
            vm_true, va_true = x_true[..., :N], x_true[..., N:]
        else:
            raise ValueError(f"Unknown state_order: {self.state_order}")

        dth = theta_wrap(va_hat, va_true)
        dv  = vm_hat - vm_true

        l_th = self.mse_loss(dth, torch.zeros_like(dth))
        l_v  = self.mse_loss(dv, torch.zeros_like(dv))

        loss = self.wt * l_th + self.wv * l_v
        return loss, (l_th.detach(), l_v.detach())
