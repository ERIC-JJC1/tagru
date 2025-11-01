# models/dlinear_gridse.py
import torch
import torch.nn as nn

class DLinearGridSE(nn.Module):
    """
    DLinear baseline adapted to GridSE windows:
      Input : z [B, W, M] (+ optional feat)
      Output: x_hat [B, W, S]  (S=2*Nbus; [Vm, Va])

    结构：
      1) 通道映射: 先把 (M [+ F]) 映射到 d_model
      2) 时间线性核: 对每个通道用 Linear(W->W)（shared or per-channel）
      3) 输出映射: d_model -> S
    """
    def __init__(self, meas_dim, feat_dim, state_dim, d_model=256, share_time_kernel=True, dropout=0.0):
        super().__init__()
        self.meas_dim = meas_dim
        self.feat_dim = feat_dim
        self.state_dim = state_dim
        in_dim = meas_dim + feat_dim

        self.in_proj = nn.Linear(in_dim, d_model, bias=True)
        self.dropout = nn.Dropout(dropout)

        self.share_time_kernel = share_time_kernel
        self.time_linear = None  # 延迟构建：等到知道 W 再建

        self.out_proj = nn.Linear(d_model, state_dim, bias=True)
        self.act = nn.GELU()

    def _build_time_kernel(self, W, d_model, device):
        # 线性核：对“时间维”做 W->W 的映射
        if self.share_time_kernel:
            self.time_linear = nn.Linear(W, W, bias=False).to(device)
        else:
            # per-channel kernel: (d_model 个独立的 W->W)
            self.time_linear = nn.ModuleList([nn.Linear(W, W, bias=False).to(device) for _ in range(d_model)])

    def forward(self, z, feat=None, **kwargs):
        """
        z:    [B, W, M]
        feat: [B, W, F] or None
        return: x_hat [B, W, S]
        """
        B, W, M = z.shape
        F = 0
        if feat is not None:
            F = feat.shape[2]
            x = torch.cat([z, feat], dim=-1)   # [B,W, M+F]
        else:
            x = z

        x = self.in_proj(x)                    # [B,W,d_model]
        x = self.act(x)
        x = self.dropout(x)

        if self.time_linear is None:
            self._build_time_kernel(W, x.shape[-1], x.device)

        # 把时间维当作“特征”送入线性核：对每个通道做 W->W
        # 交换 -> [B, d_model, W]
        x_t = x.transpose(1, 2).contiguous()
        if self.share_time_kernel:
            x_t = self.time_linear(x_t)        # 共享核
        else:
            outs = []
            for i in range(x_t.shape[1]):
                outs.append(self.time_linear[i](x_t[:, i, :]).unsqueeze(1))
            x_t = torch.cat(outs, dim=1)
        # 还原 -> [B, W, d_model]
        x = x_t.transpose(1, 2).contiguous()

        x = self.out_proj(x)                   # [B,W,S]
        return x
