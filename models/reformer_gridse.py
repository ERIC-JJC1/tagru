# models/reformer_gridse.py
import torch
import torch.nn as nn

from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import ReformerLayer
from layers.Embed import DataEmbedding

class _ReformerCore(nn.Module):
    """
    Reformer（encoder-only）在状态空间 S 里工作。
    这里采用“BERT 风格”的做法：把 enc 与 pred 的占位一并喂给 encoder，末端投影到 S。
    """
    def __init__(self, state_dim, d_model=256, n_heads=4, d_ff=512,
                 e_layers=2, bucket_size=4, n_hashes=4, dropout=0.1,
                 embed='fixed', freq='h', activation='gelu', output_attention=False):
        super().__init__()
        self.output_attention = output_attention

        self.enc_embedding = DataEmbedding(state_dim, d_model, embed, freq, dropout)
        self.encoder = Encoder(
            [
                EncoderLayer(
                    ReformerLayer(None, d_model, n_heads, bucket_size=bucket_size, n_hashes=n_hashes),
                    d_model, d_ff, dropout=dropout, activation=activation
                ) for _ in range(e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model)
        )
        self.proj = nn.Linear(d_model, state_dim, bias=True)

    def forward(self, x_enc_s, x_mark_enc, x_dec_s, x_mark_dec, enc_self_mask=None):
        # 拼接 enc + pred 占位，全部送入 encoder
        x_all = torch.cat([x_enc_s, x_dec_s[:, - (x_dec_s.size(1) - x_enc_s.size(1)):, :]], dim=1)
        m_all = torch.cat([x_mark_enc, x_mark_dec[:, - (x_dec_s.size(1) - x_enc_s.size(1)):, :]], dim=1)

        h = self.enc_embedding(x_all, m_all)
        h, attns = self.encoder(h, attn_mask=enc_self_mask)
        y = self.proj(h)  # [B, L_all, S]
        if self.output_attention:
            return y, attns
        return y


class ReformerGridSE(nn.Module):
    """
    统一 GridSE 接口：
      forward(z, feat, ...) -> [B, W, S]
    """
    def __init__(self, meas_dim, feat_dim, state_dim, d_model=256, n_heads=4, d_ff=512,
                 e_layers=2, bucket_size=4, n_hashes=4, dropout=0.1,
                 activation='gelu', mark_dim: int = 4):
        super().__init__()
        self.meas_dim = meas_dim
        self.feat_dim = feat_dim
        self.state_dim = state_dim
        self.mark_dim = int(mark_dim)

        in_dim = meas_dim + feat_dim
        self.meas2state = nn.Linear(in_dim, state_dim)

        self.core = _ReformerCore(
            state_dim=state_dim, d_model=d_model, n_heads=n_heads, d_ff=d_ff,
            e_layers=e_layers, bucket_size=bucket_size, n_hashes=n_hashes,
            dropout=dropout, embed='fixed', freq='h', activation=activation,
            output_attention=False
        )

    def _marks(self, B, L, device):
        return torch.zeros(B, L, self.mark_dim, device=device)

    def forward(self, z, feat=None, **kwargs):
        B, W, M = z.shape
        x = torch.cat([z, feat], dim=-1) if feat is not None else z      # [B,W,M+F]
        x_s = self.meas2state(x)                                         # [B,W,S]

        label_len = W // 2
        pred_len  = W - label_len

        # decoder 端只作为“未来占位”供拼接（仍在 S 维）
        x_dec_hist = x_s[:, -label_len:, :]
        x_dec_fut  = torch.zeros(B, pred_len, self.state_dim, device=z.device)
        x_dec_s = torch.cat([x_dec_hist, x_dec_fut], dim=1)              # [B,label_len+pred_len,S]

        m_enc = self._marks(B, W, z.device)
        m_dec = torch.cat([m_enc[:, -label_len:, :],
                           m_enc[:, -1:, :].expand(-1, pred_len, -1)], dim=1)

        y_all = self.core(x_s, m_enc, x_dec_s, m_dec)                    # [B, W + pred_len, S]
        y_pred = y_all[:, -pred_len:, :]

        out = torch.zeros(B, W, self.state_dim, device=z.device)
        out[:, -pred_len:, :] = y_pred
        return out
