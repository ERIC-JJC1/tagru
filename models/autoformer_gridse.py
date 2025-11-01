# models/autoformer_gridse.py
import torch
import torch.nn as nn

from layers.Embed import DataEmbedding_wo_pos
from layers.AutoCorrelation import AutoCorrelation, AutoCorrelationLayer
from layers.Autoformer_EncDec import (
    Encoder, Decoder, EncoderLayer, DecoderLayer, my_Layernorm, series_decomp
)

class AutoformerCore(nn.Module):
    """
    纯 Autoformer 内核：给 enc/dec 的值与时间标记（通道数均为 state_dim），输出解码序列（含 label_len + pred_len）。
    """
    def __init__(self, state_dim, d_model=256, n_heads=4, d_ff=512,
                 e_layers=2, d_layers=1, moving_avg=25, factor=3,
                 dropout=0.1, embed='fixed', freq='h', activation='gelu',
                 output_attention=False):
        super().__init__()
        self.output_attention = output_attention
        self.decomp = series_decomp(moving_avg)

        # 这里的 enc_in / dec_in / c_out 统一为 state_dim，避免通道不对齐
        self.enc_embedding = DataEmbedding_wo_pos(state_dim, d_model, embed, freq, dropout)
        self.dec_embedding = DataEmbedding_wo_pos(state_dim, d_model, embed, freq, dropout)

        self.encoder = Encoder(
            [EncoderLayer(
                AutoCorrelationLayer(
                    AutoCorrelation(False, factor, attention_dropout=dropout,
                                    output_attention=output_attention),
                    d_model, n_heads),
                d_model, d_ff, moving_avg=moving_avg, dropout=dropout, activation=activation
            ) for _ in range(e_layers)],
            norm_layer=my_Layernorm(d_model)
        )

        self.decoder = Decoder(
            [DecoderLayer(
                AutoCorrelationLayer(
                    AutoCorrelation(True, factor, attention_dropout=dropout, output_attention=False),
                    d_model, n_heads),
                AutoCorrelationLayer(
                    AutoCorrelation(False, factor, attention_dropout=dropout, output_attention=False),
                    d_model, n_heads),
                d_model, state_dim, d_ff, moving_avg=moving_avg, dropout=dropout, activation=activation
            ) for _ in range(d_layers)],
            norm_layer=my_Layernorm(d_model),
            projection=nn.Linear(d_model, state_dim, bias=True)
        )

    def forward(self, x_enc_s, x_mark_enc, x_dec_s, x_mark_dec,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):
        """
        x_enc_s:      [B, L_enc, S]   （已映射到状态维）
        x_mark_enc:   [B, L_enc, Dm]
        x_dec_s:      [B, L_dec, S]   （label_len + pred_len）
        x_mark_dec:   [B, L_dec, Dm]
        """
        B, L_enc, S = x_enc_s.shape
        L_dec = x_dec_s.shape[1]

        # label_len / pred_len（仅作长度保障）
        label_len = min(L_enc // 2, max(L_dec - 1, 1))
        pred_len  = L_dec - label_len

        # 在“状态空间”做分解
        seasonal_init_enc, trend_init_enc = self.decomp(x_enc_s)         # [B, L_enc, S]
        mean = torch.mean(x_enc_s, dim=1, keepdim=True)                  # [B, 1, S]
        zeros_pred = torch.zeros(B, pred_len, S, device=x_enc_s.device)  # [B, pred_len, S]

        # 解码端初值（历史 + 未来占位），通道= S
        trend_init = torch.cat(
            [trend_init_enc[:, -label_len:, :], mean.expand(-1, pred_len, -1)], dim=1
        )   # [B, L_dec, S]
        seasonal_init = torch.cat(
            [seasonal_init_enc[:, -label_len:, :], zeros_pred], dim=1
        )   # [B, L_dec, S]

        # 编码
        enc_out = self.enc_embedding(x_enc_s, x_mark_enc)        # [B, L_enc, d_model]
        enc_out, _ = self.encoder(enc_out, attn_mask=enc_self_mask)

        # 解码（dec 的值用 seasonal_init；trend 作为旁路传入）
        dec_in = self.dec_embedding(seasonal_init, x_mark_dec)   # [B, L_dec, d_model]
        seasonal_part, trend_part = self.decoder(
            dec_in, enc_out, x_mask=dec_self_mask, cross_mask=dec_enc_mask, trend=trend_init
        )
        dec_out = seasonal_part + trend_part                     # [B, L_dec, S]
        return dec_out


class AutoformerGridSE(nn.Module):
    """
    GridSE 适配：forward(z, feat, ...) -> [B, W, S]
    - 先用线性层把 (z+feat) 从 M+F 投到 S（“测量→状态”的可学习适配）。
    - Autoformer 在状态维 S 内部做分解与预测，避免通道数冲突。
    - 仍然使用后半窗为预测段；训练时只对后半窗做监督（由训练脚本处理）。
    """
    def __init__(self, meas_dim, feat_dim, state_dim, d_model=256, n_heads=4, d_ff=512,
                 e_layers=2, d_layers=1, moving_avg=25, factor=3,
                 dropout=0.1, activation='gelu', mark_dim: int = 4):
        super().__init__()
        self.meas_dim = meas_dim
        self.feat_dim = feat_dim
        self.state_dim = state_dim
        self.d_model = d_model
        self.mark_dim = int(mark_dim)

        # 关键：测量→状态的线性适配器，把通道从 (M+F) 压到 S
        in_dim = meas_dim + feat_dim
        self.meas2state = nn.Linear(in_dim, state_dim)

        # Autoformer 内核在“状态空间”里工作：enc_in = dec_in = c_out = state_dim
        self.core = AutoformerCore(
            state_dim=state_dim,
            d_model=d_model, n_heads=n_heads, d_ff=d_ff,
            e_layers=e_layers, d_layers=d_layers, moving_avg=moving_avg, factor=factor,
            dropout=dropout, embed='fixed', freq='h', activation=activation,
            output_attention=False
        )

    def _make_marks(self, B, L, device):
        # 时间标记占位（Dm=mark_dim），全 0 即可
        return torch.zeros(B, L, self.mark_dim, device=device)

    def forward(self, z, feat=None, **kwargs):
        """
        z:    [B, W, M]
        feat: [B, W, F] or None
        return: [B, W, S]
        """
        B, W, M = z.shape
        F = 0 if feat is None else feat.shape[2]
        x_enc = torch.cat([z, feat], dim=-1) if feat is not None else z      # [B, W, M+F]

        # 先把“测量维”映射到“状态维”
        x_enc_s = self.meas2state(x_enc)                                      # [B, W, S]

        # 划分 label_len / pred_len
        label_len = W // 2
        pred_len  = W - label_len

        # === Decoder 值序列（在 S 维）：历史 + 未来占位 ===
        x_dec_hist_s = x_enc_s[:, -label_len:, :]                              # [B, label_len, S]
        x_dec_future_pad_s = torch.zeros(B, pred_len, self.state_dim, device=z.device)
        x_dec_s = torch.cat([x_dec_hist_s, x_dec_future_pad_s], dim=1)         # [B, label_len+pred_len, S]

        # === 时间标记：长度必须与对应值序列一致 ===
        x_mark_enc = self._make_marks(B, W, z.device)                          # [B, W, Dm]
        dec_mark_hist = x_mark_enc[:, -label_len:, :]                           # [B, label_len, Dm]
        dec_mark_future = x_mark_enc[:, -1:, :].expand(-1, pred_len, -1)        # [B, pred_len, Dm]
        x_mark_dec = torch.cat([dec_mark_hist, dec_mark_future], dim=1)         # [B, label_len+pred_len, Dm]

        # 保险断言
        assert x_dec_s.size(1) == x_mark_dec.size(1), "decoder: value & mark length mismatch"
        assert x_enc_s.size(1) == x_mark_enc.size(1), "encoder: value & mark length mismatch"

        # Autoformer 在 S 维运行
        dec_all = self.core(x_enc_s, x_mark_enc, x_dec_s, x_mark_dec)           # [B, label_len+pred_len, S]
        y_pred = dec_all[:, -pred_len:, :]                                      # 取后半段为预测

        # 回填成长度 W：前半段置 0（训练只在预测段监督）
        out = torch.zeros(B, W, self.state_dim, device=z.device)
        out[:, -pred_len:, :] = y_pred
        return out
