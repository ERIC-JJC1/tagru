# models/informer_gridse.py
import torch
import torch.nn as nn

from layers.Transformer_EncDec import Decoder, DecoderLayer, Encoder, EncoderLayer, ConvLayer
from layers.SelfAttention_Family import ProbAttention, FullAttention, AttentionLayer
from layers.Embed import DataEmbedding
# 说明：Informer 的官方实现里 Decoder 的第二个注意力用的是 FullAttention，这里补上 FullAttention 的 import。

class _InformerCore(nn.Module):
    """
    Informer 内核在“状态空间 S”里工作：enc_in = dec_in = c_out = state_dim
    """
    def __init__(self, state_dim, d_model=256, n_heads=4, d_ff=512,
                 e_layers=2, d_layers=1, factor=3, dropout=0.1,
                 embed='fixed', freq='h', activation='gelu',
                 distil=True, output_attention=False):
        super().__init__()
        self.pred_len = None       # 由外层决定 label/pred 切分
        self.output_attention = output_attention

        self.enc_embedding = DataEmbedding(state_dim, d_model, embed, freq, dropout)
        self.dec_embedding = DataEmbedding(state_dim, d_model, embed, freq, dropout)

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        ProbAttention(False, factor, attention_dropout=dropout,
                                      output_attention=output_attention),
                        d_model, n_heads
                    ),
                    d_model, d_ff, dropout=dropout, activation=activation
                ) for _ in range(e_layers)
            ],
            [
                ConvLayer(d_model) for _ in range(e_layers - 1)
            ] if distil else None,
            norm_layer=torch.nn.LayerNorm(d_model)
        )

        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(
                        ProbAttention(True, factor, attention_dropout=dropout, output_attention=False),
                        d_model, n_heads
                    ),
                    AttentionLayer(
                        FullAttention(False, factor, attention_dropout=dropout, output_attention=False),
                        d_model, n_heads
                    ),
                    d_model, d_ff, dropout=dropout, activation=activation
                ) for _ in range(d_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model),
            projection=nn.Linear(d_model, state_dim, bias=True)
        )

    def forward(self, x_enc_s, x_mark_enc, x_dec_s, x_mark_dec,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):
        enc_out = self.enc_embedding(x_enc_s, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=enc_self_mask)

        dec_out = self.dec_embedding(x_dec_s, x_mark_dec)
        dec_out = self.decoder(dec_out, enc_out, x_mask=dec_self_mask, cross_mask=dec_enc_mask)

        if self.output_attention:
            return dec_out, attns
        return dec_out


class InformerGridSE(nn.Module):
    """
    统一 GridSE 接口：
      forward(z, feat, ...) -> [B, W, S]
    流程：
      1) [B,W,(M+F)]  --meas2state-->  [B,W,S]
      2) Informer 在 S 维运行（Encoder/Decoder）
      3) 仅取后半窗为预测段，并回填到长度 W
    """
    def __init__(self, meas_dim, feat_dim, state_dim, d_model=256, n_heads=4, d_ff=512,
                 e_layers=2, d_layers=1, factor=3, dropout=0.1,
                 activation='gelu', distil=True, mark_dim: int = 4):
        super().__init__()
        self.meas_dim = meas_dim
        self.feat_dim = feat_dim
        self.state_dim = state_dim
        self.mark_dim = int(mark_dim)

        in_dim = meas_dim + feat_dim
        self.meas2state = nn.Linear(in_dim, state_dim)

        self.core = _InformerCore(
            state_dim=state_dim, d_model=d_model, n_heads=n_heads, d_ff=d_ff,
            e_layers=e_layers, d_layers=d_layers, factor=factor, dropout=dropout,
            embed='fixed', freq='h', activation=activation, distil=distil,
            output_attention=False
        )

    def _marks(self, B, L, device):
        return torch.zeros(B, L, self.mark_dim, device=device)

    def forward(self, z, feat=None, **kwargs):
        B, W, M = z.shape
        x = torch.cat([z, feat], dim=-1) if feat is not None else z  # [B,W,M+F]
        x_s = self.meas2state(x)                                     # [B,W,S]

        # 半窗预测
        label_len = W // 2
        pred_len  = W - label_len

        # decoder 值与标记
        x_dec_hist = x_s[:, -label_len:, :]                                   # [B,label_len,S]
        x_dec_fut  = torch.zeros(B, pred_len, self.state_dim, device=z.device)
        x_dec_s = torch.cat([x_dec_hist, x_dec_fut], dim=1)                    # [B,label_len+pred_len,S]

        mark_enc = self._marks(B, W, z.device)
        mark_dec = torch.cat([mark_enc[:, -label_len:, :],
                              mark_enc[:, -1:, :].expand(-1, pred_len, -1)], dim=1)

        dec_all = self.core(x_s, mark_enc, x_dec_s, mark_dec)                  # [B,label_len+pred_len,S]
        y_pred = dec_all[:, -pred_len:, :]

        out = torch.zeros(B, W, self.state_dim, device=z.device)
        out[:, -pred_len:, :] = y_pred
        return out
