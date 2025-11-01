# models/transformer_gridse.py
import torch
import torch.nn as nn

from layers.Transformer_EncDec import Decoder, DecoderLayer, Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding

class _TransformerCore(nn.Module):
    """
    Vanilla Transformer 在状态空间 S 里工作：enc_in = dec_in = c_out = state_dim
    """
    def __init__(self, state_dim, d_model=256, n_heads=4, d_ff=512,
                 e_layers=2, d_layers=1, factor=3, dropout=0.1,
                 embed='fixed', freq='h', activation='gelu',
                 output_attention=False):
        super().__init__()
        self.output_attention = output_attention

        self.enc_embedding = DataEmbedding(state_dim, d_model, embed, freq, dropout)
        self.dec_embedding = DataEmbedding(state_dim, d_model, embed, freq, dropout)

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, factor, attention_dropout=dropout,
                                      output_attention=output_attention),
                        d_model, n_heads
                    ),
                    d_model, d_ff, dropout=dropout, activation=activation
                ) for _ in range(e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model)
        )

        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(
                        FullAttention(True, factor, attention_dropout=dropout, output_attention=False),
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


class TransformerGridSE(nn.Module):
    """
    统一 GridSE 接口：
      forward(z, feat, ...) -> [B, W, S]
    """
    def __init__(self, meas_dim, feat_dim, state_dim, d_model=256, n_heads=4, d_ff=512,
                 e_layers=2, d_layers=1, factor=3, dropout=0.1,
                 activation='gelu', mark_dim: int = 4):
        super().__init__()
        self.meas_dim = meas_dim
        self.feat_dim = feat_dim
        self.state_dim = state_dim
        self.mark_dim = int(mark_dim)

        in_dim = meas_dim + feat_dim
        self.meas2state = nn.Linear(in_dim, state_dim)

        self.core = _TransformerCore(
            state_dim=state_dim, d_model=d_model, n_heads=n_heads, d_ff=d_ff,
            e_layers=e_layers, d_layers=d_layers, factor=factor, dropout=dropout,
            embed='fixed', freq='h', activation=activation, output_attention=False
        )

    def _marks(self, B, L, device):
        return torch.zeros(B, L, self.mark_dim, device=device)

    def forward(self, z, feat=None, **kwargs):
        B, W, M = z.shape
        x = torch.cat([z, feat], dim=-1) if feat is not None else z      # [B,W,M+F]
        x_s = self.meas2state(x)                                         # [B,W,S]

        label_len = W // 2
        pred_len  = W - label_len

        x_dec_hist = x_s[:, -label_len:, :]
        x_dec_fut  = torch.zeros(B, pred_len, self.state_dim, device=z.device)
        x_dec_s = torch.cat([x_dec_hist, x_dec_fut], dim=1)              # [B,label_len+pred_len,S]

        m_enc = self._marks(B, W, z.device)
        m_dec = torch.cat([m_enc[:, -label_len:, :],
                           m_enc[:, -1:, :].expand(-1, pred_len, -1)], dim=1)

        dec_all = self.core(x_s, m_enc, x_dec_s, m_dec)                  # [B,label_len+pred_len,S]
        y_pred = dec_all[:, -pred_len:, :]

        out = torch.zeros(B, W, self.state_dim, device=z.device)
        out[:, -pred_len:, :] = y_pred
        return out
