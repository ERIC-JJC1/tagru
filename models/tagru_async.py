# models/tagru_async.py
# -*- coding: utf-8 -*-
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ===== 可选图层：若 torch_geometric 不可用，退化为恒等映射 =====
try:
    from torch_geometric.nn import TAGConv
    _HAS_PYG = True
except Exception:
    _HAS_PYG = False
    class TAGConv(nn.Module):
        def __init__(self, in_channels, out_channels, K=3):
            super().__init__()
            self.lin = nn.Linear(in_channels, out_channels)
        def forward(self, x, edge_index, edge_weight=None):
            return self.lin(x)

# =============== 小工具 ===============
def _angle_wrap(rad: torch.Tensor) -> torch.Tensor:
    return (rad + math.pi) % (2 * math.pi) - math.pi

# =============== 异步对齐模块 ===============
class AsyncAligner(nn.Module):
    """
    对每个测量通道做局部时间窗的软对齐+插补。
    输入:
        z:    [B, W, M]  原始量测（含未采样处“前值占位”亦可）
        m:    [B, W, M]  采样掩码(0/1)
        R:    [B, W, M]  方差
    超参:
        k_align:   对齐核大小(奇数)，例如 5 或 7
        hidden:    生成对齐权的隐层维度
    输出:
        z_aligned: [B, W, M] 已按时间对齐/平滑后的量测
        w_norm:    [B, W, M, k_align] 每个通道的归一化对齐权(便于可视化/调参)
    """
    def __init__(self, k_align: int = 5, hidden: int = 64):
        super().__init__()
        assert k_align % 2 == 1, "k_align 必须是奇数"
        self.k = k_align
        pad = k_align // 2
        self.pad = pad

        in_ch = 3  # [z, m, log_invR]
        self.proj = nn.Sequential(
            nn.Linear(in_ch, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
        )
        # 生成对齐核权（深度可分离：每个通道独立）
        self.gen_kernel = nn.Conv1d(
            in_channels=hidden, out_channels=hidden, kernel_size=1, groups=hidden, bias=True
        )
        # 通道维再映射回 1 通道（每个测量通道独立生成一个 k 权重）
        self.to_k = nn.Linear(hidden, self.k)

    def forward(self, z: torch.Tensor, m: torch.Tensor, R: torch.Tensor):
        B, W, M = z.shape
        eps = 1e-8
        log_invR = torch.log(1.0 / (R + eps))  # 方差越大，信息越少

        # 逐通道生成权（实现为把 M 个通道展开批维处理，最后再折回）
        zf = torch.stack([z, m, log_invR], dim=-1)  # [B, W, M, 3]
        zf = zf.view(B * M, W, 3)

        h = self.proj(zf)            # [BM, W, H]
        h = h.transpose(1, 2)         # [BM, H, W] -> 1D conv 输入
        h = self.gen_kernel(h)        # 深度可分离 conv，不改变长度
        h = h.transpose(1, 2)         # [BM, W, H]
        k_logits = self.to_k(h)       # [BM, W, k]
        # softmax 得邻域内权重
        w = F.softmax(k_logits, dim=-1)  # [BM, W, k]

        # 用 unfold/gather 做局部加权汇聚
        # 先 padding 再对时间维做滑窗
        zbm = z.view(B * M, W, 1).transpose(1, 2)  # [BM, 1, W]
        zpad = F.pad(zbm, (self.pad, self.pad), mode="replicate")  # [BM, 1, W+2p]
        # 展开邻域窗口 -> [BM, 1, W, k]
        z_win = zpad.unfold(dimension=2, size=self.k, step=1)  # [BM, 1, W, k]
        # 权重 [BM, W, k] -> [BM, 1, W, k]
        w4 = w.unsqueeze(1)
        z_aligned = (z_win * w4).sum(dim=-1)  # [BM, 1, W]
        z_aligned = z_aligned.transpose(1, 2).squeeze(1)  # [BM, W]
        z_aligned = z_aligned.view(B, M, W).transpose(1, 2).contiguous()  # [B, W, M]

        # 输出每通道的权，便于诊断
        w_norm = w.view(B, M, W, self.k).transpose(1, 2).contiguous()  # [B, W, M, k]
        return z_aligned, w_norm

# =============== 通道压缩(Attention Pool) ===============
class ChannelPool(nn.Module):
    """
    把 [B, W, M] 的通道映射为逐时刻一个 embedding: [B, W, C]
    利用 m 和 log_invR 做加权注意力，强调“已采样 + 低方差”的通道。
    """
    def __init__(self, in_ch=3, emb=128):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(in_ch, emb),
            nn.ReLU(inplace=True),
            nn.Linear(emb, 1)  # 得到每通道分数
        )
        self.proj = nn.Linear(in_ch, emb)

    def forward(self, z_aln, m, R):
        eps = 1e-8
        log_invR = torch.log(1.0 / (R + eps))
        feat = torch.stack([z_aln, m, log_invR], dim=-1)  # [B, W, M, 3]

        score = self.score(feat)  # [B, W, M, 1]
        score = score.squeeze(-1) # [B, W, M]
        att = F.softmax(score, dim=-1)  # 通道维归一

        v = self.proj(feat)  # [B, W, M, emb]
        pooled = (att.unsqueeze(-1) * v).sum(dim=2)  # [B, W, emb]
        return pooled, att

# =============== 图编码（可选） ===============
class TAGConvStack(nn.Module):
    def __init__(self, in_dim, hidden=128, layers=2, K=3, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([TAGConv(in_dim if i == 0 else hidden, hidden, K=K) for i in range(layers)])
        self.act = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_node, edge_index, edge_weight=None):
        # x_node: [B, W, N, F] -> 合并 B*W
        B, W, N, Fdim = x_node.shape
        x = x_node.view(B * W, N, Fdim)
        x = x.view(B * W * N, Fdim)
        # 简单：对每个时刻用相同图
        for g in self.layers:
            x = g(x, edge_index, edge_weight)
            x = self.act(x)
            x = self.dropout(x)
        x = x.view(B, W, N, -1)
        return x

# =============== 主模型 ===============
class TAGRUAsync(nn.Module):
    """
    异步对齐 + 时序GRU + (可选)图卷积 + 门控融合 + 解码到 [Vm, Va]
    """
    def __init__(
        self,
        meas_dim: int,     # M
        feat_dim: int,     # F (可为 0)
        state_dim: int,    # 2N
        hidden_dim: int = 256,
        num_layers: int = 2,
        gnn_hidden: int = 128,
        gnn_layers: int = 2,
        k_align: int = 5,
        use_graph: bool = True,
    ):
        super().__init__()
        self.M = meas_dim
        self.F = feat_dim
        self.S = state_dim
        self.N = state_dim // 2
        self.use_graph = use_graph and _HAS_PYG

        # 异步对齐
        self.aligner = AsyncAligner(k_align=k_align, hidden=64)
        self.chan_pool = ChannelPool(in_ch=3, emb=hidden_dim)

        # 时序编码(测量侧)
        self.temporal_enc = nn.GRU(
            input_size=hidden_dim + feat_dim, hidden_size=hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=0.1 if num_layers > 1 else 0.0
        )

        # 图编码(可选)：简单使用节点常数特征或外部 feat 生成节点特征
        if self.use_graph:
            self.node_proj = nn.Linear(feat_dim if feat_dim > 0 else 1, gnn_hidden)
            self.gstack = TAGConvStack(in_dim=gnn_hidden, hidden=gnn_hidden, layers=gnn_layers, K=3, dropout=0.0)
            self.graph_pool = nn.AdaptiveAvgPool2d((None, 1))  # [B,W,N,H] -> [B,W,1,H] -> squeeze成 [B,W,H]
            self.post_graph = nn.Linear(gnn_hidden, hidden_dim)
        else:
            self.dummy_node_token = nn.Parameter(torch.zeros(1, 1, self.N, 1))

        # 融合
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * (2 if self.use_graph else 1), hidden_dim),
            nn.Sigmoid()
        )

        # 解码头
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, self.S)  # [Vm, Va]
        )

    def forward(self, z, m, R, feat=None, A_time=None, E_time=None, edge_index=None, edge_weight=None):
        """
        z,m,R: [B,W,M]
        feat:  [B,W,F] 或 None
        A_time/E_time: 兼容占位，不在此处直接使用（你的数据里若无图边随时间变化，可忽略）
        """
        B, W, M = z.shape
        if feat is None or feat.numel() == 0:
            feat = torch.zeros(B, W, self.F, device=z.device)

        # 1) 异步对齐
        z_aln, _ = self.aligner(z, m, R)            # [B,W,M]
        z_emb, _ = self.chan_pool(z_aln, m, R)      # [B,W,H]

        # 2) 时序编码（测量侧）
        h_in = torch.cat([z_emb, feat], dim=-1)     # [B,W,H+F]
        h_seq, _ = self.temporal_enc(h_in)          # [B,W,H]

        # 3) 图编码（节点 -> 池化到序列）(可选)
        if self.use_graph:
            # 节点特征：简单把全局 feat 广播到每个节点；若你有 node_feat，可替换这里
            if self.F > 0:
                node_feat = feat.unsqueeze(2).repeat(1, 1, self.N, 1)   # [B,W,N,F]
            else:
                node_feat = self.dummy_node_token.expand(B, W, self.N, 1)  # 常数token

            node_h = self.node_proj(node_feat)      # [B,W,N,Hg]
            # 需要 edge_index/edge_weight，若上游以稀疏边给出，可传进来；这里若为空，则退化恒等
            if edge_index is None:
                # 退化：不做图卷积
                g_out = node_h
            else:
                g_out = self.gstack(node_h, edge_index, edge_weight)  # [B,W,N,Hg]
            # 池化到图全局 token
            g_pool = self.graph_pool(g_out.transpose(2, 3)).squeeze(-1)  # [B,W,Hg]
            g_seq = self.post_graph(g_pool)                              # [B,W,H]
            # 4) 门控融合
            gate = self.gate(torch.cat([h_seq, g_seq], dim=-1))          # [B,W,H]
            fused = gate * h_seq + (1 - gate) * g_seq
        else:
            fused = h_seq

        # 5) 解码到 [Vm, Va]
        x_hat = self.head(fused)  # [B,W,2N]
        # 角度规范化到 (-pi,pi]
        vm = x_hat[..., :self.N]
        va = _angle_wrap(x_hat[..., self.N:])
        return torch.cat([vm, va], dim=-1)  # [B,W,2N]
