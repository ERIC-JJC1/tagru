# -*- coding: utf-8 -*-
"""
Weakly-Supervised Training for TAGRU / TAGRUAsync with Asynchronous Alignment.
- Sparse labels in time (label mask inside window)
- Physics-consistency regularization (optional)
- Temporal smoothness regularization
- Compatible with your WindowDataset (expects keys: z, feat, x, R?, ztype?, m?/M?, A_time?, E_time?)

This version adds:
1) Sanity checks: PHYS on GT (overall & per-type), z/ztype/R stats, mask connectivity
2) Safe forward that passes only accepted kwargs (z, feat, R, m, A_time, E_time)
3) Auto layout fix: enforce [Vm, Va] at runtime if x appears like [Va, Vm]
4) Physics per-type toggles: --phys_use_vm/--phys_use_th/--phys_use_p/--phys_use_q
5) First-batch snapshots & DEBUG prints to catch shape mismatch early
"""

import os, math, argparse, sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import inspect

# ========= Optional wandb =========
try:
    import wandb
except Exception:
    wandb = None

# ========= Project imports =========
from train.dataset import WindowDataset
try:
    from models.tagru_async import TAGRUAsync as ModelClass
except Exception:
    from models.tagru import TopoAlignGRU as ModelClass

from tools.train_sweep_and_compare import temporal_smooth
from physics.ac_model import h_measure    # numpy version
from build_ieee33_with_pp import build_ieee33


# =============== utils ===============
def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def str2bool(v):
    if isinstance(v, bool): return v
    if v.lower() in ('yes','true','t','y','1'): return True
    if v.lower() in ('no','false','f','n','0'): return False
    raise argparse.ArgumentTypeError('Boolean value expected.')

def make_plateau_scheduler(optimizer: torch.optim.Optimizer):
    PATIENCE = int(os.getenv("PLATEAU_PATIENCE", "10"))
    FACTOR = float(os.getenv("PLATEAU_FACTOR", "0.5"))
    try:
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=PATIENCE, factor=FACTOR, verbose=True
        )
    except TypeError:
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=PATIENCE, factor=FACTOR
        )

# ---- safe forward: only pass args the model.forward accepts ----
def safe_forward(model, **kwargs):
    sig = inspect.signature(model.forward)
    allowed = set(sig.parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in allowed}
    return model(**filtered)

# ---- measurement mask helper ----
def get_meas_mask_from_batch(batch, z_like, device):
    """
    优先取 'm'，其次 'M'；支持 numpy/tensor；若都没有则用全1掩码。
    返回 dtype=float32，形状与 z_like 可广播到 [B,W,M]。
    """
    m = batch.get("m", None)
    if m is None:
        m = batch.get("M", None)
    if m is None:
        return torch.ones_like(z_like, device=device, dtype=torch.float32)
    if isinstance(m, np.ndarray):
        m = torch.from_numpy(m)
    m = m.to(device=device, dtype=torch.float32)
    # 若只给 [B,W] 或 [B,M]，扩展到 [B,W,M]
    if m.dim() == 2 and z_like.dim() == 3:
        if m.shape[0] == z_like.shape[0] and m.shape[1] == z_like.shape[1]:
            m = m.unsqueeze(-1).expand_as(z_like)
        elif m.shape[0] == z_like.shape[0] and m.shape[1] == z_like.shape[2]:
            m = m.unsqueeze(1).expand_as(z_like)
    return m

# ---- runtime layout auto-fix ----
_layout_warned = False
def ensure_state_order_vm_va(xgt: torch.Tensor, name: str):
    """
    自动检测 xgt 是否是 [Vm, Va]；若似 [Va, Vm]，则转换并仅提示一次。
    """
    global _layout_warned
    with torch.no_grad():
        S = xgt.shape[-1]
        N = S // 2
        half1 = xgt[..., :N]
        half2 = xgt[..., N:]
        m1 = half1.mean().item()
        m2 = half2.mean().item()
        is_vm_va = (0.8 <= m1 <= 1.2) and (-0.3 <= m2 <= 0.3)
        is_va_vm = (0.8 <= m2 <= 1.2) and (-0.3 <= m1 <= 0.3)
        if is_vm_va:
            return xgt
        if is_va_vm:
            if not _layout_warned:
                print(f"[WARN] 检测到 {name} 似乎是 [Va, Vm]；已转换为 [Vm, Va]。"
                      f" (mean_first={m1:.3f}, mean_second={m2:.3f})")
                _layout_warned = True
            return torch.cat([half2, half1], dim=-1)
    return xgt

# =============== RMSE ===============
def _wrap_angle(rad: torch.Tensor) -> torch.Tensor:
    return (rad + math.pi) % (2*math.pi) - math.pi

@torch.no_grad()
def compute_rmse_metrics(x_hat, x_gt, state_order="vm_va", mask_time=None):
    """
    Return (theta_RMSE_deg, vm_RMSE_pu) computed on masked timesteps if provided.
    Shapes: x_* [B, W, 2N]
    """
    B, W, S = x_hat.shape
    N = S // 2
    if state_order == "vm_va":
        vm_p, va_p = x_hat[..., :N], x_hat[..., N:]
        vm_t, va_t = x_gt[..., :N], x_gt[..., N:]
    else:
        va_p, vm_p = x_hat[..., :N], x_hat[..., N:]
        va_t, vm_t = x_gt[..., :N], x_gt[..., N:]

    dth = _wrap_angle(va_p - va_t)
    dvm = (vm_p - vm_t)

    if mask_time is not None:
        mt = mask_time.unsqueeze(-1).to(x_hat.dtype)
        dth = dth * mt
        dvm = dvm * mt
        denom = mt.sum() * N
        denom = denom.clamp(min=1.0)
    else:
        denom = torch.tensor(B*W*N, dtype=x_hat.dtype, device=x_hat.device).clamp(min=1.0)

    th_rmse = torch.sqrt((dth**2).sum() / denom) * 180.0 / math.pi
    vm_rmse = torch.sqrt((dvm**2).sum() / denom)
    return float(th_rmse.item()), float(vm_rmse.item())

# ======= Physics loss (numpy path) =======
_ybus, _baseMVA, _slack_pos = None, None, None
def init_phys_meta(slack_pos):
    global _ybus, _baseMVA, _slack_pos
    if _ybus is None:
        _, _ybus, _baseMVA, *_ = build_ieee33()
        _ybus = _ybus.astype(np.complex128)
        _baseMVA = float(_baseMVA)
    _slack_pos = int(slack_pos)

# --- helpers to mask measurement types inside physics ---
# 假定 ztype[0, m] = kind_id;  5: |V| (PMU/SCADA), 6: theta, 2: P, 4: Q
def _extract_kind_mask(ztype_slice, M, kind_id):
    """
    ztype_slice: [4, M] numpy for a single (b,t)
    return: mask (float32 [M]) for entries with specified kind_id
    """
    try:
        kinds = ztype_slice[0, :]  # first channel as 'kind'
        mk = (kinds == kind_id).astype(np.float32)
        if mk.shape[0] != M:
            mk = np.zeros((M,), dtype=np.float32)
        return mk
    except Exception:
        return np.ones((M,), dtype=np.float32)

def physics_loss_numpy(x_hat, z, R, ztype,
                       m=None,                # 新增：测量掩码 [B,W,M]，可为 None
                       use_vm=True, use_th=True, use_p=True, use_q=True,
                       pq_in_mw=False,        # 新增：若 True，表示 z 的 P/Q 在 MW，hx 是 p.u. -> 把 hx×baseMVA
                       flip_p=False,          # 新增：若 True，把 hx 的 P 取反
                       flip_q=False,          # 新增：若 True，把 hx 的 Q 取反
                       eps=1e-9):
    if _ybus is None:
        return x_hat.new_tensor(0.0)

    if R is not None:
        R = torch.clamp(R, min=1e-12)

    x_np = x_hat.detach().cpu().numpy()
    z_np = z.detach().cpu().numpy()
    R_np = R.detach().cpu().numpy() if R is not None else None
    m_np = None
    if m is not None:
        m_np = m.detach().cpu().numpy().astype(np.float32)

    if x_np.ndim == 2:
        x_np = x_np[:, None, :]
        z_np = z_np[:, None, :]
        if R_np is not None: R_np = R_np[:, None, :]
        if m_np is not None: m_np = m_np[:, None, :]

    if isinstance(ztype, torch.Tensor):
        ztype = ztype.detach().cpu().numpy()

    B, W, M = z_np.shape
    loss, cnt = 0.0, 0

    for b in range(B):
        for t in range(W):
            try:
                zt = ztype[b, t] if (ztype.ndim == 4) else ztype  # [4,M]
                kinds = zt[0]    # 约定: 第0行是类型编码 {5:VM,6:TH,2:P,4:Q}
                use = np.ones(M, dtype=bool)
                if not use_vm: use &= (kinds != 5)
                if not use_th: use &= (kinds != 6)
                if not use_p:  use &= (kinds != 2)
                if not use_q:  use &= (kinds != 4)

                hx = h_measure(_ybus, x_np[b, t], zt, _baseMVA, _slack_pos)
                hx = np.asarray(hx).copy()

                # 单位/方向微调（只对 P/Q）
                sel_p = (kinds == 2)
                sel_q = (kinds == 4)
                if pq_in_mw:
                    hx[sel_p | sel_q] *= _baseMVA
                if flip_p:
                    hx[sel_p] *= -1.0
                if flip_q:
                    hx[sel_q] *= -1.0

                # 掩码
                if m_np is not None:
                    use &= (m_np[b, t] > 0.5)

                if R_np is None:
                    wres = (z_np[b, t] - hx)
                else:
                    sigma = np.sqrt(np.maximum(R_np[b, t], eps))
                    wres = (z_np[b, t] - hx) / sigma

                # 仅保留被启用 + 被观测的条目
                wres = wres[use]
                if wres.size == 0:
                    continue

                loss += float(np.mean(wres ** 2))
                cnt  += 1
            except Exception:
                pass

    return x_hat.new_tensor(loss / max(cnt, 1))

# =============== Label mask builders ===============
def build_time_mask(W: int, mode: str, every: int, offset: int = 0):
    m = np.zeros(W, dtype=bool)
    if mode == "stride_last":
        m[-1] = True
    elif mode == "interval":
        if every <= 0:
            every = W
        if every > W:
            m[-1] = True
        else:
            idx = np.arange(every - 1 + offset, W, every)
            if len(idx) == 0:
                m[-1] = True
            else:
                m[idx] = True
    else:
        m[-1] = True
    return m

def apply_masked_supervised_loss(x_hat, x_gt, time_mask_bool, w_theta=2.0, w_vm=1.0):
    B, W, S = x_hat.shape
    mask = torch.from_numpy(time_mask_bool.astype(np.float32)).to(x_hat.device)
    mask_exp = mask.unsqueeze(-1)
    N = S // 2
    vm_p, va_p = x_hat[..., :N], x_hat[..., N:]
    vm_t, va_t = x_gt[..., :N], x_gt[..., N:]
    dth = _wrap_angle(va_p - va_t)
    dvm = vm_p - vm_t
    lth = (dth**2).mean(dim=-1, keepdim=True)
    lv  = (dvm**2).mean(dim=-1, keepdim=True)
    mse_per_step = w_theta*lth + w_vm*lv
    labeled_count = mask_exp.sum().clamp(min=1.0)
    sup = (mse_per_step * mask_exp).sum() / labeled_count
    lth_show = (lth * mask_exp).sum() / labeled_count
    lv_show  = (lv  * mask_exp).sum() / labeled_count
    return sup, (lth_show, lv_show)


# =============== Sanity checks ===============
def _summarize(name, arr):
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr)
    return dict(shape=tuple(arr.shape), mean=float(np.nanmean(arr)), std=float(np.nanstd(arr)),
                min=float(np.nanmin(arr)), max=float(np.nanmax(arr)))

def _count_ztype(ztype):
    """
    统计各类型的数量：5(|V|), 6(theta), 2(P), 4(Q)
    """
    if isinstance(ztype, torch.Tensor):
        ztype = ztype.cpu().numpy()
    if ztype.ndim == 4:
        zt = ztype[0, 0]  # 取一个样例时刻
    else:
        zt = ztype
    # kind assumed at channel 0
    try:
        kinds = zt[0, :]
        return {
            "VM(5)": int(np.sum(kinds == 5)),
            "TH(6)": int(np.sum(kinds == 6)),
            "P(2)":  int(np.sum(kinds == 2)),
            "Q(4)":  int(np.sum(kinds == 4)),
            "M": int(zt.shape[1])
        }
    except Exception:
        return {"warn": "ztype format unexpected"}

@torch.no_grad()
def run_sanity_checks(dl, model, device, args, Nbus, tag="VAL", limit_batches=1):
    """
    打印：
    1) z/feat/x/R/m 的统计与形状
    2) ztype 类型计数
    3) PHYS on GT (overall & per-type)
    4) 一次前向的 PHYS on Xhat (可选)
    """
    print(f"\n[SANITY:{tag}] ===== 开始 =====")
    model.eval()
    it = iter(dl)
    for i in range(limit_batches):
        try:
            batch = next(it)
        except StopIteration:
            break

        z   = batch["z"].to(device)
        feat= batch["feat"].to(device)
        xgt = ensure_state_order_vm_va(batch["x"].to(device), name=f"x({tag.lower()})")
        Rbt = batch.get("R", None)
        if Rbt is not None:
            Rbt = torch.clamp(batch["R"].to(device), min=1e-12)
        A = batch.get("A_time", None); E = batch.get("E_time", None)
        if A is not None: A = A.to(device)
        if E is not None: E = E.to(device)
        Mbt = get_meas_mask_from_batch(batch, z_like=z, device=device)
        ztype = batch.get("ztype", None)

        print("  Shapes:",
              "z", tuple(z.shape), "feat", tuple(feat.shape),
              "x", tuple(xgt.shape),
              "R", None if Rbt is None else tuple(Rbt.shape),
              "m", tuple(Mbt.shape))
        print("  Stats(z):", _summarize("z", z))
        print("  Stats(feat):", _summarize("feat", feat))
        print("  Stats(x Vm):", _summarize("x_vm", xgt[..., :Nbus]))
        print("  Stats(x Va rad):", _summarize("x_va", xgt[..., Nbus:]))
        if Rbt is not None:
            print("  Stats(R):", _summarize("R", Rbt))
        if ztype is not None:
            print("  ztype counts:", _count_ztype(ztype))

        # PHYS on GT overall
        if (Rbt is not None) and (ztype is not None):
            ztype_np = ztype if isinstance(ztype, np.ndarray) else ztype.cpu().numpy()
            phys_all = physics_loss_numpy(xgt, z, Rbt, ztype_np,
                                          use_vm=True, use_th=True, use_p=True, use_q=True)
            phys_vm  = physics_loss_numpy(xgt, z, Rbt, ztype_np,
                                          use_vm=True, use_th=False, use_p=False, use_q=False)
            phys_th  = physics_loss_numpy(xgt, z, Rbt, ztype_np,
                                          use_vm=False, use_th=True, use_p=False, use_q=False)
            phys_p   = physics_loss_numpy(xgt, z, Rbt, ztype_np,
                                          use_vm=False, use_th=False, use_p=True, use_q=False)
            phys_q   = physics_loss_numpy(xgt, z, Rbt, ztype_np,
                                          use_vm=False, use_th=False, use_p=False, use_q=True)
            print(f"  PHYS on GT (overall): {float(phys_all):.3f}  [VM:{float(phys_vm):.3f}  TH:{float(phys_th):.3f}  P:{float(phys_p):.3f}  Q:{float(phys_q):.3f}]")

        # Forward once to check PHYS on prediction (optional quick check)
        try:
            xhat = safe_forward(model, z=z, feat=feat, R=Rbt, m=Mbt, A_time=A, E_time=E)
            if (Rbt is not None) and (ztype is not None):
                phys_hat = physics_loss_numpy(xhat, z, Rbt, ztype_np,
                                              use_vm=True, use_th=True, use_p=True, use_q=True)
                print(f"  PHYS on Xhat (first-batch): {float(phys_hat):.3f}")
        except Exception as e:
            print("[SANITY] forward failed:", e)
    print(f"[SANITY:{tag}] ===== 结束 =====\n")


# =============== main ===============
def main():
    ap = argparse.ArgumentParser(description="Weakly-Supervised TAGRU(/Async) Training")
    ap.add_argument("--data_dir", type=str, default="data/windows_ieee33")
    ap.add_argument("--tag", type=str, default="W24")

    # model arch
    ap.add_argument("--arch", type=str, default="auto",
                    help="auto|tagru|async  (auto: try TAGRUAsync then fallback to TopoAlignGRU)")
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--gnn_hidden", type=int, default=128)
    ap.add_argument("--gnn_layers", type=int, default=2)
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--bias_scale", type=float, default=3.0)
    ap.add_argument("--use_mask", type=str2bool, nargs='?', const=True, default=False)

    # training
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)

    # weak supervision
    ap.add_argument("--label_mode", type=str, default="stride_last", choices=["stride_last","interval"],
                    help="stride_last=只用窗口最后一帧；interval=窗口内每隔K步给一次标签")
    ap.add_argument("--label_every", type=int, default=96, help="interval模式下，每隔K步一个标签 (15min分辨率)")
    ap.add_argument("--label_offset", type=int, default=0, help="interval模式对齐偏移")
    ap.add_argument("--lambda_phys", type=float, default=1.0, help="物理一致性权重（弱监督核心）")
    ap.add_argument("--w_temp_th", type=float, default=0.01)
    ap.add_argument("--w_temp_vm", type=float, default=0.01)

    # physics per-type toggles (for diagnosis)
    ap.add_argument("--phys_use_vm", type=str2bool, default=True)
    ap.add_argument("--phys_use_th", type=str2bool, default=True)
    ap.add_argument("--phys_use_p",  type=str2bool, default=True)
    ap.add_argument("--phys_use_q",  type=str2bool, default=True)

    # robust data noise injection passthrough (optional)
    ap.add_argument("--missing_rate", type=float, default=0.0)
    ap.add_argument("--outlier_rate", type=float, default=0.0)
    ap.add_argument("--outlier_magnitude", type=float, default=5.0)

    # logging
    ap.add_argument("--save_dir", type=str, default="checkpoints")
    ap.add_argument("--wandb_project", type=str, default=None)
    ap.add_argument("--wandb_group", type=str, default=None)
    ap.add_argument("--wandb_name", type=str, default=None)

    # sanity mode
    ap.add_argument("--sanity_only", type=str2bool, default=False,
                    help="仅运行自检（不训练）：打印 PHYS on GT、类型计数、R/z 统计等")

    ap.add_argument("--pq_in_mw", type=str2bool, default=False,
                    help="若 True：z 的 P/Q 用 MW，而 h_measure 输出 p.u. -> 在物理项里把 hx×baseMVA")
    ap.add_argument("--flip_p", type=str2bool, default=False, help="把 P 的 hx 取反（方向诊断/热修复）")
    ap.add_argument("--flip_q", type=str2bool, default=False, help="把 Q 的 hx 取反（方向诊断/热修复）")



    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.save_dir, exist_ok=True)

    # ---- Data ----
    npz_train = os.path.join(args.data_dir, f"{args.tag}_train.npz")
    npz_val   = os.path.join(args.data_dir, f"{args.tag}_val.npz")
    npz_test  = os.path.join(args.data_dir, f"{args.tag}_test.npz")

    def make_loader(npz_path, shuffle):
        ds = WindowDataset(
            npz_path,
            input_mode="raw",
            missing_rate=args.missing_rate,
            outlier_rate=args.outlier_rate,
            outlier_magnitude=args.outlier_magnitude,
        )
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=0, drop_last=False)
        with np.load(npz_path, allow_pickle=True) as D:
            S = int(D["x"].shape[2]); F = int(D["feat"].shape[2]); M = int(D["z"].shape[2])
            meta = D["meta"].item() if "meta" in D and D["meta"] else {}
        Nbus = int(meta.get("bus_count", S//2))
        slack_pos = int(meta.get("slack_pos", 0))
        return dl, dict(S=S, F=F, M=M, Nbus=Nbus, slack_pos=slack_pos)

    dl_tr, dims_tr = make_loader(npz_train, shuffle=True)
    dl_va, dims_va = make_loader(npz_val,   shuffle=False)
    dl_te, dims_te = make_loader(npz_test,  shuffle=False)

    S = dims_tr["S"]; F = dims_tr["F"]; M = dims_tr["M"]; Nbus=dims_tr["Nbus"]; slack_pos=dims_tr["slack_pos"]
    if args.lambda_phys > 0:
        init_phys_meta(slack_pos)

    # ---- Model ----
    use_async = False
    if args.arch == "async":
        use_async = True
    elif args.arch == "tagru":
        use_async = False
    else:
        try:
            from models.tagru_async import TAGRUAsync as _MC
            Model = _MC
            use_async = True
        except Exception:
            from models.tagru import TopoAlignGRU as _MC
            Model = _MC
            use_async = False

    if args.arch in ("async","tagru"):
        Model = ModelClass  # respect CLI choice

    model_kwargs = dict(
        meas_dim=M,
        feat_dim=F,
        state_dim=S,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        gnn_hidden=args.gnn_hidden,
        gnn_layers=args.gnn_layers,
        nhead=args.nhead,
        bias_scale=args.bias_scale,
        use_mask=args.use_mask,
    )

    sig = inspect.signature(Model.__init__)
    allowed = set(sig.parameters.keys())
    safe_kwargs = {k: v for k, v in model_kwargs.items() if k in allowed}
    ignored = {"nhead","bias_scale","use_mask"} - allowed
    if ignored:
        print(f"[WARN] {Model.__name__} 不接受 {ignored}，已自动忽略。")

    model = Model(**safe_kwargs).to(device)
    print(f"[ARCH] model={model.__class__.__name__}  kwargs={list(safe_kwargs.keys())}")

    # ---- Sanity-only mode ----
    if args.sanity_only:
        run_sanity_checks(dl_va, model, device, args, Nbus, tag="VAL", limit_batches=1)
        run_sanity_checks(dl_te, model, device, args, Nbus, tag="TEST", limit_batches=1)
        return

    # ---- Opt / Sched ----
    opt   = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = make_plateau_scheduler(opt)

    # ---- wandb ----
    wandb_run = None
    if args.wandb_project and (wandb is not None):
        try:
            wandb_run = wandb.init(
                project=args.wandb_project, group=args.wandb_group,
                name=args.wandb_name or f"weak_{args.arch}_{args.tag}_K{args.label_every}_seed{args.seed}",
                config=vars(args)
            )
        except Exception as e:
            print(f"[WARN] wandb init failed: {e}")
            wandb_run = None

    best_va = float("inf")

    # ===== Training =====
    for epoch in range(1, args.epochs+1):
        model.train()
        tot_sup, tot_lth, tot_lv, tot_tmp, tot_phys = 0.0,0.0,0.0,0.0,0.0

        pbar = tqdm(dl_tr, desc=f"Epoch {epoch}/{args.epochs} [Train]")
        for ib, batch in enumerate(pbar):
            z = batch["z"].to(device)
            feat = batch["feat"].to(device)
            xgt = ensure_state_order_vm_va(batch["x"].to(device), name="x(gt)")

            A = batch.get("A_time", None); E = batch.get("E_time", None)
            if A is not None: A = A.to(device)
            if E is not None: E = E.to(device)

            Rbt = batch.get("R", None)
            if Rbt is not None:
                Rbt = torch.clamp(batch["R"].to(device), min=1e-12)

            Mbt = get_meas_mask_from_batch(batch, z_like=z, device=device)

            # forward
            xhat = safe_forward(model, z=z, feat=feat, R=Rbt, m=Mbt, A_time=A, E_time=E)

            # time mask
            W = xhat.shape[1]
            base_mask = build_time_mask(W, args.label_mode, args.label_every, args.label_offset)
            time_mask = np.broadcast_to(base_mask[None,:], (xhat.shape[0], W))

            # losses
            sup, (lth, lv) = apply_masked_supervised_loss(xhat, xgt, time_mask, w_theta=2.0, w_vm=1.0)
            Ltmp = temporal_smooth(xhat, args.w_temp_th, args.w_temp_vm)

            Lphys = torch.tensor(0.0, device=device)
            if args.lambda_phys > 0 and ("R" in batch) and ("ztype" in batch):
                ztype = batch["ztype"]
                ztype_np = ztype if isinstance(ztype, np.ndarray) else ztype.cpu().numpy()
                Lphys = physics_loss_numpy(
                        xhat, z, Rbt, ztype_np,
                        m=Mbt,                               # <== 新增：把 batch 掩码传入
                        use_vm=args.phys_use_vm, use_th=args.phys_use_th,
                        use_p=args.phys_use_p,  use_q=args.phys_use_q,
                        pq_in_mw=args.pq_in_mw,              # <== 新增：单位开关
                        flip_p=args.flip_p, flip_q=args.flip_q  # <== 新增：方向开关
                    )

            total = sup + Ltmp + args.lambda_phys * Lphys
            opt.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            bs = xhat.size(0)
            tot_sup  += sup.item()  * bs
            tot_lth  += lth.item()  * bs
            tot_lv   += lv.item()   * bs
            tot_tmp  += Ltmp.item() * bs
            tot_phys += Lphys.item()* bs

            if epoch == 1 and ib == 0:
                print("DEBUG shapes:",
                      "z", tuple(z.shape),
                      "feat", tuple(feat.shape),
                      "x", tuple(xgt.shape),
                      "R", None if Rbt is None else tuple(Rbt.shape),
                      "m", tuple(Mbt.shape),
                      "xhat", tuple(xhat.shape))

            pbar.set_postfix(dict(Sup=f"{sup.item():.3e}", Tmp=f"{Ltmp.item():.2e}", Phys=f"{Lphys.item():.2e}"))

        ntr = len(dl_tr.dataset)
        avg_tr_sup = tot_sup  / max(ntr,1)
        avg_tr_lth = tot_lth  / max(ntr,1)
        avg_tr_lv  = tot_lv   / max(ntr,1)
        avg_tr_tmp = tot_tmp  / max(ntr,1)
        avg_tr_phys= tot_phys / max(ntr,1)

        # ===== Validation =====
        model.eval()
        val_loss_proxy = 0.0
        vm_rmse_s, th_rmse_s = [], []
        phys_s = []
        with torch.no_grad():
            for batch in dl_va:
                z = batch["z"].to(device)
                feat = batch["feat"].to(device)
                xgt = ensure_state_order_vm_va(batch["x"].to(device), name="x(val)")
                A = batch.get("A_time", None); E = batch.get("E_time", None)
                if A is not None: A = A.to(device)
                if E is not None: E = E.to(device)

                Rbt = batch.get("R", None)
                if Rbt is not None:
                    Rbt = torch.clamp(batch["R"].to(device), min=1e-12)

                Mbt = get_meas_mask_from_batch(batch, z_like=z, device=device)

                xhat = safe_forward(model, z=z, feat=feat, R=Rbt, m=Mbt, A_time=A, E_time=E)

                W = xhat.shape[1]
                base_mask = build_time_mask(W, args.label_mode, args.label_every, args.label_offset)
                time_mask = np.broadcast_to(base_mask[None,:], (xhat.shape[0], W))
                sup, _ = apply_masked_supervised_loss(xhat, xgt, time_mask, w_theta=2.0, w_vm=1.0)
                val_loss_proxy += sup.item() * xhat.size(0)

                th_rmse, vm_rmse = compute_rmse_metrics(
                    xhat, xgt, 'vm_va',
                    mask_time=torch.from_numpy(time_mask).to(xhat.device)
                )
                vm_rmse_s.append(vm_rmse); th_rmse_s.append(th_rmse)

                if args.lambda_phys > 0 and ("R" in batch) and ("ztype" in batch):
                    ztype = batch["ztype"]
                    ztype_np = ztype if isinstance(ztype, np.ndarray) else ztype.cpu().numpy()
                    Lphys = physics_loss_numpy(
                        xhat, z, Rbt, ztype_np,
                        m=Mbt,                               # <== 新增：把 batch 掩码传入
                        use_vm=args.phys_use_vm, use_th=args.phys_use_th,
                        use_p=args.phys_use_p,  use_q=args.phys_use_q,
                        pq_in_mw=args.pq_in_mw,              # <== 新增：单位开关
                        flip_p=args.flip_p, flip_q=args.flip_q  # <== 新增：方向开关
                    )
                    phys_s.append(float(Lphys.item()))

        nva = len(dl_va.dataset)
        avg_va = val_loss_proxy / max(nva,1)
        avg_vm = float(np.mean(vm_rmse_s)) if vm_rmse_s else float('nan')
        avg_th = float(np.mean(th_rmse_s)) if th_rmse_s else float('nan')
        avg_ph = float(np.mean(phys_s)) if phys_s else float('nan')

        sched.step(avg_va)
        lr = opt.param_groups[0]['lr']

        print(f"[E{epoch:03d}] TR_SUP={avg_tr_sup:.3e} (θ={avg_tr_lth:.3e},V={avg_tr_lv:.3e}) "
              f"TMP={avg_tr_tmp:.2e} PHYS={avg_tr_phys:.2e} | "
              f"VAL_SUP={avg_va:.3e}  EVAL: θ={avg_th:.3f}°, |V|={avg_vm:.4f}  PHYS~{avg_ph:.3f} | LR={lr:.2e}")

        if wandb_run:
            log = dict(
                epoch=epoch, train_sup=avg_tr_sup, train_tmp=avg_tr_tmp, train_phys=avg_tr_phys,
                val_sup=avg_va, val_rmse_vm=avg_vm, val_rmse_th=avg_th, val_phys=avg_ph, lr=lr
            )
            wandb_run.log({k:v for k,v in log.items()
                           if (not isinstance(v,float)) or (not (np.isnan(v) or np.isinf(v)))})

        # save best by masked sup proxy
        if avg_va < best_va:
            best_va = avg_va
            save_path = os.path.join(args.save_dir, f"tagru_weak_best_{args.tag}.pt")
            torch.save(dict(
                epoch=epoch, model_state_dict=model.state_dict(),
                val_proxy=best_va, args=vars(args),
                meta=dict(arch=model.__class__.__name__, output_order="vm_va")
            ), save_path)
            print(f"   => Saved best to {save_path}")

    # ===== Test =====
    best_path = os.path.join(args.save_dir, f"tagru_weak_best_{args.tag}.pt")
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[TEST] Loaded {best_path}")

    model.eval()
    vm_rmse_s, th_rmse_s, phys_s = [], [], []
    with torch.no_grad():
        for batch in dl_te:
            z = batch["z"].to(device)
            feat = batch["feat"].to(device)
            xgt = ensure_state_order_vm_va(batch["x"].to(device), name="x(test)")
            A = batch.get("A_time", None); E = batch.get("E_time", None)
            if A is not None: A = A.to(device)
            if E is not None: E = E.to(device)

            Rbt = batch.get("R", None)
            if Rbt is not None:
                Rbt = torch.clamp(batch["R"].to(device), min=1e-12)

            Mbt = get_meas_mask_from_batch(batch, z_like=z, device=device)

            xhat = safe_forward(model, z=z, feat=feat, R=Rbt, m=Mbt, A_time=A, E_time=E)

            W = xhat.shape[1]
            base_mask = build_time_mask(W, args.label_mode, args.label_every, args.label_offset)
            time_mask = np.broadcast_to(base_mask[None,:], (xhat.shape[0], W))
            th_rmse, vm_rmse = compute_rmse_metrics(
                xhat, xgt, 'vm_va',
                mask_time=torch.from_numpy(time_mask).to(xhat.device)
            )
            vm_rmse_s.append(vm_rmse); th_rmse_s.append(th_rmse)

            if args.lambda_phys > 0 and ("R" in batch) and ("ztype" in batch):
                ztype = batch["ztype"]
                ztype_np = ztype if isinstance(ztype, np.ndarray) else ztype.cpu().numpy()
                Lphys = physics_loss_numpy(
                    xhat, z, Rbt, ztype_np,
                    m=Mbt,                               # <== 新增：把 batch 掩码传入
                    use_vm=args.phys_use_vm, use_th=args.phys_use_th,
                    use_p=args.phys_use_p,  use_q=args.phys_use_q,
                    pq_in_mw=args.pq_in_mw,              # <== 新增：单位开关
                    flip_p=args.flip_p, flip_q=args.flip_q  # <== 新增：方向开关
                )
                phys_s.append(float(Lphys.item()))

    avg_vm = float(np.mean(vm_rmse_s)) if vm_rmse_s else float('nan')
    avg_th = float(np.mean(th_rmse_s)) if th_rmse_s else float('nan')
    avg_ph = float(np.mean(phys_s))    if phys_s    else float('nan')
    print(f"[TEST] θ-RMSE={avg_th:.3f}°, |V|-RMSE={avg_vm:.4f}  PHYS~{avg_ph:.3f}")

    if wandb_run:
        wandb_run.summary["test_rmse_theta_deg"] = avg_th
        wandb_run.summary["test_rmse_vm_pu"]     = avg_vm
        wandb_run.summary["test_phys_proxy"]     = avg_ph
        wandb_run.finish()


if __name__ == "__main__":
    main()
