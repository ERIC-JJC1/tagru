# train/train_tagru_weakly.py
import os, math, argparse, sys, random, numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# --- 软依赖 wandb ---
try:
    import wandb
except Exception:
    wandb = None

# === 项目依赖 ===
from train.dataset import WindowDataset
from models.tagru import TopoAlignGRU
from tools.metrics import StateLoss  # 仅做软监督锚（可选）
from tools.train_sweep_and_compare import temporal_smooth
from build_ieee33_with_pp import build_ieee33
from train.train_tagru_supervised import compute_rmse_metrics  # 复用评估
# 兜底工具
try:
    from train.utils import set_seed, str2bool, make_plateau_scheduler
except Exception:
    def set_seed(seed):
        np.random.seed(seed); random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    def str2bool(v):
        if isinstance(v, bool): return v
        return v.lower() in ('yes','true','t','y','1')
    def make_plateau_scheduler(optimizer):
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=10, factor=0.5)

# === 物理一致性（采样加速版） ===
_ybus, _baseMVA, _slack_pos = None, None, None
def _init_phys(slack_pos):
    global _ybus, _baseMVA, _slack_pos
    if _ybus is None:
        _, _ybus, _baseMVA, *_ = build_ieee33()
        _ybus = _ybus.astype(np.complex128); _baseMVA = float(_baseMVA)
    _slack_pos = int(slack_pos)

def _angle_wrap(rad: torch.Tensor) -> torch.Tensor:
    return (rad + math.pi) % (2 * math.pi) - math.pi

def physics_loss_sampled(x_hat, z, R, ztype, sample_policy="last+rand1", eps=1e-9):
    """
    对每个窗只抽少量时刻计算物理残差（快）；ztype/R 可缺省则跳过。
    x_hat: [B, W, 2N], z: [B, W, M], R: [B, W, M], ztype: np.ndarray or None
    """
    if (_ybus is None) or (ztype is None) or (R is None):
        return x_hat.new_tensor(0.0)

    # to numpy on CPU (仅被抽样的帧会用到，整体开销小)
    x_np = x_hat.detach().cpu().numpy()
    z_np = z.detach().cpu().numpy()
    R_np = R.detach().cpu().numpy()
    zt_np = ztype if isinstance(ztype, np.ndarray) else ztype.cpu().numpy()

    B, W = z_np.shape[:2]
    loss_sum, cnt = 0.0, 0
    from physics.ac_model import h_measure  # 局部导入避免启动时延

    for b in range(B):
        # 采样帧索引
        idxs = []
        if W > 0:
            idxs.append(W-1)                # last
        if W > 1 and sample_policy.endswith("rand1"):
            idxs.append(np.random.randint(0, W-1))  # one random
        idxs = list(set(idxs))

        for t in idxs:
            try:
                ztype_bt = zt_np[b, t] if (zt_np.ndim == 4) else None
                if ztype_bt is None: 
                    continue
                hx = h_measure(_ybus, x_np[b, t], ztype_bt, _baseMVA, _slack_pos)
                if len(hx) != len(z_np[b, t]): 
                    continue
                sigma = np.sqrt(np.maximum(R_np[b, t], eps))
                wres = (z_np[b, t] - hx) / sigma
                loss_sum += float(np.mean(wres**2)); cnt += 1
            except Exception:
                pass
    return x_hat.new_tensor(loss_sum / cnt if cnt > 0 else 0.0, device=x_hat.device)

# === 一致性扰动视图 ===
def make_view(z, drop_rate=0.05, noise_std=0.01):
    """
    构造第二视图：随机丢测 + 轻噪声。输入输出维度与 z 相同。
    """
    z2 = z.clone()
    if drop_rate > 0:
        mask = (torch.rand_like(z2) > drop_rate).float()
        # 用 0 代替缺测（物理上意味着该量测“无贡献”，模型侧只把它当 0 看）
        z2 = z2 * mask
    if noise_std > 0:
        z2 = z2 + torch.randn_like(z2) * noise_std
    return z2

# === Loader 包装 ===
def make_loader(npz_path, batch_size, shuffle, input_mode, missing_rate, outlier_rate, outlier_magnitude):
    ds = WindowDataset(
        npz_path,
        input_mode=input_mode,
        missing_rate=missing_rate,
        outlier_rate=outlier_rate,
        outlier_magnitude=outlier_magnitude,
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, drop_last=False)

    with np.load(npz_path, allow_pickle=True) as D:
        S = int(D["x"].shape[2])
        F = int(D["feat"].shape[2])
        M = int(D["z"].shape[2])
        meta = D["meta"].item() if "meta" in D and D["meta"] else {}
    Nbus = int(meta.get("bus_count", S//2))
    slack_pos = int(meta.get("slack_pos", 0))
    return dl, dict(S=S, F=F, M=M, Nbus=Nbus, slack_pos=slack_pos)

def main():
    ap = argparse.ArgumentParser(description="Weakly-Supervised TAGRU (measurement-space consistency)")
    ap.add_argument("--data_dir", type=str, default="data/windows_ieee33")
    ap.add_argument("--tag", type=str, default="W24")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--gnn_hidden", type=int, default=128)
    ap.add_argument("--gnn_layers", type=int, default=2)
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--bias_scale", type=float, default=3.0)
    ap.add_argument("--use_mask", type=str2bool, nargs='?', const=True, default=False)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # loss 权重
    ap.add_argument("--w_meas", type=float, default=1.0, help="测量空间一致性主损失权重")
    ap.add_argument("--w_temp_th", type=float, default=0.05)
    ap.add_argument("--w_temp_vm", type=float, default=0.05)
    ap.add_argument("--w_cons", type=float, default=0.1, help="一致性损失权重")
    ap.add_argument("--w_soft", type=float, default=0.02, help="软监督锚（少量真值/模拟真值）的权重")

    # 数据鲁棒性设置（与原脚本一致）
    ap.add_argument("--missing_rate", type=float, default=0.0)
    ap.add_argument("--outlier_rate", type=float, default=0.0)
    ap.add_argument("--outlier_magnitude", type=float, default=5.0)

    # 视图扰动强度
    ap.add_argument("--view_drop", type=float, default=0.05)
    ap.add_argument("--view_noise", type=float, default=0.01)

    # WandB / 保存
    ap.add_argument("--wandb_project", type=str, default=None)
    ap.add_argument("--wandb_group", type=str, default=None)
    ap.add_argument("--wandb_name", type=str, default=None)
    ap.add_argument("--save_dir", type=str, default="checkpoints")
    ap.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    wandb_run = None
    if args.wandb_project and (wandb is not None):
        try:
            wandb_run = wandb.init(project=args.wandb_project, config=vars(args),
                                   group=args.wandb_group,
                                   name=args.wandb_name or f"tagru_weak_{args.tag}_seed{args.seed}")
        except Exception as e:
            print(f"WandB 初始化失败（忽略）: {e}")

    device = torch.device(args.device)

    # === Loader
    input_mode = "raw"
    p_train = os.path.join(args.data_dir, f"{args.tag}_train.npz")
    p_val   = os.path.join(args.data_dir, f"{args.tag}_val.npz")
    p_test  = os.path.join(args.data_dir, f"{args.tag}_test.npz")

    dl_tr, dims = make_loader(p_train, args.batch_size, True,  input_mode,
                              args.missing_rate, args.outlier_rate, args.outlier_magnitude)
    dl_va, _    = make_loader(p_val,   args.batch_size, False, input_mode,
                              args.missing_rate, args.outlier_rate, args.outlier_magnitude)
    dl_te, _    = make_loader(p_test,  args.batch_size, False, input_mode,
                              args.missing_rate, args.outlier_rate, args.outlier_magnitude)

    S, F, M, Nbus, slack_pos = dims["S"], dims["F"], dims["M"], dims["Nbus"], dims["slack_pos"]
    _init_phys(slack_pos)

    # === 模型
    model = TopoAlignGRU(
        meas_dim=M, feat_dim=F, state_dim=S,
        hidden_dim=args.hidden_dim, num_layers=args.num_layers,
        gnn_hidden=args.gnn_hidden, gnn_layers=args.gnn_layers,
        nhead=args.nhead, bias_scale=args.bias_scale, use_mask=args.use_mask
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = make_plateau_scheduler(opt)

    # 软监督锚（可选）
    soft_loss = StateLoss(bus_count=Nbus, w_theta=2.0, w_vm=1.0, state_order='vm_va').to(device)

    best_val_meas = float("inf")

    for epoch in range(1, args.epochs+1):
        model.train()
        tr_meas = tr_temp = tr_cons = tr_soft = 0.0

        pbar = tqdm(dl_tr, desc=f"Epoch {epoch}/{args.epochs} [Train]")
        for batch in pbar:
            z = batch["z"].to(device)            # (B,W,M)
            feat = batch["feat"].to(device)      # (B,W,F) or (B,W,N,F)
            A = batch.get("A_time", None); A = A.to(device) if torch.is_tensor(A) else None
            E = batch.get("E_time", None); E = E.to(device) if torch.is_tensor(E) else None
            x_gt = batch.get("x", None); x_gt = x_gt.to(device) if torch.is_tensor(x_gt) else None
            R    = batch.get("R", None);  R    = R.to(device) if torch.is_tensor(R) else None
            ztyp = batch.get("ztype", None)  # 可能是 numpy

            # NaN -> 0（缺测补零；一致性/物理会兜底）
            z_main = torch.nan_to_num(z, nan=0.0)

            # forward-1
            x_hat_1 = model(z_main, feat, A_time=A, E_time=E)

            # 物理一致性（主项，抽样）
            L_meas = physics_loss_sampled(x_hat_1, z_main, R, ztyp, sample_policy="last+rand1")

            # 时间平滑
            L_temp = temporal_smooth(x_hat_1, args.w_temp_th, args.w_temp_vm)

            # 一致性视图
            z_view = make_view(z_main, drop_rate=args.view_drop, noise_std=args.view_noise)
            x_hat_2 = model(z_view, feat, A_time=A, E_time=E)
            # 在节点维度完全对齐，直接 MSE（也可只比 [vm] 或加权）
            L_cons = torch.mean((x_hat_1 - x_hat_2)**2)

            # 软监督锚（权重很小；若没有 x，则记 0）
            if (x_gt is not None) and (args.w_soft > 0):
                L_soft = soft_loss(x_hat_1, x_gt)[0]
            else:
                L_soft = x_hat_1.new_tensor(0.0)

            total = args.w_meas * L_meas + L_temp + args.w_cons * L_cons + args.w_soft * L_soft

            opt.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            bs = z.size(0)
            tr_meas += L_meas.item() * bs
            tr_temp += L_temp.item() * bs
            tr_cons += L_cons.item() * bs
            tr_soft += L_soft.item() * bs

            pbar.set_postfix({
                "Meas": f"{L_meas.item():.3e}",
                "Temp": f"{L_temp.item():.3e}",
                "Cons": f"{L_cons.item():.3e}",
                "Soft": f"{L_soft.item():.3e}",
            })

        n_tr = len(dl_tr.dataset)
        avg_tr_meas = tr_meas / max(n_tr,1)
        avg_tr_temp = tr_temp / max(n_tr,1)
        avg_tr_cons = tr_cons / max(n_tr,1)
        avg_tr_soft = tr_soft / max(n_tr,1)

        # === 验证：记录测量残差 & θ/|V| RMSE
        model.eval()
        va_meas = 0.0; ths, vms = [], []
        with torch.no_grad():
            for batch in tqdm(dl_va, desc=f"Epoch {epoch}/{args.epochs} [Val]"):
                z = torch.nan_to_num(batch["z"].to(device), nan=0.0)
                feat = batch["feat"].to(device)
                A = batch.get("A_time", None); A = A.to(device) if torch.is_tensor(A) else None
                E = batch.get("E_time", None); E = E.to(device) if torch.is_tensor(E) else None
                x_gt = batch.get("x", None); x_gt = x_gt.to(device) if torch.is_tensor(x_gt) else None
                R    = batch.get("R", None);  R    = R.to(device) if torch.is_tensor(R) else None
                ztyp = batch.get("ztype", None)

                x_hat = model(z, feat, A_time=A, E_time=E)
                Lm = physics_loss_sampled(x_hat, z, R, ztyp, sample_policy="last+rand1")
                va_meas += Lm.item() * z.size(0)

                if x_gt is not None:
                    th_rmse, vm_rmse = compute_rmse_metrics(x_hat, x_gt, state_order='vm_va')
                    ths.append(th_rmse); vms.append(vm_rmse)
        n_va = len(dl_va.dataset)
        avg_va_meas = va_meas / max(n_va,1)
        avg_va_th = float(np.nanmean(ths)) if len(ths) else float('nan')
        avg_va_vm = float(np.nanmean(vms)) if len(vms) else float('nan')

        sched.step(avg_va_meas)
        lr = opt.param_groups[0]["lr"]
        print(f"[E{epoch:03d}] Meas(tr/va)={avg_tr_meas:.4e}/{avg_va_meas:.4e} | Temp={avg_tr_temp:.3e} | Cons={avg_tr_cons:.3e} | Soft={avg_tr_soft:.3e} | EVAL: θ-RMSE={avg_va_th:.3f}°, |V|={avg_va_vm:.4f} | LR={lr:.2e}")

        if wandb_run:
            wandb_run.log({
                "epoch": epoch,
                "train_meas": avg_tr_meas,
                "train_temp": avg_tr_temp,
                "train_cons": avg_tr_cons,
                "train_soft": avg_tr_soft,
                "val_meas": avg_va_meas,
                "val_theta_rmse_deg": avg_va_th,
                "val_vm_rmse_pu": avg_va_vm,
                "lr": lr
            })

        # 保存（以测量残差为准）
        is_best = avg_va_meas < best_val_meas
        if is_best:
            best_val_meas = avg_va_meas
            save_path = os.path.join(args.save_dir, f"tagru_weak_best_{args.tag}.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "val_meas": best_val_meas,
                "args": vars(args),
                "meta": {"arch":"tagru_weak", "output_order":"vm_va"}
            }, save_path)
            print(f"   => Val measurement residual improved to {best_val_meas:.4e}. Saved to {save_path}")

    # === Test
    best_path = os.path.join(args.save_dir, f"tagru_weak_best_{args.tag}.pt")
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Best model loaded from {best_path}")

        model.eval()
        test_meas = 0.0; ths, vms = [], []
        with torch.no_grad():
            for batch in tqdm(dl_te, desc="[Test]"):
                z = torch.nan_to_num(batch["z"].to(device), nan=0.0)
                feat = batch["feat"].to(device)
                A = batch.get("A_time", None); A = A.to(device) if torch.is_tensor(A) else None
                E = batch.get("E_time", None); E = E.to(device) if torch.is_tensor(E) else None
                x_gt = batch.get("x", None); x_gt = x_gt.to(device) if torch.is_tensor(x_gt) else None
                R    = batch.get("R", None);  R    = R.to(device) if torch.is_tensor(R) else None
                ztyp = batch.get("ztype", None)

                x_hat = model(z, feat, A_time=A, E_time=E)
                Lm = physics_loss_sampled(x_hat, z, R, ztyp)
                test_meas += Lm.item() * z.size(0)

                if x_gt is not None:
                    th_rmse, vm_rmse = compute_rmse_metrics(x_hat, x_gt, state_order='vm_va')
                    ths.append(th_rmse); vms.append(vm_rmse)
        n_te = len(dl_te.dataset)
        print(f"[TEST] meas_residual={test_meas/max(n_te,1):.4e} | θ-RMSE={np.nanmean(ths) if ths else np.nan:.3f}° | |V|={np.nanmean(vms) if vms else np.nan:.4f}")

    if wandb_run:
        wandb_run.finish()

if __name__ == "__main__":
    main()
