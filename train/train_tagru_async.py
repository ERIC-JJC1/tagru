# train/train_tagru_async.py
# -*- coding: utf-8 -*-
import os, sys, math, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# ---- wandb 软依赖 ----
try:
    import wandb
except Exception:
    wandb = None

# ====== 你的工程内依赖（若路径不同请相应修改）======
from train.dataset import WindowDataset
from models.tagru_async import TAGRUAsync
from tools.metrics import StateLoss  # 假定你的 StateLoss 支持 state_order
from tools.train_sweep_and_compare import temporal_smooth  # 你的时间平滑函数

# =============== 小工具 ===============
def set_seed(seed: int):
    import random
    np.random.seed(seed); random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def _angle_wrap(rad: torch.Tensor) -> torch.Tensor:
    return (rad + math.pi) % (2 * math.pi) - math.pi

@torch.no_grad()
def compute_rmse_metrics(x_hat: torch.Tensor, x_gt: torch.Tensor, state_order="vm_va"):
    nbus = x_hat.size(-1) // 2
    if state_order == "vm_va":
        vm_p, va_p = x_hat[..., :nbus], x_hat[..., nbus:]
        vm_t, va_t = x_gt[..., :nbus], x_gt[..., nbus:]
    else:
        va_p, vm_p = x_hat[..., :nbus], x_hat[..., nbus:]
        va_t, vm_t = x_gt[..., :nbus], x_gt[..., nbus:]

    dth = _angle_wrap(va_p - va_t)
    dvm = vm_p - vm_t
    th_rmse_deg = float(torch.sqrt(torch.mean(dth ** 2)).item() * 180.0 / math.pi)
    vm_rmse_pu  = float(torch.sqrt(torch.mean(dvm ** 2)).item())
    return th_rmse_deg, vm_rmse_pu

def make_plateau_scheduler(optimizer: torch.optim.Optimizer):
    PATIENCE = int(os.getenv("PLATEAU_PATIENCE", "10"))
    FACTOR   = float(os.getenv("PLATEAU_FACTOR", "0.5"))
    try:
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=PATIENCE, factor=FACTOR, verbose=True
        )
    except TypeError:
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=PATIENCE, factor=FACTOR
        )

# =============== Loader ===============
def make_loader(npz_path, batch_size, shuffle=False, num_workers=0, input_mode="raw"):
    ds = WindowDataset(npz_path, input_mode=input_mode)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, drop_last=False)
    with np.load(npz_path, allow_pickle=True) as D:
        S = int(D["x"].shape[2]); F = int(D["feat"].shape[2]); M = int(D["z"].shape[2])
        meta = D["meta"].item() if "meta" in D and D["meta"] is not None else {}
    Nbus = int(meta.get("bus_count", S // 2))
    slack_pos = int(meta.get("slack_pos", 0))
    dims = {'S': S, 'F': F, 'M': M, 'Nbus': Nbus, 'slack_pos': slack_pos}
    return dl, dims

# =============== 主流程 ===============
def main():
    ap = argparse.ArgumentParser("Train TAGRU-Async (asynchrony-aware)")
    ap.add_argument("--data_dir", type=str, default="data/windows_ieee33")
    ap.add_argument("--tag", type=str, default="W24")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)

    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--gnn_hidden", type=int, default=128)
    ap.add_argument("--gnn_layers", type=int, default=2)
    ap.add_argument("--k_align", type=int, default=5)
    ap.add_argument("--use_graph", action="store_true", default=False)

    ap.add_argument("--w_temp_th", type=float, default=0.01)
    ap.add_argument("--w_temp_vm", type=float, default=0.01)
    ap.add_argument("--lambda_phys", type=float, default=0.0)  # 先关闭，修好物理后再开

    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save_dir", type=str, default="checkpoints")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--wandb_project", type=str, default=None)
    ap.add_argument("--wandb_group", type=str, default=None)
    ap.add_argument("--wandb_name", type=str, default=None)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.save_dir, exist_ok=True)

    # 数据
    p_train = os.path.join(args.data_dir, f"{args.tag}_train.npz")
    p_val   = os.path.join(args.data_dir, f"{args.tag}_val.npz")
    p_test  = os.path.join(args.data_dir, f"{args.tag}_test.npz")

    dl_tr, dims = make_loader(p_train, args.batch_size, shuffle=True)
    dl_va, _    = make_loader(p_val,   args.batch_size, shuffle=False)
    dl_te, _    = make_loader(p_test,  args.batch_size, shuffle=False)

    M = dims['M']; F = dims['F']; S = dims['S']; Nbus = dims['Nbus']

    # 模型
    model = TAGRUAsync(
        meas_dim=M, feat_dim=F, state_dim=S,
        hidden_dim=args.hidden_dim, num_layers=args.num_layers,
        gnn_hidden=args.gnn_hidden, gnn_layers=args.gnn_layers,
        k_align=args.k_align, use_graph=args.use_graph
    ).to(device)

    print("Model:", model)
    loss_fn = StateLoss(bus_count=Nbus, w_theta=2.0, w_vm=1.0, state_order='vm_va').to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sch = make_plateau_scheduler(opt)

    # wandb
    wrun = None
    if args.wandb_project and (wandb is not None):
        try:
            wrun = wandb.init(
                project=args.wandb_project,
                config=vars(args),
                group=args.wandb_group,
                name=args.wandb_name or f"tagru_async_{args.tag}_seed{args.seed}"
            )
        except Exception as e:
            print(f"WandB init failed: {e}")
            wrun = None

    best_va = float("inf")

    # ========= 训练 =========
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_mse = tr_lth = tr_lv = tr_tmp = 0.0

        pbar = tqdm(dl_tr, desc=f"Epoch {ep}/{args.epochs} [Train]")
        for batch in pbar:
            z = batch["z"].to(device)                # [B,W,M]
            m = batch.get("m", batch.get("M", None))
            if m is None: m = torch.ones_like(z)
            else: m = m.to(device)
            R = batch.get("R", None)
            if R is None: R = torch.ones_like(z) * 1e-2
            else: R = R.to(device)
            feat = batch.get("feat", None)
            if isinstance(feat, torch.Tensor): feat = feat.to(device)
            x_gt = batch["x"].to(device)

            # 边
            edge_index = batch.get("edge_index", None)
            edge_weight = batch.get("edge_weight", None)
            if isinstance(edge_index, torch.Tensor): edge_index = edge_index.to(device)
            if isinstance(edge_weight, torch.Tensor): edge_weight = edge_weight.to(device)

            x_hat = model(z, m, R, feat=feat, edge_index=edge_index, edge_weight=edge_weight)

            sup, (lth, lv) = loss_fn(x_hat, x_gt)
            L_tmp = temporal_smooth(x_hat, args.w_temp_th, args.w_temp_vm)
            total = sup + L_tmp  # + args.lambda_phys * L_phys (先不启用)

            opt.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            bs = z.size(0)
            tr_mse += sup.item() * bs
            tr_lth += lth.item() * bs
            tr_lv  += lv.item() * bs
            tr_tmp += L_tmp.item() * bs
            pbar.set_postfix(loss=f"{sup.item():.3e}", tmp=f"{L_tmp.item():.2e}")

        ns = len(dl_tr.dataset)
        tr_mse /= max(1, ns); tr_lth /= max(1, ns); tr_lv /= max(1, ns); tr_tmp /= max(1, ns)

        # ========= 验证 =========
        model.eval()
        va_loss = 0.0
        ths, vms = [], []
        with torch.no_grad():
            pbarv = tqdm(dl_va, desc=f"Epoch {ep}/{args.epochs} [Val]")
            for batch in pbarv:
                z = batch["z"].to(device)
                m = batch.get("m", batch.get("M", None))
                if m is None: m = torch.ones_like(z)
                else: m = m.to(device)
                R = batch.get("R", None)
                if R is None: R = torch.ones_like(z) * 1e-2
                else: R = R.to(device)
                feat = batch.get("feat", None)
                if isinstance(feat, torch.Tensor): feat = feat.to(device)
                x_gt = batch["x"].to(device)

                edge_index = batch.get("edge_index", None)
                edge_weight = batch.get("edge_weight", None)
                if isinstance(edge_index, torch.Tensor): edge_index = edge_index.to(device)
                if isinstance(edge_weight, torch.Tensor): edge_weight = edge_weight.to(device)

                x_hat = model(z, m, R, feat=feat, edge_index=edge_index, edge_weight=edge_weight)
                loss, _ = loss_fn(x_hat, x_gt)
                va_loss += loss.item() * z.size(0)

                th_rmse, vm_rmse = compute_rmse_metrics(x_hat, x_gt, state_order='vm_va')
                ths.append(th_rmse); vms.append(vm_rmse)

        ns_val = len(dl_va.dataset)
        va_mse = va_loss / max(1, ns_val)
        th_rm = float(np.nanmean(ths)) if ths else float("nan")
        vm_rm = float(np.nanmean(vms)) if vms else float("nan")

        sch.step(va_mse)
        lr = opt.param_groups[0]['lr']

        print(f"[E{ep:03d}] Train MSE={tr_mse:.4e} (θ={tr_lth:.4e}, V={tr_lv:.4e}) Tmp={tr_tmp:.2e} | "
              f"Val MSE={va_mse:.4e} | EVAL θ={th_rm:.3f}°, |V|={vm_rm:.4f} | LR={lr:.2e}")

        if wrun:
            wrun.log({
                "epoch": ep, "train_loss_mse": tr_mse, "train_loss_theta": tr_lth,
                "train_loss_vm": tr_lv, "train_loss_temp": tr_tmp,
                "val_loss_mse": va_mse, "val_rmse_theta_deg": th_rm, "val_rmse_vm_pu": vm_rm,
                "lr": lr
            })

        # 保存最优
        if va_mse < best_va:
            best_va = va_mse
            ckpt = {
                "epoch": ep, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "val_loss_mse": best_va, "meta": {"output_order": "vm_va"}
            }
            path = os.path.join(args.save_dir, f"tagru_async_best_{args.tag}.pt")
            torch.save(ckpt, path)
            print(f"  => Saved best to {path}")
            if wrun:
                wrun.summary["best_val_loss_mse"] = best_va
                wrun.summary["best_epoch"] = ep

    # ========= 测试 =========
    print("\n--- Training Finished ---")
    best_path = os.path.join(args.save_dir, f"tagru_async_best_{args.tag}.pt")
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded best checkpoint from {best_path}")

    model.eval()
    ths, vms = [], []
    with torch.no_grad():
        pbar_t = tqdm(dl_te, desc="[Test]")
        for batch in pbar_t:
            z = batch["z"].to(device)
            m = batch.get("m", batch.get("M", None))
            if m is None: m = torch.ones_like(z)
            else: m = m.to(device)
            R = batch.get("R", None)
            if R is None: R = torch.ones_like(z) * 1e-2
            else: R = R.to(device)
            feat = batch.get("feat", None)
            if isinstance(feat, torch.Tensor): feat = feat.to(device)
            x_gt = batch["x"].to(device)

            edge_index = batch.get("edge_index", None)
            edge_weight = batch.get("edge_weight", None)
            if isinstance(edge_index, torch.Tensor): edge_index = edge_index.to(device)
            if isinstance(edge_weight, torch.Tensor): edge_weight = edge_weight.to(device)

            x_hat = model(z, m, R, feat=feat, edge_index=edge_index, edge_weight=edge_weight)
            th_rmse, vm_rmse = compute_rmse_metrics(x_hat, x_gt, state_order='vm_va')
            ths.append(th_rmse); vms.append(vm_rmse)

    th_rm = float(np.nanmean(ths)) if ths else float("nan")
    vm_rm = float(np.nanmean(vms)) if vms else float("nan")
    print(f"[TEST] θ-RMSE={th_rm:.3f}°, |V|-RMSE={vm_rm:.4f}")

    if wrun:
        wrun.summary["test_rmse_theta_deg"] = th_rm
        wrun.summary["test_rmse_vm_pu"] = vm_rm
        wrun.finish()

if __name__ == "__main__":
    main()
