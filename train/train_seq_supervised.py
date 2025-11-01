# train/train_seq_supervised.py
import os, argparse, numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
import inspect

try:
    import wandb
except Exception:
    wandb = None

from train.dataset import WindowDataset

# ===== Baselines (已在 models/*_gridse.py 适配为 GridSE 统一接口) =====
from models.dlinear_gridse import DLinearGridSE
from models.autoformer_gridse import AutoformerGridSE
from models.informer_gridse import InformerGridSE
from models.transformer_gridse import TransformerGridSE
from models.reformer_gridse import ReformerGridSE

ARCH2CLS = {
    "dlinear": DLinearGridSE,
    "autoformer": AutoformerGridSE,
    "informer": InformerGridSE,
    "transformer": TransformerGridSE,
    "reformer": ReformerGridSE,
}

def str2bool(v):
    if isinstance(v, bool): return v
    return v.lower() in ('true','1','y','yes','t')

def wrap_angle(rad):  # torch tensor
    return (rad + np.pi) % (2*np.pi) - np.pi

@torch.no_grad()
def eval_rmse(xhat, xgt, last_half_only=True):
    if last_half_only:
        W = xgt.shape[1]
        xhat = xhat[:, W//2:, :]
        xgt  = xgt[:, W//2:, :]
    N = xgt.shape[-1]//2
    vm_p, va_p = xhat[..., :N], xhat[..., N:]
    vm_t, va_t = xgt[..., :N], xgt[..., N:]
    dth = wrap_angle(va_p - va_t)
    dvm = vm_p - vm_t
    th_rmse = (dth**2).mean().sqrt() * 180/np.pi
    vm_rmse = (dvm**2).mean().sqrt()
    return float(th_rmse.item()), float(vm_rmse.item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data/windows_ieee33")
    ap.add_argument("--tag", type=str, default="W96")

    # 支持五个基线
    ap.add_argument("--arch", type=str, default="autoformer",
                    choices=["dlinear","autoformer","informer","transformer","reformer"])

    # 训练公共超参
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save_dir", type=str, default="checkpoints")
    ap.add_argument("--wandb_project", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)

    # 模型公共结构超参
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=512)
    ap.add_argument("--e_layers", type=int, default=2)
    ap.add_argument("--d_layers", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--activation", type=str, default="gelu", choices=["gelu","relu"])

    # Autoformer / Informer / Transformer 共用的注意力缩放
    ap.add_argument("--factor", type=int, default=3)
    # Autoformer 专属
    ap.add_argument("--moving_avg", type=int, default=25)
    # Informer 专属
    ap.add_argument("--distil", type=str2bool, default=True)
    # Reformer 专属
    ap.add_argument("--bucket_size", type=int, default=64)
    ap.add_argument("--n_hashes", type=int, default=4)

    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.save_dir, exist_ok=True)

    # ---------- Data ----------
    def make_loader(split):
        npz = os.path.join(args.data_dir, f"{args.tag}_{split}.npz")
        ds = WindowDataset(npz, input_mode="raw")
        dl = DataLoader(ds, batch_size=args.batch_size,
                        shuffle=(split == "train"), num_workers=0, drop_last=False)
        with np.load(npz, allow_pickle=True) as D:
            S = int(D["x"].shape[2]); F = int(D["feat"].shape[2]); M = int(D["z"].shape[2])
        return dl, M, F, S

    dl_tr, M, F, S = make_loader("train")
    dl_va, *_ = make_loader("val")
    dl_te, *_ = make_loader("test")

    # ---------- Build model：按签名过滤可用 kwargs ----------
    def build_model(arch: str):
        cls = ARCH2CLS[arch]
        sig = inspect.signature(cls.__init__)
        full_kwargs = dict(
            meas_dim=M, feat_dim=F, state_dim=S,          # GridSE 统一三元
            d_model=args.d_model, n_heads=args.n_heads, d_ff=args.d_ff,
            e_layers=args.e_layers, d_layers=args.d_layers,
            dropout=args.dropout, activation=args.activation,
            factor=args.factor, moving_avg=args.moving_avg,
            distil=args.distil, bucket_size=args.bucket_size, n_hashes=args.n_hashes
        )
        filt = {k: v for k, v in full_kwargs.items() if k in sig.parameters}
        return cls(**filt).to(device)

    model = build_model(args.arch)

    # ---------- Optim ----------
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_va = float("inf")
    best_name = f"{args.arch}_best_{args.tag}_s{args.seed}.pt"
    best_path = os.path.join(args.save_dir, best_name)

    # ---------- wandb ----------
    run = None
    if args.wandb_project and (wandb is not None):
        run = wandb.init(
            project=args.wandb_project,
            name=f"{args.arch}_{args.tag}_sup_s{args.seed}",
            config=vars(args)
        )

    # 仅对窗口后半段监督，保证与解码器“半窗预测”口径一致
    def make_mask_last_half(x):  # [B,W,S] -> [B,W,1]
        B, W, _ = x.shape
        m = torch.zeros(B, W, 1, device=x.device)
        m[:, W // 2:, :] = 1.0
        return m

    mse = nn.MSELoss(reduction="none")

    # ---------- Train ----------
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_tr = 0.0; n_tr = 0

        for batch in dl_tr:
            z = batch["z"].to(device)
            feat = batch["feat"].to(device)
            xgt = batch["x"].to(device)        # [B,W,S]
            xhat = model(z=z, feat=feat)       # [B,W,S]

            mask = make_mask_last_half(xhat)   # 仅后半段
            L = (mse(xhat, xgt) * mask).mean()

            opt.zero_grad(); L.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            loss_tr += float(L.item()) * xhat.size(0); n_tr += xhat.size(0)

        # ---------- Val ----------
        model.eval()
        loss_va = 0.0; n_va = 0; ths = []; vms = []
        with torch.no_grad():
            for batch in dl_va:
                z = batch["z"].to(device)
                feat = batch["feat"].to(device)
                xgt = batch["x"].to(device)
                xhat = model(z=z, feat=feat)
                mask = make_mask_last_half(xhat)
                L = (mse(xhat, xgt) * mask).mean()
                loss_va += float(L.item()) * xhat.size(0); n_va += xhat.size(0)

                th, vm = eval_rmse(xhat, xgt)
                ths.append(th); vms.append(vm)

        tr = loss_tr / max(n_tr, 1)
        va = loss_va / max(n_va, 1)
        thm = float(np.mean(ths)) if ths else np.nan
        vmm = float(np.mean(vms)) if vms else np.nan
        print(f"[E{ep:03d}] TR={tr:.3e}  VA={va:.3e}  (θ={thm:.3f}°, |V|={vmm:.4f})")

        if run:
            run.log(dict(epoch=ep, train_loss=tr, val_loss=va, val_rmse_th=thm, val_rmse_vm=vmm))

        if va < best_va:
            best_va = va
            torch.save(dict(model_state_dict=model.state_dict(), args=vars(args)), best_path)
            print(f"  => saved {best_path}")

    # ---------- Test ----------
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[TEST] loaded {best_path}")

    ths = []; vms = []
    with torch.no_grad():
        for batch in dl_te:
            z = batch["z"].to(device)
            feat = batch["feat"].to(device)
            xgt = batch["x"].to(device)
            xhat = model(z=z, feat=feat)
            th, vm = eval_rmse(xhat, xgt)
            ths.append(th); vms.append(vm)
    thm = float(np.mean(ths)) if ths else np.nan
    vmm = float(np.mean(vms)) if vms else np.nan
    print(f"[TEST] θ-RMSE={thm:.3f}°, |V|-RMSE={vmm:.4f}")

    if run:
        run.summary["test_rmse_th_deg"] = thm
        run.summary["test_rmse_vm_pu"]  = vmm
        run.finish()

if __name__ == "__main__":
    main()
