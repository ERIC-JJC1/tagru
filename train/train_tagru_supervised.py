# 位置: train/train_tagru_supervised.py
#
# TAGRU 模型全监督训练脚本 (输入原始 z)
# [v3] 融合 diff 修订：
#  - 统一指标顺序：rmse_metrics(..., state_order='vm_va')
#  - 增加鲁棒性参数：missing_rate / outlier_rate / outlier_magnitude 并透传到 WindowDataset
#  - make_plateau_scheduler / set_seed / str2bool 优先从 train.utils 导入，失败则本地兜底
#  - wandb 软依赖（未安装不报错）
#  - 其余训练流程与保存逻辑保持一致

import os, math, argparse, sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import pickle  # torch.load 兼容
# ---- wandb 软依赖 ----
try:
    import wandb
except Exception:
    wandb = None

# --- 项目导入 ---
from train.dataset import WindowDataset
from models.tagru import TopoAlignGRU  # 确认这是 v5 (弱监督架构)
from tools.metrics import StateLoss  # 监督损失和评估指标
from tools.train_sweep_and_compare import temporal_smooth  # 时间平滑函数
# 物理损失计算 (可选)
from physics.ac_model import h_measure
from build_ieee33_with_pp import build_ieee33


# --- 本地RMSE指标（与 StateLoss 的 vm_va 顺序对齐）---
def _angle_wrap(rad: torch.Tensor) -> torch.Tensor:
    # wrap to (-pi, pi]
    return (rad + math.pi) % (2 * math.pi) - math.pi

@torch.no_grad()
def compute_rmse_metrics(
    x_hat: torch.Tensor,
    x_gt: torch.Tensor,
    state_order: str = "vm_va",
) -> tuple[float, float]:
    """
    返回: (theta_RMSE_in_degree, vm_RMSE_in_pu)
    - x_* 形状 [..., 2N]
    - state_order: "vm_va" or "va_vm"
    """
    nbus = x_hat.size(-1) // 2
    if state_order == "vm_va":
        vm_pred, va_pred = x_hat[..., :nbus], x_hat[..., nbus:]
        vm_true, va_true = x_gt[..., :nbus], x_gt[..., nbus:]
    else:
        va_pred, vm_pred = x_hat[..., :nbus], x_hat[..., nbus:]
        va_true, vm_true = x_gt[..., :nbus], x_gt[..., nbus:]

    # 角度误差（弧度），做环绕
    dtheta = _angle_wrap(va_pred - va_true)
    # 电压幅值误差
    dvm = vm_pred - vm_true

    th_rmse_deg = float(torch.sqrt(torch.mean(dtheta ** 2)).item() * 180.0 / math.pi)
    vm_rmse_pu = float(torch.sqrt(torch.mean(dvm ** 2)).item())
    return th_rmse_deg, vm_rmse_pu

# --- 优先从 train.utils 导入工具；失败则本地兜底 ---
try:
    from train.utils import set_seed, str2bool, make_plateau_scheduler
except Exception:
    def set_seed(seed: int):
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        if v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        raise argparse.ArgumentTypeError('Boolean value expected.')

    def make_plateau_scheduler(optimizer: torch.optim.Optimizer):
        # 兼容旧 torch：verbose 可能不被支持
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

# --- 物理损失相关 ---
_ybus, _baseMVA, _slack_pos = None, None, None
def init_phys_meta(slack_pos):
    """一次性初始化物理模型所需的网络参数。"""
    global _ybus, _baseMVA, _slack_pos
    if _ybus is None:
        _, _ybus, _baseMVA, *_ = build_ieee33()
        _ybus = _ybus.astype(np.complex128)
        _baseMVA = float(_baseMVA)
    _slack_pos = int(slack_pos)

def physics_loss(x_hat, z, R, ztype, eps=1e-9):
    """基于加权残差的近似物理一致性正则（numpy 路径，训练中仅小权重参与）。"""
    x_hat_np = x_hat.detach().cpu().numpy()
    z_np = z.detach().cpu().numpy()
    R_np = R.detach().cpu().numpy()
    # 统一批维/窗维
    if x_hat_np.ndim == 2:  # [B, S]
        x_hat_np = x_hat_np[:, None, :]
        z_np = z_np[:, None, :]
        R_np = R_np[:, None, :]
        if isinstance(ztype, np.ndarray):
            if ztype.ndim == 3:  # [B, 4, M] -> [B,1,4,M]
                ztype = ztype[:, None, :, :]
    elif x_hat_np.ndim == 1:  # [S]
        x_hat_np = x_hat_np[None, None, :]
        z_np = z_np[None, None, :]
        R_np = R_np[None, None, :]
        if isinstance(ztype, np.ndarray) and ztype.ndim == 2:
            ztype = ztype[None, None, :, :]

    B, W, M = z_np.shape[0], z_np.shape[1], z_np.shape[2]
    loss = 0.0
    count = 0
    if _ybus is None:
        # 未初始化则不计算物理损失
        return x_hat.new_tensor(0.0)

    for b in range(B):
        for t in range(W):
            try:
                current_ztype = ztype[b, t] if isinstance(ztype, np.ndarray) else None
                if current_ztype is None or current_ztype.shape[0] != 4 or current_ztype.shape[1] != M:
                    continue
                hx = h_measure(_ybus, x_hat_np[b, t], current_ztype, _baseMVA, _slack_pos)
                sigma_sq = np.maximum(R_np[b, t], eps)
                if len(hx) == len(z_np[b, t]):
                    wres = (z_np[b, t] - hx) / np.sqrt(sigma_sq)
                    loss += float(np.mean(wres ** 2))
                    count += 1
            except Exception:
                # 局部失败直接跳过，避免打断训练
                pass
    return x_hat.new_tensor(loss / count if count > 0 else 0.0)

# --- 数据加载器 ---
def make_loader(
    npz_path,
    batch_size,
    input_mode: str = "raw",
    shuffle: bool = False,
    num_workers: int = 0,
    missing_rate: float = 0.0,
    outlier_rate: float = 0.0,
    outlier_magnitude: float = 5.0,
):
    """构造 DataLoader，并读取维度/元数据。"""
    ds = WindowDataset(
        npz_path,
        input_mode=input_mode,
        missing_rate=missing_rate,
        outlier_rate=outlier_rate,
        outlier_magnitude=outlier_magnitude,
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, drop_last=False)

    # 读取维度信息
    try:
        with np.load(npz_path, allow_pickle=True) as D:
            S = int(D["x"].shape[2])
            F = int(D["feat"].shape[2])
            M = int(D["z"].shape[2])  # 输入维度 (z)
            meta = D["meta"].item() if "meta" in D and D["meta"] else {}
    except FileNotFoundError:
        print(f"错误: 数据文件未在 {npz_path} 找到。")
        sys.exit(1)
    except Exception as e:
        print(f"从 {npz_path} 加载数据维度时出错: {e}")
        sys.exit(1)

    Nbus = int(meta.get("bus_count", S // 2))
    slack_pos_val = int(meta.get("slack_pos", 0))
    dims = {'S': S, 'F': F, 'M': M, 'Nbus': Nbus, 'slack_pos': slack_pos_val}
    return dl, dims

def main():
    # --- 1. 参数解析 ---
    ap = argparse.ArgumentParser(description="Train TAGRU Supervised Model (Input: z)")
    ap.add_argument("--data_dir", type=str, default="data/windows_ieee33")
    ap.add_argument("--tag", type=str, default="W24")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)

    # 统一参数命名并添加 GNN 参数（即便默认不显式使用，也保持兼容）
    ap.add_argument("--hidden_dim", type=int, default=256, help="模型主隐藏层维度")
    ap.add_argument("--num_layers", type=int, default=2, help="模型主层数 (e.g., GRU layers)")
    ap.add_argument("--gnn_hidden", type=int, default=128, help="GNN 隐藏层维度")
    ap.add_argument("--gnn_layers", type=int, default=2, help="GNN 层数")

    # 注意力超参 (保留以兼容 TAGRU 的实现)
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--bias_scale", type=float, default=3.0)
    ap.add_argument("--use_mask", type=str2bool, nargs='?', const=True, default=False,
                    help="Enable temporal mask in attention (default: False)")

    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # 损失正则权重
    ap.add_argument("--lambda_phys", type=float, default=0.0)
    ap.add_argument("--w_temp_th", type=float, default=0.01)
    ap.add_argument("--w_temp_vm", type=float, default=0.01)

    # 鲁棒性实验参数（透传到 WindowDataset）
    ap.add_argument("--missing_rate", type=float, default=0.0, help="量测缺失率 [0, 1)")
    ap.add_argument("--outlier_rate", type=float, default=0.0, help="量测异常值率 [0, 1)")
    ap.add_argument("--outlier_magnitude", type=float, default=5.0, help="异常值乘法幅度")

    # WandB 与保存
    ap.add_argument("--wandb_project", type=str, default=None, help="WandB 项目名称 (可选)")
    ap.add_argument("--save_dir", type=str, default="checkpoints", help="模型保存目录")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--wandb_group", type=str, default=None, help="WandB group name")
    ap.add_argument("--wandb_name", type=str, default=None, help="WandB run name")
    args = ap.parse_args()

    # 设置随机种子
    set_seed(args.seed)

    # (可选) 初始化 wandb（软依赖）
    wandb_run = None
    if args.wandb_project and (wandb is not None):
        try:
            wandb_run = wandb.init(
                project=args.wandb_project,
                config=vars(args),
                group=args.wandb_group,
                name=args.wandb_name or f"tagru_sup_h{args.hidden_dim}_l{args.num_layers}_lr{args.lr}_{args.tag}_seed{args.seed}"
            )
        except Exception as e:
            print(f"WandB 初始化失败（忽略继续）: {e}")
            wandb_run = None
    elif args.wandb_project and (wandb is None):
        print("提示：未检测到 wandb，已自动跳过云日志。")

    device = torch.device(args.device)
    os.makedirs(args.save_dir, exist_ok=True)

    # --- 数据加载 ---
    input_mode = "raw"  # 全监督直接使用原始量测 z
    p_train = os.path.join(args.data_dir, f"{args.tag}_train.npz")
    p_val   = os.path.join(args.data_dir, f"{args.tag}_val.npz")
    p_test  = os.path.join(args.data_dir, f"{args.tag}_test.npz")

    loader_kwargs = dict(
        missing_rate=args.missing_rate,
        outlier_rate=args.outlier_rate,
        outlier_magnitude=args.outlier_magnitude,
    )
    dl_tr, dims_tr = make_loader(p_train, args.batch_size, input_mode=input_mode, shuffle=True,  **loader_kwargs)
    dl_va, dims_va = make_loader(p_val,   args.batch_size, input_mode=input_mode, shuffle=False, **loader_kwargs)
    dl_te, dims_te = make_loader(p_test,  args.batch_size, input_mode=input_mode, shuffle=False, **loader_kwargs)

    S = dims_tr['S']
    F = dims_tr['F']
    M = dims_tr['M']  # 输入维度是 'z' 的维度
    Nbus = dims_tr['Nbus']
    slack_pos_val = dims_tr['slack_pos']

    if args.lambda_phys > 0:
        init_phys_meta(slack_pos_val)

    # === 模型实例化 ===
    model = TopoAlignGRU(
        meas_dim=M,        # 输入维度是 'z'
        feat_dim=F,
        state_dim=S,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        gnn_hidden=args.gnn_hidden,
        gnn_layers=args.gnn_layers,
        nhead=args.nhead,
        bias_scale=args.bias_scale,
        use_mask=args.use_mask
    ).to(device)
    print(f"模型已实例化:\n{model}")

    # --- 损失/优化/调度 ---
    # 约定：TopoAlignGRU 输出顺序为 [vm, va]，故下方 state_order='vm_va'
    loss_fn = StateLoss(bus_count=Nbus, w_theta=2.0, w_vm=1.0, state_order='vm_va').to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = make_plateau_scheduler(opt)

    best_va_loss = float("inf")

    # --- 训练循环 ---
    for epoch in range(1, args.epochs + 1):
        # ---- train ----
        model.train()
        tot_mse, tot_lth, tot_lv, tot_phys, tot_temp = 0.0, 0.0, 0.0, 0.0, 0.0

        pbar_train = tqdm(dl_tr, desc=f"Epoch {epoch}/{args.epochs} [Train]")
        for batch in pbar_train:
            z_seq = batch["z"].to(device)     # 原始 z
            feat_seq = batch["feat"].to(device)
            A = batch["A_time"].to(device) if "A_time" in batch else None
            E = batch["E_time"].to(device) if "E_time" in batch else None
            x_gt = batch["x"].to(device)

            # 前向
            try:
                x_hat = model(z_seq, feat_seq, A_time=A, E_time=E)
            except Exception as e:
                print(f"\n错误: 调用 model.forward 失败: {e}")
                if wandb_run:
                    wandb_run.finish(exit_code=1)
                return

            # 损失
            sup_loss, (lth, lv) = loss_fn(x_hat, x_gt)  # 主监督损失

            L_phys = torch.tensor(0.0, device=device)
            if args.lambda_phys > 0:
                R_val = batch.get("R", None)
                ztype = batch.get("ztype", None)
                if (R_val is not None) and (ztype is not None):
                    # 注意：ztype 可能已是 numpy；若是 tensor，则先转 cpu().numpy()
                    ztype_np = ztype if isinstance(ztype, np.ndarray) else ztype.cpu().numpy()
                    L_phys = physics_loss(x_hat, z_seq, R_val.to(device), ztype_np)
            L_temp = temporal_smooth(x_hat, args.w_temp_th, args.w_temp_vm)

            total = sup_loss + args.lambda_phys * L_phys + L_temp
            opt.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            # 累加
            bs = z_seq.size(0)
            tot_mse  += sup_loss.item() * bs
            tot_lth  += lth.item() * bs
            tot_lv   += lv.item() * bs
            tot_phys += L_phys.item() * bs
            tot_temp += L_temp.item() * bs

            pbar_train.set_postfix({
                'Loss': f"{sup_loss.item():.4e}",
                'Phys': f"{L_phys.item():.4e}",
                'Temp': f"{L_temp.item():.4e}"
            })

        # 训练均值
        total_samples_train = len(dl_tr.dataset)
        avg_tr_loss = tot_mse  / max(total_samples_train, 1)
        avg_tr_lth  = tot_lth  / max(total_samples_train, 1)
        avg_tr_lv   = tot_lv   / max(total_samples_train, 1)
        avg_tr_phys = tot_phys / max(total_samples_train, 1)
        avg_tr_temp = tot_temp / max(total_samples_train, 1)

        # ---- val ----
        model.eval()
        va_loss = 0.0
        ths, vms = [], []

        pbar_val = tqdm(dl_va, desc=f"Epoch {epoch}/{args.epochs} [Val]")
        with torch.no_grad():
            for batch in pbar_val:
                z_seq = batch["z"].to(device)
                feat_seq = batch["feat"].to(device)
                A = batch["A_time"].to(device) if "A_time" in batch else None
                E = batch["E_time"].to(device) if "E_time" in batch else None
                x_gt = batch["x"].to(device)

                try:
                    x_hat = model(z_seq, feat_seq, A_time=A, E_time=E)
                except Exception as e:
                    print(f"\n错误: 调用 model.forward (验证) 时失败: {e}")
                    continue

                loss, _ = loss_fn(x_hat, x_gt)
                va_loss += loss.item() * z_seq.size(0)

                th_rmse, vm_rmse = compute_rmse_metrics(x_hat, x_gt, state_order="vm_va")
                ths.append(th_rmse)
                vms.append(vm_rmse)

            total_samples_val = len(dl_va.dataset)
            avg_va_loss = va_loss / max(total_samples_val, 1)
            avg_th_rmse = np.nanmean(ths) if len(ths) else float('nan')
            avg_vm_rmse = np.nanmean(vms) if len(vms) else float('nan')

        # 调度
        sched.step(avg_va_loss)
        current_lr = opt.param_groups[0]['lr']

        print(
            f"[E{epoch:03d}] "
            f"Train Loss={avg_tr_loss:.4e} (θ={avg_tr_lth:.4e}, V={avg_tr_lv:.4e}) "
            f"Phys={avg_tr_phys:.4e} Tmp={avg_tr_temp:.4e} | "
            f"Val MSE Loss={avg_va_loss:.4e} | "
            f"EVAL: θ-RMSE={avg_th_rmse:.3f}°, |V|-RMSE={avg_vm_rmse:.4f} | "
            f"LR: {current_lr:.2e}"
        )

        if wandb_run:
            log_data = {
                "epoch": epoch,
                "train_loss_mse": avg_tr_loss,
                "train_loss_phys": avg_tr_phys,
                "train_loss_temp": avg_tr_temp,
                "val_loss_mse": avg_va_loss,
                "val_rmse_theta_deg": avg_th_rmse,
                "val_rmse_vm_pu": avg_vm_rmse,
                "learning_rate": current_lr
            }
            # 过滤 NaN
            log_data = {k: v for k, v in log_data.items()
                        if not (isinstance(v, float) and (np.isnan(v) or np.isinf(v)))}
            wandb_run.log(log_data)

        # 保存最佳
        is_best = avg_va_loss < best_va_loss
        if is_best:
            best_va_loss = avg_va_loss
            model_save_name = f"tagru_supervised_best_{args.tag}.pt"
            save_path = os.path.join(args.save_dir, model_save_name)
            print(f"   => Validation loss improved to {best_va_loss:.4e}. Saving model...")
            try:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': opt.state_dict(),
                    'val_loss_mse': best_va_loss,
                    'args': vars(args),
                    'meta': {'arch': 'tagru', 'output_order': 'vm_va'}
                }, save_path)
                print(f"   => Best model saved to {save_path}")
                if wandb_run:
                    wandb_run.summary["best_val_loss_mse"] = best_va_loss
                    wandb_run.summary["best_epoch"] = epoch
            except Exception as e:
                print(f"错误: 保存检查点失败: {e}")

    # ---- test ----
    print("\n--- Training Finished ---")
    best_model_path = os.path.join(args.save_dir, f"tagru_supervised_best_{args.tag}.pt")
    if os.path.exists(best_model_path):
        try:
            checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Best model loaded from {best_model_path}")

            model.eval()
            test_ths, test_vms = [], []
            pbar_test = tqdm(dl_te, desc="[Test]")
            with torch.no_grad():
                for batch in pbar_test:
                    z_seq = batch["z"].to(device)
                    feat_seq = batch["feat"].to(device)
                    A = batch["A_time"].to(device) if "A_time" in batch else None
                    E = batch["E_time"].to(device) if "E_time" in batch else None
                    x_gt = batch["x"].to(device)

                    try:
                        x_hat = model(z_seq, feat_seq, A_time=A, E_time=E)
                    except Exception as e:
                        print(f"\n错误: 调用 model.forward (测试) 时失败: {e}")
                        continue

                    th_rmse, vm_rmse = compute_rmse_metrics(x_hat, x_gt, state_order='vm_va')
                    test_ths.append(th_rmse)
                    test_vms.append(vm_rmse)

            avg_test_th_rmse = np.nanmean(test_ths) if test_ths else float('nan')
            avg_test_vm_rmse = np.nanmean(test_vms) if test_vms else float('nan')
            print(f"[TEST] θ-RMSE={avg_test_th_rmse:.3f}°, |V|-RMSE={avg_test_vm_rmse:.4f}")

            if wandb_run:
                wandb_run.summary["test_rmse_theta_deg"] = avg_test_th_rmse
                wandb_run.summary["test_rmse_vm_pu"] = avg_test_vm_rmse
        except (pickle.UnpicklingError, KeyError, RuntimeError, Exception) as e:
            print(f"错误: 加载或测试最佳模型时出错: {e}")
    else:
        print(f"警告: 最佳模型检查点未找到于 {best_model_path}。跳过测试评估。")

    if wandb_run:
        wandb_run.finish()

if __name__ == "__main__":
    main()
