# tools/eval_wls_baseline_on_windows.py
import argparse, os, numpy as np, csv

def rmse(a, b, axis=None):
    return np.sqrt(np.mean((a - b) ** 2, axis=axis))

def eval_split(npz_path, mode="stride_last"):
    data = np.load(npz_path)
    z = data["z"]            # [N, T, M]
    R = data["R"]            # [N, T, M]
    x = data["x_true"]       # [N, T, 2*Nb] or sometimes [N,T,66] with Vm(33)+Va(33)
    xhat = data.get("x_hat") # 若已导出你的模型预测；没有则为 None
    xwls = data.get("x_wls") # 重点：是否已有 WLS 结果

    # 拆分 Vm / Va（按你数据结构：Vm 前半、Va 后半；Va 单位: radians）
    Nb = x.shape[-1] // 2
    Vm = x[..., :Nb]         # p.u.
    Va = x[..., Nb:]         # rad
    def split_vm_va(arr):
        return arr[..., :Nb], arr[..., Nb:]

    if mode == "stride_last":
        Vm_gt = Vm[:, -1, :]
        Va_gt = Va[:, -1, :]
        if xwls is not None:
            Vm_wls, Va_wls = split_vm_va(xwls[:, -1, :])
        else:
            Vm_wls = Va_wls = None
        if xhat is not None:
            Vm_hat, Va_hat = split_vm_va(xhat[:, -1, :])
        else:
            Vm_hat = Va_hat = None
    elif mode == "full_seq":
        Vm_gt = Vm.reshape(-1, Nb)
        Va_gt = Va.reshape(-1, Nb)
        if xwls is not None:
            Vm_wls, Va_wls = split_vm_va(xwls.reshape(-1, 2*Nb))
        else:
            Vm_wls = Va_wls = None
        if xhat is not None:
            Vm_hat, Va_hat = split_vm_va(xhat.reshape(-1, 2*Nb))
        else:
            Vm_hat = Va_hat = None
    else:
        raise ValueError("mode must be 'stride_last' or 'full_seq'")

    out = {"split": os.path.basename(npz_path), "mode": mode}
    # WLS → GT
    if Vm_wls is not None:
        out["rmse_vm_wls_pu"] = float(rmse(Vm_wls, Vm_gt))
        out["rmse_th_wls_deg"] = float(rmse(Va_wls, Va_gt) * 180/np.pi)
    # TAGRU → GT（若你已导出预测到 npz）
    if Vm_hat is not None:
        out["rmse_vm_hat_pu"] = float(rmse(Vm_hat, Vm_gt))
        out["rmse_th_hat_deg"] = float(rmse(Va_hat, Va_gt) * 180/np.pi)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/windows_ieee33")
    ap.add_argument("--tag", default="W96")
    ap.add_argument("--mode", choices=["stride_last","full_seq"], default="stride_last")
    ap.add_argument("--out_csv", default="wls_baseline_eval.csv")
    args = ap.parse_args()

    rows = []
    for split in ["train", "val", "test"]:
        npz_path = os.path.join(args.data_dir, f"{args.tag}_{split}.npz")
        if not os.path.exists(npz_path):
            print(f"[Skip] {npz_path} not found")
            continue
        res = eval_split(npz_path, mode=args.mode)
        print(f"[{split}] {res}")
        rows.append(res)
    # 写 CSV
    keys = sorted({k for r in rows for k in r.keys()})
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    print(f"[Done] Saved to {args.out_csv}")

if __name__ == "__main__":
    main()
