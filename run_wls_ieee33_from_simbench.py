# run_wls_ieee33_from_simbench.py  (异步采样 + DG 接入 + PMU/SCADA/伪量测)
import numpy as np
import pandapower as pp
import math

from build_ieee33_with_pp import build_ieee33
from profiles_from_simbench import get_scalers_from_simbench
from measurements_and_wls import state_estimation  # 只用 WLS 核心求解
from data_pipeline.make_windows import build_dataset_from_sequences

# ========== 配置 ==========
SEED = 42
N_DAYS = 28
STEPS_PER_DAY = 96              # 15 分钟步长
SLACK_BUS = 1                   # IEEE33 默认 1 号平衡母线
BASE_DT_MIN = 15

# 量测布置（1-based）
PMU_BUSES   = [2, 6, 9, 29]
SCADA_BUSES = [4, 12, 14, 27]

# 噪声
PMU_VM_STD   = 0.005                   # PMU |V| 噪声 [p.u.]
PMU_TH_STD   = np.deg2rad(0.2)         # PMU θ 噪声 [rad]
SCADA_P_STD  = 0.01                    # SCADA P 注入噪声 [MW]
SCADA_Q_STD  = 0.01                    # SCADA Q 注入噪声 [MVAr]
SCADA_VM_STD = 0.01                    # SCADA |V| 噪声 [p.u.]
PSEUDO_P_STD = 0.10                    # 伪量测（非 SCADA 母线）
PSEUDO_Q_STD = 0.10

# 异步采样设置
PMU_PERIOD   = 1        # PMU 每 1 步采样（可理解为 15 分钟）
SCADA_PERIOD = 4        # SCADA 每 4 步采样（1 小时）
PMU_JITTER_STD_STEPS = 0.0   # PMU 采样相位抖动（步），设为 0 关闭
SCADA_JITTER_STD_STEPS = 0.5 # SCADA 采样相位抖动（步），0.5 ≈ 7.5min 抖动
PMU_DROP_PROB   = 0.00  # PMU 随机丢包概率
SCADA_DROP_PROB = 0.02  # SCADA 随机丢包概率

# “未采样时刻”的退权：把该通道对应 R 置为大值（WLS 会弱化权重）
BIG_VARIANCE = 1e6

ITER_MAX  = 30
THRESHOLD = 1e-5

# 滑窗输出
OUT_DIR   = "data/windows_ieee33"
TAG_W24   = "W24";  W24 = 24; STRIDE24 = 12
TAG_W96   = "W96";  W96 = 96; STRIDE96 = 24


def make_pv_profile(T, steps_per_day, rng, peak_pu=1.0, cloud_std=0.15):
    """简洁 PV 曲线：白天呈钟形，夜晚为 0，叠加轻微云层噪声。返回 [0,1] 标准化功率。"""
    t = np.arange(T)
    hour = (t % steps_per_day) / steps_per_day * 24.0
    # 日出6点-日落18点；用余弦钟形
    daylight = (hour >= 6) & (hour <= 18)
    x = (hour - 12.0) / 6.0  # -1..1
    bell = np.clip(1.0 - x**2, 0.0, 1.0)  # 简易钟形
    prof = np.zeros(T, dtype=float)
    prof[daylight] = bell[daylight]
    prof = prof * peak_pu
    prof = np.clip(prof + rng.normal(0, cloud_std, size=T), 0.0, None)
    return prof

def make_wind_profile(T, rng, mean_pu=0.45, std_pu=0.20, ar=0.85):
    """简洁风电曲线：AR(1) 噪声 + 截断到 [0,1]。"""
    w = rng.normal(0, std_pu, size=T)
    x = np.zeros(T, dtype=float)
    x[0] = mean_pu
    for i in range(1, T):
        x[i] = ar * x[i-1] + (1-ar) * mean_pu + w[i]
    return np.clip(x, 0.0, 1.0)

def schedule_next_time(t0, period, jitter_std, rng):
    """给定当前 t0、周期与抖动（步），生成下次采样时刻（>= t0）。"""
    jitter = int(round(rng.normal(0, jitter_std)))
    nxt = t0 + max(1, period) + jitter
    return max(nxt, t0 + 1)

def main():
    rng = np.random.default_rng(SEED)

    # 1) 建网 + 基准负荷
    net, ybus, baseMVA, load_nodes, base_loadPQ, bus_ids = build_ieee33()
    nbus = len(bus_ids)
    slack_pos = int(SLACK_BUS - 1)
    print(f"[NET] IEEE33: |bus|={nbus}, baseMVA={baseMVA}; slack={SLACK_BUS}")

    # 2) 加入 DG：风(21,29)；光(30,32,24,5)
    wind_buses = [21, 29]
    pv_buses   = [30, 32, 24, 5]

    # 先建立静态 sgen（p_mw 正数代表发电注入，注意与负荷方向一致性）
    # 这里用标称容量（MW），后续每步按 profile 赋值
    DG_CAP_WIND = {21: 1.2, 29: 1.5}  # 你可按需调整
    DG_CAP_PV   = {30: 1.0, 32: 1.0, 24: 0.8, 5: 0.6}

    # 将母线号映射到 pandapower bus id
    def pp_bus_id(bus_1b):
        return bus_ids[bus_1b - 1]

    # 创建 sgen（若网里已含有 sgen，可先清理或直接追加）
    for b, cap in DG_CAP_WIND.items():
        pp.create_sgen(net, bus=pp_bus_id(b), p_mw=0.0, q_mvar=0.0, name=f"WIND@{b}")
    for b, cap in DG_CAP_PV.items():
        pp.create_sgen(net, bus=pp_bus_id(b), p_mw=0.0, q_mvar=0.0, name=f"PV@{b}")

    # 3) 时序缩放因子（负荷来自 SimBench）
    P_scale, Q_scale = get_scalers_from_simbench(n_days=N_DAYS, steps_per_day=STEPS_PER_DAY)
    T = P_scale.size

    # DG profile
    pv_prof = make_pv_profile(T, STEPS_PER_DAY, rng)
    wind_prof = make_wind_profile(T, rng)

    # 4) 准备“固定通道表”（保证每个 t 的 z 维度恒定）
    # 通道顺序：PMU |V| -> PMU θ (非slack) -> SCADA P -> SCADA Q -> SCADA |V| -> 伪量测 P -> 伪量测 Q
    pmu = sorted(set(PMU_BUSES))
    sca = sorted(set(SCADA_BUSES))
    pseudo_nodes = [int(n) for n in load_nodes if n not in sca]  # 1-based

    chan_rows = []
    # PMU |V|
    for b in pmu:
        chan_rows.append(("vm_pmu", b))
    # PMU θ（相对 slack）
    for b in pmu:
        if b != SLACK_BUS:
            chan_rows.append(("th_pmu", b))
    # SCADA P/Q/|V|
    for b in sca:
        chan_rows.append(("P_scada", b))
    for b in sca:
        chan_rows.append(("Q_scada", b))
    for b in sca:
        chan_rows.append(("vm_scada", b))
    # 伪量测 P/Q（非 SCADA 负荷母线）
    for b in pseudo_nodes:
        chan_rows.append(("P_pseudo", b))
    for b in pseudo_nodes:
        chan_rows.append(("Q_pseudo", b))

    M_ch = len(chan_rows)
    print(f"[MEAS] channels={M_ch}  (PMU={len(pmu)} | SCADA={len(sca)} | PSEUDO={len(pseudo_nodes)})")

    # 为异步建立各通道采样计划
    # PMU: period=1（每步），可丢包
    # SCADA: period=4（1 小时），带抖动 & 丢包
    next_sample_time = np.zeros(M_ch, dtype=int)
    for k, (kind, b) in enumerate(chan_rows):
        if kind.startswith("vm_pmu") or kind.startswith("th_pmu"):
            next_sample_time[k] = 0  # 每步都采（可配丢包）
        elif kind.startswith("P_scada") or kind.startswith("Q_scada") or kind.startswith("vm_scada"):
            # 随机初始化相位（0..period-1），再加抖动
            base_phase = rng.integers(0, SCADA_PERIOD)
            jitter = int(round(rng.normal(0, SCADA_JITTER_STD_STEPS)))
            next_sample_time[k] = max(0, base_phase + jitter)
        else:
            # 伪量测当作每步更新（更松噪声）
            next_sample_time[k] = 0

    # === 序列容器 ===
    Z_seq, M_seq, R_seq, X_seq = [], [], [], []
    XWLS_seq, ZTYPE_seq = [], []

    th_rmse_list, vm_rmse_list = [], []

    # 5) 主时间循环
    for t in range(T):
        # 5.1 负荷（MW/MVAr）
        P_t = base_loadPQ[0] * P_scale[t]
        Q_t = base_loadPQ[1] * Q_scale[t]

        net.load["p_mw"] = 0.0; net.load["q_mvar"] = 0.0
        for idx_l, bus1b in enumerate(load_nodes):
            ppb = pp_bus_id(bus1b)
            sel = (net.load.bus == ppb)
            cnt = int(sel.sum()) if int(sel.sum()) > 0 else 1
            net.load.loc[sel, "p_mw"]   = P_t[idx_l] / cnt
            net.load.loc[sel, "q_mvar"] = Q_t[idx_l] / cnt

        # 5.2 DG 注入（按 profile 赋值，功率正号代表发）
        # 注意：配电常用“负荷为正、发电为负”的建模也见到，但 pandapower sgen.p_mw > 0 表示注入，这里采用注入为正
        for b, cap in DG_CAP_WIND.items():
            sel = (net.sgen.name == f"WIND@{b}")
            net.sgen.loc[sel, "p_mw"] = cap * wind_prof[t]
            net.sgen.loc[sel, "q_mvar"] = 0.0  # 如需无功策略可自行扩展
        for b, cap in DG_CAP_PV.items():
            sel = (net.sgen.name == f"PV@{b}")
            net.sgen.loc[sel, "p_mw"] = cap * pv_prof[t]
            net.sgen.loc[sel, "q_mvar"] = 0.0

        # 5.3 潮流 → 真值
        pp.runpp(net, calculate_voltage_angles=True, numba=False)
        vm = net.res_bus.vm_pu.to_numpy()
        va = np.deg2rad(net.res_bus.va_degree.to_numpy())
        v_true = vm * (np.cos(va) + 1j*np.sin(va))

        P_inj_true = net.res_bus.p_mw.to_numpy()
        Q_inj_true = net.res_bus.q_mvar.to_numpy()

        vm_true = np.abs(v_true)
        th_true = np.angle(v_true)

        rng_t = np.random.default_rng(SEED + t)

        # 5.4 构造固定长度通道：Z/M/R/ztype
        z = np.zeros(M_ch, dtype=float)
        m = np.zeros(M_ch, dtype=np.float32)
        r = np.zeros(M_ch, dtype=np.float32)  # 方差
        ztype = np.zeros((4, M_ch), dtype=int)

        # 为“未采样”时保持数值稳定，保存上一时刻值（首次若未采样则用真值）
        if t == 0:
            prev_z = np.zeros(M_ch, dtype=float)
        else:
            prev_z = Z_seq[-1].copy()

        for k, (kind, b) in enumerate(chan_rows):
            # 判断当前时刻是否采样
            do_sample = False
            if kind.startswith("vm_pmu") or kind.startswith("th_pmu"):
                # PMU 每步“有机会”采样（可丢包）
                drop = (rng_t.random() < PMU_DROP_PROB)
                do_sample = (t >= next_sample_time[k]) and (not drop)
                # 下次采样时刻（若做了采样）
                if do_sample:
                    next_sample_time[k] = t + PMU_PERIOD  # PMU_JITTER 通常设 0
            elif kind.startswith("P_scada") or kind.startswith("Q_scada") or kind.startswith("vm_scada"):
                drop = (rng_t.random() < SCADA_DROP_PROB)
                if t >= next_sample_time[k] and (not drop):
                    do_sample = True
                    next_sample_time[k] = schedule_next_time(t, SCADA_PERIOD, SCADA_JITTER_STD_STEPS, rng_t)
            else:
                # 伪量测每步采样
                do_sample = True

            if kind == "vm_pmu":
                if do_sample:
                    z[k] = vm_true[b-1] + rng_t.normal(0, PMU_VM_STD)
                    m[k] = 1.0; r[k] = PMU_VM_STD**2
                else:
                    z[k] = prev_z[k]; m[k] = 0.0; r[k] = BIG_VARIANCE
                ztype[:, k] = [5, b, 0, 0]

            elif kind == "th_pmu":
                if do_sample:
                    if b != SLACK_BUS:
                        z[k] = (th_true[b-1] - th_true[SLACK_BUS-1]) + rng_t.normal(0, PMU_TH_STD)
                    else:
                        z[k] = 0.0
                    m[k] = 1.0; r[k] = PMU_TH_STD**2
                else:
                    z[k] = prev_z[k]; m[k] = 0.0; r[k] = BIG_VARIANCE
                ztype[:, k] = [6, b, 0, 0]

            elif kind == "P_scada":
                if do_sample:
                    z[k] = P_inj_true[b-1] + rng_t.normal(0, SCADA_P_STD)
                    m[k] = 1.0; r[k] = SCADA_P_STD**2
                else:
                    z[k] = prev_z[k]; m[k] = 0.0; r[k] = BIG_VARIANCE
                ztype[:, k] = [2, b, 0, 0]

            elif kind == "Q_scada":
                if do_sample:
                    z[k] = Q_inj_true[b-1] + rng_t.normal(0, SCADA_Q_STD)
                    m[k] = 1.0; r[k] = SCADA_Q_STD**2
                else:
                    z[k] = prev_z[k]; m[k] = 0.0; r[k] = BIG_VARIANCE
                ztype[:, k] = [4, b, 0, 0]

            elif kind == "vm_scada":
                if do_sample:
                    z[k] = vm_true[b-1] + rng_t.normal(0, SCADA_VM_STD)
                    m[k] = 1.0; r[k] = SCADA_VM_STD**2
                else:
                    z[k] = prev_z[k]; m[k] = 0.0; r[k] = BIG_VARIANCE
                ztype[:, k] = [5, b, 0, 0]

            elif kind == "P_pseudo":
                z[k] = P_inj_true[b-1] + rng_t.normal(0, PSEUDO_P_STD)
                m[k] = 1.0; r[k] = PSEUDO_P_STD**2
                ztype[:, k] = [2, b, 0, 0]

            elif kind == "Q_pseudo":
                z[k] = Q_inj_true[b-1] + rng_t.normal(0, PSEUDO_Q_STD)
                m[k] = 1.0; r[k] = PSEUDO_Q_STD**2
                ztype[:, k] = [4, b, 0, 0]

            else:
                raise ValueError(f"unknown channel kind={kind}")

        # 5.5 WLS：用“退权后的全量 z/R/ztype”
        err_cov = np.diag(r.astype(float))
        v_hat, iters = state_estimation(
            ybus, z.astype(float), ztype.astype(int), err_cov, ITER_MAX, THRESHOLD, vtrue=v_true
        )

        # 5.6 评估
        dth = (np.angle(v_hat) - np.angle(v_true))
        dth = (dth + np.pi) % (2*np.pi) - np.pi
        dth[SLACK_BUS-1] = 0.0
        th_rmse = float(np.sqrt(np.mean(dth**2)))
        vm_rmse = float(np.sqrt(np.mean((np.abs(v_hat) - np.abs(v_true))**2)))
        th_rmse_list.append(th_rmse); vm_rmse_list.append(vm_rmse)

        if (t % 24) == 0:
            print(f"[t={t:03d}] it={iters:02d}  θ-RMSE={np.rad2deg(th_rmse):.3f} deg, |V|-RMSE={vm_rmse:.4f} p.u.")

        # 5.7 打包到时序
        # 真值相对角
        va_rel = va - va[slack_pos]
        va_rel = (va_rel + np.pi) % (2*np.pi) - np.pi
        x_true_t = np.concatenate([vm, va_rel]).astype(np.float32)  # [Vm, Va]

        # WLS 相对角
        va_wls = np.angle(v_hat); vm_wls = np.abs(v_hat)
        va_wls_rel = va_wls - va_wls[slack_pos]
        va_wls_rel = (va_wls_rel + np.pi) % (2*np.pi) - np.pi
        x_wls_t = np.concatenate([vm_wls.astype(np.float32), va_wls_rel.astype(np.float32)]).astype(np.float32)

        Z_seq.append(z.astype(np.float32))
        M_seq.append(m.astype(np.float32))
        R_seq.append(r.astype(np.float32))
        X_seq.append(x_true_t)
        XWLS_seq.append(x_wls_t)
        ZTYPE_seq.append(ztype.astype(np.int16))

    print("\n==== Summary over T steps ====")
    print(f"θ-RMSE (deg) mean = {np.rad2deg(np.mean(th_rmse_list)):.3f}")
    print(f"|V|-RMSE (p.u.) mean = {np.mean(vm_rmse_list):.4f}")

    # 6) 构建滑窗数据集
    Z      = np.stack(Z_seq)        # [T, M]
    M      = np.stack(M_seq)        # [T, M]  (0/1)
    R      = np.stack(R_seq)        # [T, M]
    X_true = np.stack(X_seq)        # [T, 2N] (Vm, Va)
    X_wls  = np.stack(XWLS_seq)     # [T, 2N]
    ZTYPE  = np.stack(ZTYPE_seq)    # [T, 4, M]

    meta = {
        "bus_count": nbus,
        "slack_pos": slack_pos,
        "baseMVA": float(baseMVA),
        "pmu_period": PMU_PERIOD,
        "scada_period": SCADA_PERIOD,
        "pmu_drop_prob": PMU_DROP_PROB,
        "scada_drop_prob": SCADA_DROP_PROB,
        "dt_minutes": BASE_DT_MIN,
        "channel_schema": "vm_pmu, th_pmu, P_scada, Q_scada, vm_scada, P_pseudo, Q_pseudo"
    }

    print(f"\n[BUILD] sequences => Z{Z.shape} M{M.shape} R{R.shape} X{X_true.shape} Xwls{X_wls.shape} ZTYPE{ZTYPE.shape}")
    build_dataset_from_sequences(
        Z, M, R, X_true, meta,
        out_dir=OUT_DIR,
        tag=TAG_W24, W=W24, stride=STRIDE24, state_layout="Vtheta",
        extra={"x_wls": X_wls, "ztype": ZTYPE}
    )
    build_dataset_from_sequences(
        Z, M, R, X_true, meta,
        out_dir=OUT_DIR,
        tag=TAG_W96, W=W96, stride=STRIDE96, state_layout="Vtheta",
        extra={"x_wls": X_wls, "ztype": ZTYPE}
    )
    print(f"[DONE] npz 写入 {OUT_DIR}，可用 tools/validate_windows.py 体检。")


if __name__ == "__main__":
    main()
