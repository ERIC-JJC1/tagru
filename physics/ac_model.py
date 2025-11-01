# physics/ac_model.py (修正版)
import numpy as np
import math # 导入 math 模块以使用 math.pi

def wrap_angle(a):
    """将角度包裹在 [-pi, pi] 范围内"""
    # 使用 math.pi 替代 np.pi 以兼容非 numpy 输入，尽管这里都是 numpy
    return (a + math.pi) % (2 * math.pi) - math.pi

def unpack_state(x, nbus):
    """
    从状态向量 x 解包电压幅值 vm 和相角 va。
    假设输入 x 的格式是 [Vm, Va]。
    """
    vm = x[..., :nbus] # 前半部分是 Vm
    va = x[..., nbus:] # 后半部分是 Va
    return vm, va

def h_measure(ybus, x, ztype, baseMVA, slack_pos):
    """
    根据状态向量 x 计算预期的测量值 h(x)。(Numpy 版本)
    输入:
      ybus: (N, N) complex - 导纳矩阵
      x: (2N,) float      - 状态向量 [Vm, Va]
      ztype: (4, M) int     - 测量类型和位置
      baseMVA: float        - 基准功率
      slack_pos: int        - 平衡节点索引 (0-based)
    返回:
      h: (M,) float        - 预期测量值
    """
    x = np.asarray(x, dtype=np.float64) # 确保是 numpy float64
    nbus = x.shape[-1] // 2

    # [!! 修正 !!] 正确接收 unpack_state 的返回值
    vm, theta = unpack_state(x, nbus)

    # 检查维度是否匹配
    if ybus.shape[0] != nbus:
        raise ValueError(f"Ybus dimension {ybus.shape[0]} does not match state dimension {nbus}")

    # [!! 修正 !!] 使用正确的 vm 和 theta 计算复数电压 phasor v
    v = vm * (np.cos(theta) + 1j * np.sin(theta))

    # 计算注入电流和功率 (保持不变)
    # 使用 ybus.dot(v) 或 ybus @ v 进行矩阵乘法
    try:
        I = ybus @ v
    except TypeError: # 处理 scipy sparse matrix 的情况
         I = ybus.dot(v)

    S = v * np.conj(I) # S = V * I_conj
    P = S.real * baseMVA
    Q = S.imag * baseMVA

    # 计算 h(x) (保持不变, 但现在基于正确的 P, Q, vm, theta)
    M = ztype.shape[1]
    h = np.zeros(M, dtype=np.float64) # 使用 float64 以保持精度

    # 获取平衡节点的角度 theta[slack_pos]
    # 需要处理 slack_pos 可能超出 theta 数组范围的情况（尽管不太可能）
    slack_angle = theta[slack_pos] if slack_pos < len(theta) else 0.0

    for k in range(M):
        # 确保 ztype[:, k] 返回的是 4 个值
        if ztype.shape[0] >= 4:
            t = int(ztype[0, k]) # 测量类型
            b = int(ztype[1, k]) # 母线编号 (1-based)
            # 忽略 ztype 的第 3 和第 4 行 (from_bus, to_bus or phase info)
        else:
            # 处理可能的 ztype 格式错误
            print(f"Warning: ztype has unexpected shape {ztype.shape} at measurement index {k}")
            continue # 跳过这个测量

        bi = b - 1 # 转换为 0-based 索引

        # 检查索引是否有效
        if not (0 <= bi < nbus):
            print(f"Warning: Invalid bus index {bi} (from 1-based {b}) for measurement index {k}. Skipping.")
            continue # 跳过无效索引

        if t == 5: # Vm
            h[k] = vm[bi]
        elif t == 6: # Va (relative to slack)
            # 只有非平衡节点才计算相对相角
            h[k] = 0.0 if bi == slack_pos else wrap_angle(theta[bi] - slack_angle)
        elif t == 2: # Pi
            h[k] = P[bi]
        elif t == 4: # Qi
            h[k] = Q[bi]
        # 可以添加对其他类型 (如线路潮流) 的处理 (如果需要)
        # else:
        #     print(f"Warning: Unsupported measurement type {t} at index {k}. Setting h[k]=0.")
        #     h[k] = 0.0

    return h # 返回 float64