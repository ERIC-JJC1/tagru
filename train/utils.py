# train/utils.py
#
# 公共辅助函数，用于所有训练脚本

import numpy as np
import torch
import argparse
import os

def set_seed(seed):
    """设置所有随机种子以保证可复现性"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def str2bool(v):
    """用于 argparse 的布尔值转换函数"""
    if isinstance(v, bool):
       return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def make_plateau_scheduler(optimizer: torch.optim.Optimizer, patience=None, factor=None):
    """
    创建 ReduceLROnPlateau 调度器。
    支持从环境变量或函数参数覆盖 patience 和 factor。
    """
    # 优先使用函数参数，其次是环境变量，最后是硬编码默认值
    PATIENCE = int(os.getenv("PLATEAU_PATIENCE", "10"))
    FACTOR = float(os.getenv("PLATEAU_FACTOR", "0.5"))
    
    if patience is not None:
        PATIENCE = int(patience)
    if factor is not None:
        FACTOR = float(factor)

    try:
        # 尝试使用 verbose=True (PyTorch 1.9+?)
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=PATIENCE, factor=FACTOR, verbose=True
        )
    except TypeError:
        # 回退到不支持 verbose 的版本 (旧版 PyTorch)
        print(f"Info: Creating ReduceLROnPlateau(patience={PATIENCE}, factor={FACTOR}) without verbose.")
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=PATIENCE, factor=FACTOR
        )