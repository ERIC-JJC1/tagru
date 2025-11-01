#!/bin/bash
# 文件位置: scripts/run_adaptive_sweeps.sh
# 描述: [!! 新文件 !!] 启动两个模型的 W&B 参数搜索

# 替换为你的 WandB 项目名称
WANDB_PROJECT="GM-SE-Adaptive" 
WANDB_ENTITY="a530029885-southeast-university"  # 替换为你的 W&B 用户名/实体

echo "--- 1. 启动 Supervised (Robust) 模型的参数搜索 ---"
# 我们为这个 sweep 指定一个组名
wandb sweep --project $WANDB_PROJECT --entity $WANDB_ENTITY sweeps/tagru_sup_robust_sweep.yaml
# wandb agent [SWEEP_ID_FROM_ABOVE]

echo ""
echo "--- 2. 启动 Residual (Accuracy) 模型的参数搜索 ---"
wandb sweep --project $WANDB_PROJECT --entity $WANDB_ENTITY sweeps/tagru_res_accuracy_sweep.yaml
# wandb agent [SWEEP_ID_FROM_ABOVE]

echo ""
echo "请为上述两个 sweep 分别运行 'wandb agent [SWEEP_ID]' 命令。"