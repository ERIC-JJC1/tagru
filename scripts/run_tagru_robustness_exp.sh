#!/bin/bash
#
# 运行 TAGRU (全监督) 模型的鲁棒性/消融实验
# 测试不同量测缺失率 (Missing Rate) 和异常值率 (Outlier Rate)
#
# 假设:
# 1. train/train_tagru_supervised.py 已经应用了 Patch 1.2 (支持 --missing_rate 等参数)
# 2. 依赖项已安装 (torch, wandb, etc.)
# 3. 结果将保存到 checkpoints/ 和 logs/

echo "--- 开始 TAGRU (全监督) 鲁棒性实验 ---"

# --- 实验配置 ---
# (使用您训练得到的最佳模型所对应的超参数)
# (!! 请根据您的最佳模型修改以下参数 !!)
BEST_LR=0.001
BEST_HIDDEN_DIM=256
BEST_NUM_LAYERS=2
BEST_GNN_HIDDEN=128
BEST_GNN_LAYERS=2
BEST_W_TEMP_TH=0.01
BEST_W_TEMP_VM=0.01

DATA_DIR="data/windows_ieee33"
TAG="W24"
EPOCHS=100
BATCH_SIZE=32
SEED=42
WANDB_PROJECT="GridSE_TAGRU_Robustness" # 统一的 W&B 项目

# --- 实验循环 ---
LOG_DIR="logs"
mkdir -p $LOG_DIR
LOG_FILE="${LOG_DIR}/robustness_tagru_${TAG}.log"
echo "实验日志保存在: ${LOG_FILE}"

# 清空旧日志
> $LOG_FILE

# 循环体
MISSING_RATES="0.0 0.05 0.10 0.20"
OUTLIER_RATES="0.0 0.01 0.02 0.05"

# 1. 测试量测缺失 (Outlier Rate = 0.0)
for MR in $MISSING_RATES; do
    echo "--- 运行: Missing Rate = ${MR}, Outlier Rate = 0.0 ---" | tee -a $LOG_FILE
    
    # 构造 WandB 运行名称
    RUN_NAME="robust_MR${MR}_OR0.0_seed${SEED}"
    
    python train/train_tagru_supervised.py \
        --data_dir $DATA_DIR --tag $TAG \
        --epochs $EPOCHS --batch_size $BATCH_SIZE --lr $BEST_LR \
        --hidden_dim $BEST_HIDDEN_DIM --num_layers $BEST_NUM_LAYERS \
        --gnn_hidden $BEST_GNN_HIDDEN --gnn_layers $BEST_GNN_LAYERS \
        --w_temp_th $BEST_W_TEMP_TH --w_temp_vm $BEST_W_TEMP_VM \
        --seed $SEED \
        --wandb_project $WANDB_PROJECT --wandb_name $RUN_NAME \
        --missing_rate $MR \
        --outlier_rate 0.0 \
        2>&1 | tee -a $LOG_FILE
    
    echo "--- 运行 ${RUN_NAME} 完成 ---" | tee -a $LOG_FILE
done

# 2. 测试异常值 (Missing Rate = 0.0)
for OR in $OUTLIER_RATES; do
    # 跳过 0.0，因为 MR=0.0, OR=0.0 的基线已在上面运行
    if [ "$OR" == "0.0" ]; then
        continue
    fi

    echo "--- 运行: Missing Rate = 0.0, Outlier Rate = ${OR} ---" | tee -a $LOG_FILE
    
    RUN_NAME="robust_MR0.0_OR${OR}_seed${SEED}"
    
    python train/train_tagru_supervised.py \
        --data_dir $DATA_DIR --tag $TAG \
        --epochs $EPOCHS --batch_size $BATCH_SIZE --lr $BEST_LR \
        --hidden_dim $BEST_HIDDEN_DIM --num_layers $BEST_NUM_LAYERS \
        --gnn_hidden $BEST_GNN_HIDDEN --gnn_layers $BEST_GNN_LAYERS \
        --w_temp_th $BEST_W_TEMP_TH --w_temp_vm $BEST_W_TEMP_VM \
        --seed $SEED \
        --wandb_project $WANDB_PROJECT --wandb_name $RUN_NAME \
        --missing_rate 0.0 \
        --outlier_rate $OR \
        2>&1 | tee -a $LOG_FILE
        
    echo "--- 运行 ${RUN_NAME} 完成 ---" | tee -a $LOG_FILE
done

echo "--- 所有鲁棒性实验已完成 ---"