#!/usr/bin/env bash
set -e

# Original DC
# WANDB_SILENT=true python main_original.py \
# WANDB_SILENT=true python main_fused.py \

WANDB_SILENT=true python main_optimalFuse.py \
    --num_exp=1 \
    --method=DC \
    --dataset=CIFAR10 \
    --model=ConvNet \
    --ipc=10 \
    --Iteration=1 \
    --lr_img=0.1 \
    --lr_net=0.01 \
    --batch_real=256 \
    --batch_train=256 \
    --init=real \
    --data_path=/scratch/yguo25/files/mtt-distillation/dataset \
    --Fuse=2 \
    --v_fuse \
    --use-barrier \
    # --no-preallocate
    # --fusion-ops triton \
    # --kernel-package=networks.grouped_kernels \
    # --conv13-module=networks.grouped_kernels.flexconv13_triton \
    # --norm13-module=networks.grouped_kernels.flexnorm13 \
    # --conv-bwd-module=networks.grouped_kernels.flexconv24 \




# # WANDB_SILENT=true python main_Hfuse.py \
# WANDB_SILENT=true python main_original.py \
#     --num_exp=1 \
#     --method=DC \
#     --dataset=CIFAR10 \
#     --model=ConvNet \
#     --ipc=10 \
#     --Iteration=1 \
#     --lr_img=0.1 \
#     --lr_net=0.01 \
#     --batch_real=256 \
#     --batch_train=256 \
#     --init=real \
#     --data_path=/scratch/yguo25/files/mtt-distillation/dataset \
#     --Fuse=2 \
#     --v_fuse \
#     --use-barrier \
#     # --datalayout=f_f