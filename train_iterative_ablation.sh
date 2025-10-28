#!/bin/bash

# DIFF_GRM 迭代去噪推理方案训练脚本
# 基于Beauty数据集，使用guided masking策略

# 设置代理（如果需要）
export http_proxy=http://oversea-squid2.ko.txyun:11080
export https_proxy=http://oversea-squid2.ko.txyun:11080
export no_proxy=localhost,127.0.0.1,localaddress,localdomain.com,internal,corp.kuaishou.com,test.gifshow.com,staging.kuaishou.com

# 创建输出目录
mkdir -p runs/beauty/iterative_ablation

# 训练命令
CUDA_VISIBLE_DEVICES=0 python3 main.py \
  --category=Beauty \
  --train_batch_size=1024 \
  --model=DIFF_GRM \
  --n_digit=4 \
  --masking_strategy=guided \
  --guided_refresh_each_step=false \
  --guided_select=least \
  --guided_conf_metric=msp \
  --encoder_n_layer=1 \
  --decoder_n_layer=4 \
  --n_head=4 \
  --n_embd=256 \
  --n_inner=1024 \
  --train_sliding=true \
  --min_hist_len=2 \
  --eval_start_epoch=20 \
  --lr=0.01 \
  --label_smoothing=0.2 \
  --sent_emb_model=sentence-transformers/sentence-t5-base \
  --sent_emb_dim=768 \
  --sent_emb_pca=256 \
  --sent_emb_batch_size=256 \
  --normalize_after_pca=true \
  --force_regenerate_opq=true \
  --share_decoder_output_embedding=true \
  --beam_search_modes='["confidence","random","iterative","iterative_simple"]' \
  --codes_per_step=1 \
  --confidence_threshold=0.5 \
  --temperature=0.07 \
  > runs/beauty/iterative_ablation/ls02_t5_pca256_guided_least_0_msp_1e4d_256dim_iterative_ablation.txt 2>&1 &

echo "Training started with PID: $!"
echo "Log file: runs/beauty/iterative_ablation/ls02_t5_pca256_guided_least_0_msp_1e4d_256dim_iterative_ablation.txt"
echo "To monitor: tail -f runs/beauty/iterative_ablation/ls02_t5_pca256_guided_least_0_msp_1e4d_256dim_iterative_ablation.txt"
