#!/bin/bash

# 使用7B模型的启动脚本，可能有更好的MUSA兼容性

echo "==> 启动 Qwen3-Coder-7B-Instruct 服务器 (更好的MUSA兼容性)"

# 设置环境变量
export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=0,1
export HF_HOME=/root/autodl-tmp/qwen/models
export TRANSFORMERS_CACHE=/root/autodl-tmp/qwen/models
export HF_HUB_CACHE=/root/autodl-tmp/qwen/models

mkdir -p /root/autodl-tmp/qwen/models

echo "使用较小的7B模型，可能有更好的MUSA兼容性"

# 启动7B模型
python3 simple_qwen_server.py \
    --model "Qwen/Qwen3-Coder-7B-Instruct" \
    --port 6008 \
    --host 0.0.0.0
