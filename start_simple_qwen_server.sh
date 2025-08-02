#!/bin/bash

# 简化版Qwen3-Coder-30B-A3B-Instruct 模型部署启动脚本
# 适配摩尔线程 MTT S4000 GPU 环境，解决MUSA兼容性问题

echo "==> 启动简化版 Qwen3-Coder-30B-A3B-Instruct 服务器"
echo "==> 检查环境..."

# 检查Python环境
python3 --version
echo "检查torch和torch_musa..."
python3 -c "import torch; import torch_musa; print('PyTorch版本:', torch.__version__); print('MUSA可用:', torch.musa.is_available()); print('MUSA设备数量:', torch.musa.device_count())"

echo "==> 设置环境变量"
export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=0,1  # 使用两张MTT S4000卡
export PYTORCH_MUSA_ALLOC_CONF=max_split_size_mb:128

# 设置MUSA兼容性环境变量
export MUSA_VISIBLE_DEVICES=0,1
export TORCH_MUSA_ENABLE_ATTENTION_SCALE=1

# 设置模型缓存目录到有足够空间的位置
export HF_HOME=/root/autodl-tmp/qwen/models
export TRANSFORMERS_CACHE=/root/autodl-tmp/qwen/models
export HF_HUB_CACHE=/root/autodl-tmp/qwen/models

# 创建模型目录
mkdir -p /root/autodl-tmp/qwen/models

echo "模型将存储到: /root/autodl-tmp/qwen/models"

echo "==> 启动简化版模型服务器..."
echo "监听端口: 6006"
echo "模型: Qwen/Qwen3-Coder-30B-A3B-Instruct"
echo "镜像源: https://hf-mirror.com"
echo "版本: 简化版 (MUSA优化)"

# 启动简化版服务器，输出日志到文件
python3 simple_qwen_server.py \
    --model "Qwen/Qwen3-Coder-30B-A3B-Instruct" \
    --port 6006 \
    --host 0.0.0.0 \
    2>&1 | tee simple_qwen_server.log

echo "简化版服务器已停止"
