#!/bin/bash

# 清理已下载的模型文件脚本

echo "==> 清理Hugging Face缓存和已下载的模型文件"

# 检查现有缓存目录
echo "检查现有缓存目录..."
if [ -d "/root/.cache/huggingface" ]; then
    echo "发现默认缓存目录: /root/.cache/huggingface"
    du -sh /root/.cache/huggingface/ 2>/dev/null || echo "无法计算大小"
    ls -la /root/.cache/huggingface/hub/ 2>/dev/null || echo "hub目录不存在"
fi

# 删除默认缓存目录中的Qwen模型
echo ""
echo "==> 删除已下载的Qwen模型文件..."
if [ -d "/root/.cache/huggingface/hub/models--Qwen--Qwen3-Coder-30B-A3B-Instruct" ]; then
    echo "删除: /root/.cache/huggingface/hub/models--Qwen--Qwen3-Coder-30B-A3B-Instruct"
    rm -rf "/root/.cache/huggingface/hub/models--Qwen--Qwen3-Coder-30B-A3B-Instruct"
    echo "✓ 已删除Qwen模型缓存"
else
    echo "未找到Qwen模型缓存目录"
fi

# 删除其他可能的缓存文件
echo ""
echo "==> 清理其他相关缓存..."

# 清理transformers缓存
if [ -d "/root/.cache/transformers" ]; then
    echo "清理transformers缓存..."
    rm -rf /root/.cache/transformers/*
    echo "✓ 已清理transformers缓存"
fi

# 清理torch缓存
if [ -d "/root/.cache/torch" ]; then
    echo "清理torch缓存..."
    rm -rf /root/.cache/torch/hub/*
    echo "✓ 已清理torch hub缓存"
fi

# 检查清理后的空间
echo ""
echo "==> 检查清理后的磁盘空间..."
df -h /root/.cache/ 2>/dev/null || df -h /

# 创建新的模型存储目录
echo ""
echo "==> 创建新的模型存储目录..."
mkdir -p /root/autodl-tmp/qwen/models
chmod 755 /root/autodl-tmp/qwen/models
echo "✓ 已创建目录: /root/autodl-tmp/qwen/models"

# 检查新目录的可用空间
echo ""
echo "==> 检查新存储位置的可用空间..."
df -h /root/autodl-tmp/

echo ""
echo "==> 清理完成！"
echo "新的模型存储位置: /root/autodl-tmp/qwen/models"
echo "请重新运行启动脚本来下载模型到新位置"
