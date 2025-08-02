#!/bin/bash

# 磁盘空间检查脚本

echo "==> 系统磁盘空间检查"
echo "需要空间: 约 80GB (Qwen3-Coder-30B模型)"
echo ""

echo "==> 各分区磁盘使用情况:"
df -h

echo ""
echo "==> 重要目录空间检查:"

# 检查根目录
echo "根目录 (/) 可用空间:"
df -h / | tail -1 | awk '{print "  可用: " $4 " (使用率: " $5 ")"}'

# 检查autodl-tmp目录
if [ -d "/root/autodl-tmp" ]; then
    echo "/root/autodl-tmp 可用空间:"
    df -h /root/autodl-tmp | tail -1 | awk '{print "  可用: " $4 " (使用率: " $5 ")"}'
else
    echo "/root/autodl-tmp 目录不存在"
fi

# 检查现有缓存目录大小
echo ""
echo "==> 现有缓存目录大小:"
if [ -d "/root/.cache/huggingface" ]; then
    echo "Hugging Face缓存:"
    du -sh /root/.cache/huggingface/ 2>/dev/null || echo "  无法计算大小"
    
    if [ -d "/root/.cache/huggingface/hub" ]; then
        echo "具体模型缓存:"
        ls -la /root/.cache/huggingface/hub/ | grep "models--" | while read line; do
            model_dir=$(echo $line | awk '{print $9}')
            if [ -d "/root/.cache/huggingface/hub/$model_dir" ]; then
                size=$(du -sh "/root/.cache/huggingface/hub/$model_dir" 2>/dev/null | awk '{print $1}')
                echo "  $model_dir: $size"
            fi
        done
    fi
else
    echo "Hugging Face缓存目录不存在"
fi

echo ""
echo "==> 推荐操作:"
root_avail=$(df /root | tail -1 | awk '{print $4}')
autodl_avail=$(df /root/autodl-tmp 2>/dev/null | tail -1 | awk '{print $4}' || echo "0")

if [ "$autodl_avail" -gt 83886080 ]; then  # 80GB in KB
    echo "✓ /root/autodl-tmp 有足够空间存储模型"
    echo "  建议使用 /root/autodl-tmp/qwen/models 作为模型存储位置"
elif [ "$root_avail" -gt 83886080 ]; then
    echo "✓ 根目录有足够空间"
    echo "  可以使用默认缓存位置"
else
    echo "⚠️  警告: 所有位置空间都不足80GB"
    echo "  建议:"
    echo "  1. 清理不必要的文件"
    echo "  2. 使用更小的模型 (如Qwen3-Coder-7B)"
    echo "  3. 挂载额外的存储空间"
fi

echo ""
echo "==> 清理建议:"
echo "如需清理现有缓存: bash clean_cache.sh"
