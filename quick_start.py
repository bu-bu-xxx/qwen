#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速启动Qwen3-Coder服务器的简化版本
适用于快速测试和开发
"""

import os
import sys

def main():
    print("==> Qwen3-Coder 快速启动")
    
    # 设置环境变量
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    print("设置镜像源: https://hf-mirror.com")
    
    # 检查依赖
    try:
        import torch
        import torch_musa
        print(f"✓ PyTorch版本: {torch.__version__}")
        print(f"✓ MUSA可用: {torch.musa.is_available()}")
        print(f"✓ MUSA设备数量: {torch.musa.device_count()}")
    except ImportError as e:
        print(f"✗ 缺少依赖: {e}")
        sys.exit(1)
    
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from flask import Flask
        print("✓ transformers和flask已安装")
    except ImportError as e:
        print(f"✗ 缺少依赖: {e}")
        print("请运行: pip install transformers flask requests")
        sys.exit(1)
    
    # 启动服务器
    print("\n==> 启动服务器...")
    os.system("python3 deploy_qwen_server.py --port 6006")

if __name__ == "__main__":
    main()
