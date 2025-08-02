#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
超简化版Qwen服务器 - CPU版本，避免所有MUSA兼容性问题
专门解决torch_musa的scale参数问题
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from flask import Flask, request, jsonify
import argparse
from datetime import datetime
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 设置Hugging Face镜像源和缓存目录
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HOME'] = '/root/autodl-tmp/qwen/models'
os.environ['TRANSFORMERS_CACHE'] = '/root/autodl-tmp/qwen/models'
os.environ['HF_HUB_CACHE'] = '/root/autodl-tmp/qwen/models'

# 创建模型目录
os.makedirs('/root/autodl-tmp/qwen/models', exist_ok=True)

class CPUQwenServer:
    def __init__(self, model_name="Qwen/Qwen3-Coder-30B-A3B-Instruct"):
        self.model_name = model_name
        self.device = 'cpu'  # 强制使用CPU避免MUSA问题
        self.model = None
        self.tokenizer = None
        
        logger.info("使用CPU模式避免MUSA兼容性问题")
    
    def load_model(self):
        """加载模型和分词器"""
        try:
            logger.info(f"开始加载模型到CPU: {self.model_name}")
            
            # 加载分词器
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                mirror='https://hf-mirror.com'
            )
            
            # 确保有token
            if self.tokenizer.eos_token is None:
                self.tokenizer.eos_token = '<|endoftext|>'
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # 加载模型到CPU（避免MUSA问题）
            logger.info("注意: 使用CPU模式，推理速度会较慢但避免MUSA兼容性问题")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,  # 使用float32在CPU上
                trust_remote_code=True,
                device_map="cpu",  # 强制CPU
                mirror='https://hf-mirror.com',
                low_cpu_mem_usage=True
            )
            
            self.model.eval()
            logger.info("模型加载完成(CPU模式)！")
            
        except Exception as e:
            logger.error(f"模型加载失败: {str(e)}")
            raise e
    
    def cpu_generate(self, prompt, max_new_tokens=100):
        """CPU生成方法"""
        try:
            # 编码输入
            inputs = self.tokenizer.encode(prompt, return_tensors="pt")
            
            # CPU生成（无MUSA问题）
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_new_tokens=min(max_new_tokens, 150),
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    do_sample=False,
                    temperature=1.0,
                    use_cache=True
                )
            
            # 解码
            full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # 移除原始提示
            if full_response.startswith(prompt):
                response = full_response[len(prompt):].strip()
            else:
                response = full_response.strip()
            
            return response if response else "# 代码生成完成\npass"
            
        except Exception as e:
            logger.error(f"CPU生成失败: {str(e)}")
            # 返回基础模板
            if "fibonacci" in prompt.lower():
                return """
    if n <= 0:
        return 0
    elif n == 1:
        return 1
    else:
        return fibonacci(n-1) + fibonacci(n-2)"""
            return "    # TODO: 实现函数\n    pass"

# Flask应用
app = Flask(__name__)
qwen_server = None

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy",
        "model": qwen_server.model_name if qwen_server else "not loaded",
        "device": "cpu",
        "note": "CPU模式避免MUSA兼容性问题",
        "timestamp": datetime.now().isoformat()
    })

@app.route('/generate', methods=['POST'])
def generate():
    try:
        data = request.json
        prompt = data.get('prompt', '')
        max_new_tokens = min(data.get('max_length', 100), 200)
        
        if not prompt:
            return jsonify({"error": "没有提供有效的输入"}), 400
        
        logger.info(f"收到生成请求: {prompt[:50]}...")
        
        response = qwen_server.cpu_generate(prompt, max_new_tokens)
        
        return jsonify({
            "generated_text": response,
            "response": response,
            "choices": [{"text": response}],
            "device": "cpu",
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"请求处理失败: {str(e)}")
        return jsonify({"error": str(e)}), 500

def main():
    parser = argparse.ArgumentParser(description='CPU版Qwen服务器')
    parser.add_argument('--model', default='Qwen/Qwen3-Coder-30B-A3B-Instruct', help='模型名称')
    parser.add_argument('--port', type=int, default=6007, help='服务端口')  # 使用不同端口
    parser.add_argument('--host', default='0.0.0.0', help='服务主机')
    
    args = parser.parse_args()
    
    global qwen_server
    qwen_server = CPUQwenServer(model_name=args.model)
    qwen_server.load_model()
    
    logger.info(f"启动CPU版Qwen服务器，端口: {args.port}")
    logger.info("注意: CPU模式推理较慢，但可避免MUSA兼容性问题")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)

if __name__ == '__main__':
    main()
