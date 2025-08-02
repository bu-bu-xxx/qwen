#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen3-Coder-30B-A3B-Instruct 模型部署服务器
适配摩尔线程 MTT S4000 GPU 环境
"""

import os
import torch
import torch_musa
from transformers import AutoTokenizer, AutoModelForCausalLM
from flask import Flask, request, jsonify
import json
import argparse
from datetime import datetime
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 设置Hugging Face镜像源
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

class QwenServer:
    def __init__(self, model_name="Qwen/Qwen3-Coder-30B-A3B-Instruct", port=6006):
        self.model_name = model_name
        self.port = port
        self.device = 'musa' if torch.musa.is_available() else 'cpu'
        self.model = None
        self.tokenizer = None
        
        logger.info(f"检测到设备: {self.device}")
        if self.device == 'musa':
            logger.info(f"MUSA 设备数量: {torch.musa.device_count()}")
            for i in range(torch.musa.device_count()):
                logger.info(f"MUSA 设备 {i}: {torch.musa.get_device_name(i)}")
    
    def load_model(self):
        """加载模型和分词器"""
        try:
            logger.info(f"开始加载模型: {self.model_name}")
            logger.info("正在加载分词器...")
            
            # 加载分词器
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                mirror='https://hf-mirror.com'
            )
            
            logger.info("正在加载模型...")
            # 加载模型，使用半精度以节省显存
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16,
                trust_remote_code=True,
                device_map="auto",  # 自动分配到可用的MUSA设备
                mirror='https://hf-mirror.com'
            )
            
            # 注释掉DataParallel，使用device_map="auto"已经可以自动利用多卡
            # if self.device == 'musa' and torch.musa.device_count() > 1:
            #     logger.info("检测到多张MUSA卡，启用模型并行")
            #     self.model = torch.nn.DataParallel(self.model)
            
            self.model.eval()
            logger.info("模型加载完成！")
            
        except Exception as e:
            logger.error(f"模型加载失败: {str(e)}")
            raise e
    
    def generate_response(self, prompt, max_length=2048, temperature=0.7, top_p=0.8):
        """生成响应"""
        try:
            # 编码输入，添加attention_mask
            encoded = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
            inputs = encoded['input_ids']
            attention_mask = encoded.get('attention_mask', None)
            
            # 如果使用MUSA，将输入移到设备上
            if self.device == 'musa':
                inputs = inputs.to('musa')
                if attention_mask is not None:
                    attention_mask = attention_mask.to('musa')
            
            # 获取实际的模型对象（处理DataParallel包装）
            model_to_use = self.model
            if hasattr(self.model, 'module'):
                model_to_use = self.model.module
            
            # 为MUSA环境设置生成参数
            generate_kwargs = {
                'max_length': max_length,
                'temperature': temperature,
                'top_p': top_p,
                'do_sample': True,
                'pad_token_id': self.tokenizer.eos_token_id,
                'eos_token_id': self.tokenizer.eos_token_id,
                'use_cache': True,
            }
            
            # 添加attention_mask（如果可用）
            if attention_mask is not None:
                generate_kwargs['attention_mask'] = attention_mask
            
            # 对于MUSA环境，使用更保守的生成参数
            if self.device == 'musa':
                generate_kwargs.update({
                    'num_beams': 1,  # 使用贪婪搜索避免MUSA兼容性问题
                    'do_sample': False,  # 暂时禁用采样
                    'early_stopping': True,
                })
            
            # 生成响应
            with torch.no_grad():
                outputs = model_to_use.generate(
                    inputs,
                    **generate_kwargs
                )
            
            # 解码输出
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # 移除原始提示，只返回生成的部分
            if response.startswith(prompt):
                response = response[len(prompt):].strip()
            
            return response
            
        except Exception as e:
            logger.error(f"生成响应时出错: {str(e)}")
            return f"生成响应时出错: {str(e)}"

# 创建Flask应用
app = Flask(__name__)
qwen_server = None

@app.route('/health', methods=['GET'])
def health_check():
    """健康检查接口"""
    return jsonify({
        "status": "healthy",
        "model": qwen_server.model_name if qwen_server else "not loaded",
        "device": qwen_server.device if qwen_server else "unknown",
        "timestamp": datetime.now().isoformat()
    })

@app.route('/generate', methods=['POST'])
def generate():
    """代码生成接口 - 兼容lingma IDE"""
    try:
        data = request.json
        
        # 兼容不同的请求格式
        if 'prompt' in data:
            prompt = data['prompt']
        elif 'messages' in data:
            # 如果是chat格式，转换为prompt
            messages = data['messages']
            if isinstance(messages, list) and len(messages) > 0:
                prompt = messages[-1].get('content', '')
            else:
                prompt = str(messages)
        else:
            prompt = data.get('input', data.get('text', ''))
        
        if not prompt:
            return jsonify({"error": "没有提供有效的输入"}), 400
        
        # 获取生成参数
        max_length = data.get('max_length', 2048)
        temperature = data.get('temperature', 0.7)
        top_p = data.get('top_p', 0.8)
        
        logger.info(f"收到生成请求: {prompt[:100]}...")
        
        # 生成响应
        response = qwen_server.generate_response(
            prompt=prompt,
            max_length=max_length,
            temperature=temperature,
            top_p=top_p
        )
        
        # 返回兼容格式的响应
        return jsonify({
            "generated_text": response,
            "response": response,
            "output": response,
            "choices": [{"text": response}],  # 兼容OpenAI格式
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"生成请求处理失败: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/chat/completions', methods=['POST'])
def chat_completions():
    """兼容OpenAI API格式的接口"""
    try:
        data = request.json
        messages = data.get('messages', [])
        
        # 构造prompt
        prompt = ""
        for message in messages:
            role = message.get('role', 'user')
            content = message.get('content', '')
            if role == 'system':
                prompt += f"System: {content}\n"
            elif role == 'user':
                prompt += f"User: {content}\n"
            elif role == 'assistant':
                prompt += f"Assistant: {content}\n"
        
        prompt += "Assistant: "
        
        # 生成响应
        response = qwen_server.generate_response(
            prompt=prompt,
            max_length=data.get('max_tokens', 2048),
            temperature=data.get('temperature', 0.7),
            top_p=data.get('top_p', 0.8)
        )
        
        # 返回OpenAI格式响应
        return jsonify({
            "id": f"chatcmpl-{datetime.now().timestamp()}",
            "object": "chat.completion",
            "created": int(datetime.now().timestamp()),
            "model": qwen_server.model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": response
                    },
                    "finish_reason": "stop"
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt.split()),
                "completion_tokens": len(response.split()),
                "total_tokens": len(prompt.split()) + len(response.split())
            }
        })
        
    except Exception as e:
        logger.error(f"Chat completions请求处理失败: {str(e)}")
        return jsonify({"error": str(e)}), 500

def main():
    parser = argparse.ArgumentParser(description='Qwen3-Coder服务器')
    parser.add_argument('--model', default='Qwen/Qwen3-Coder-30B-A3B-Instruct', help='模型名称')
    parser.add_argument('--port', type=int, default=6006, help='服务端口')
    parser.add_argument('--host', default='0.0.0.0', help='服务主机')
    
    args = parser.parse_args()
    
    global qwen_server
    qwen_server = QwenServer(model_name=args.model, port=args.port)
    
    # 加载模型
    qwen_server.load_model()
    
    # 启动服务器
    logger.info(f"启动Qwen服务器，端口: {args.port}")
    
    # 抑制Flask开发服务器警告
    werkzeug_log = logging.getLogger('werkzeug')
    werkzeug_log.setLevel(logging.ERROR)
    
    app.run(host=args.host, port=args.port, debug=False, threaded=True)

if __name__ == '__main__':
    main()
