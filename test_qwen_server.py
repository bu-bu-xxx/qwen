#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen3-Coder 服务器测试脚本
"""

import requests
import json
import time

SERVER_URL = "http://localhost:6006"

def test_health():
    """测试健康检查接口"""
    print("==> 测试健康检查接口")
    try:
        response = requests.get(f"{SERVER_URL}/health", timeout=10)
        print(f"状态码: {response.status_code}")
        print(f"响应: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")
        return response.status_code == 200
    except Exception as e:
        print(f"健康检查失败: {e}")
        return False

def test_generate():
    """测试代码生成接口"""
    print("\n==> 测试代码生成接口")
    
    # 测试用例
    test_cases = [
        {
            "name": "Python函数生成",
            "prompt": "# 写一个Python函数，计算斐波那契数列的第n项\ndef fibonacci(n):",
            "max_length": 200
        },
        {
            "name": "代码解释",
            "prompt": "请解释这段Python代码的作用：\ndef binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1",
            "max_length": 300
        },
        {
            "name": "代码优化",
            "prompt": "请优化这段代码：\nfor i in range(len(my_list)):\n    if my_list[i] > 10:\n        result.append(my_list[i] * 2)",
            "max_length": 200
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n--- 测试用例 {i}: {test_case['name']} ---")
        try:
            payload = {
                "prompt": test_case["prompt"],
                "max_length": test_case.get("max_length", 200),
                "temperature": 0.7,
                "top_p": 0.8
            }
            
            print(f"发送请求: {test_case['prompt'][:50]}...")
            start_time = time.time()
            
            response = requests.post(
                f"{SERVER_URL}/generate",
                json=payload,
                timeout=60
            )
            
            end_time = time.time()
            
            print(f"状态码: {response.status_code}")
            print(f"响应时间: {end_time - start_time:.2f}秒")
            
            if response.status_code == 200:
                result = response.json()
                generated_text = result.get("generated_text", "")
                print(f"生成结果:\n{generated_text}")
            else:
                print(f"错误响应: {response.text}")
                
        except Exception as e:
            print(f"测试失败: {e}")

def test_chat_completions():
    """测试OpenAI兼容接口"""
    print("\n==> 测试OpenAI兼容接口")
    
    try:
        payload = {
            "model": "qwen3-coder",
            "messages": [
                {
                    "role": "system",
                    "content": "你是一个专业的代码助手，擅长Python编程。"
                },
                {
                    "role": "user",
                    "content": "写一个Python类来实现栈数据结构"
                }
            ],
            "max_tokens": 500,
            "temperature": 0.7,
            "top_p": 0.8
        }
        
        print("发送聊天请求...")
        start_time = time.time()
        
        response = requests.post(
            f"{SERVER_URL}/chat/completions",
            json=payload,
            timeout=60
        )
        
        end_time = time.time()
        
        print(f"状态码: {response.status_code}")
        print(f"响应时间: {end_time - start_time:.2f}秒")
        
        if response.status_code == 200:
            result = response.json()
            print(f"响应: {json.dumps(result, indent=2, ensure_ascii=False)}")
        else:
            print(f"错误响应: {response.text}")
            
    except Exception as e:
        print(f"测试失败: {e}")

def test_lingma_compatibility():
    """测试lingma IDE兼容性"""
    print("\n==> 测试lingma IDE兼容性")
    
    # 模拟lingma IDE可能发送的请求格式
    test_requests = [
        {
            "name": "简单prompt格式",
            "data": {
                "prompt": "# 创建一个简单的HTTP服务器\nimport http.server\n",
                "max_length": 300
            }
        },
        {
            "name": "messages格式",
            "data": {
                "messages": [
                    {
                        "role": "user",
                        "content": "写一个快速排序算法的Python实现"
                    }
                ],
                "max_length": 400
            }
        }
    ]
    
    for test_req in test_requests:
        print(f"\n--- 测试 {test_req['name']} ---")
        try:
            response = requests.post(
                f"{SERVER_URL}/generate",
                json=test_req["data"],
                timeout=60
            )
            
            print(f"状态码: {response.status_code}")
            if response.status_code == 200:
                result = response.json()
                print(f"生成成功，长度: {len(result.get('generated_text', ''))}")
                print(f"部分结果: {result.get('generated_text', '')[:200]}...")
            else:
                print(f"错误: {response.text}")
                
        except Exception as e:
            print(f"测试失败: {e}")

def main():
    print("Qwen3-Coder 服务器测试")
    print("=" * 50)
    
    # 等待服务器启动
    print("等待服务器启动...")
    for i in range(10):
        if test_health():
            print("服务器已就绪!")
            break
        print(f"等待中... ({i+1}/10)")
        time.sleep(5)
    else:
        print("服务器启动超时或失败")
        return
    
    # 运行测试
    test_generate()
    test_chat_completions()
    test_lingma_compatibility()
    
    print("\n" + "=" * 50)
    print("测试完成!")

if __name__ == "__main__":
    main()
