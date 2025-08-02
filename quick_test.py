#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速测试Qwen服务器是否正常工作
"""

import requests
import json
import time

def quick_test():
    server_url = "http://localhost:6006"
    
    print("🚀 快速测试Qwen服务器")
    print("=" * 40)
    
    # 1. 健康检查
    print("1. 健康检查...")
    try:
        response = requests.get(f"{server_url}/health", timeout=5)
        if response.status_code == 200:
            print("✅ 服务器在线")
            data = response.json()
            print(f"   模型: {data.get('model', 'unknown')}")
            print(f"   设备: {data.get('device', 'unknown')}")
        else:
            print("❌ 服务器响应异常")
            return False
    except Exception as e:
        print(f"❌ 无法连接到服务器: {e}")
        print("请确保服务器已启动并监听端口6006")
        return False
    
    # 2. 代码生成测试
    print("\n2. 代码生成测试...")
    try:
        payload = {
            "prompt": "# 创建一个简单的Hello World函数\ndef hello():",
            "max_length": 100,
            "temperature": 0.7
        }
        
        print("   发送请求...")
        start_time = time.time()
        response = requests.post(
            f"{server_url}/generate",
            json=payload,
            timeout=30
        )
        end_time = time.time()
        
        if response.status_code == 200:
            result = response.json()
            generated = result.get("generated_text", "").strip()
            print("✅ 代码生成成功")
            print(f"   响应时间: {end_time - start_time:.2f}秒")
            print(f"   生成内容: {generated[:100]}...")
        else:
            print(f"❌ 代码生成失败: {response.status_code}")
            print(f"   错误信息: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ 代码生成测试失败: {e}")
        return False
    
    # 3. 性能测试
    print("\n3. 简单性能测试...")
    try:
        test_prompts = [
            "# 计算数组和\ndef sum_array(arr):",
            "# 反转字符串\ndef reverse_string(s):",
            "# 判断质数\ndef is_prime(n):"
        ]
        
        total_time = 0
        success_count = 0
        
        for i, prompt in enumerate(test_prompts, 1):
            print(f"   测试 {i}/3...", end="")
            start_time = time.time()
            
            response = requests.post(
                f"{server_url}/generate",
                json={"prompt": prompt, "max_length": 80},
                timeout=20
            )
            
            end_time = time.time()
            request_time = end_time - start_time
            total_time += request_time
            
            if response.status_code == 200:
                success_count += 1
                print(f" ✅ ({request_time:.1f}s)")
            else:
                print(f" ❌ ({request_time:.1f}s)")
        
        avg_time = total_time / len(test_prompts)
        print(f"   成功率: {success_count}/{len(test_prompts)}")
        print(f"   平均响应时间: {avg_time:.2f}秒")
        
    except Exception as e:
        print(f"❌ 性能测试失败: {e}")
    
    print("\n" + "=" * 40)
    print("🎉 测试完成！服务器工作正常")
    print(f"📝 API地址: {server_url}")
    print("🔗 可以配置lingma IDE使用此服务器")
    
    return True

if __name__ == "__main__":
    quick_test()
