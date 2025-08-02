# Qwen3-Coder-30B-A3B-Instruct 模型部署指南

## 环境要求

- Ubuntu 容器环境
- 2张 MTT S4000 (48GB) GPU
- 已配置 PyTorch + torch_musa 环境
- Python 3.8+

## 部署步骤

### 1. 安装Python依赖

在你的容器中运行：

```bash
# 进入项目目录
cd /path/to/qwen

# 安装依赖（跳过已安装的torch和torch_musa）
pip install transformers>=4.37.0 tokenizers>=0.15.0 accelerate>=0.25.0
pip install flask>=2.3.0 flask-cors>=4.0.0 requests>=2.28.0
pip install numpy>=1.24.0 tqdm>=4.65.0

# 或者使用requirements.txt（需要注释掉已安装的包）
pip install -r requirements.txt
```

### 2. 设置环境变量

```bash
# 设置Hugging Face镜像源
export HF_ENDPOINT=https://hf-mirror.com

# 设置GPU设备
export CUDA_VISIBLE_DEVICES=0,1

# 设置MUSA内存分配（可选，用于优化内存使用）
export PYTORCH_MUSA_ALLOC_CONF=max_split_size_mb:128
```

### 3. 启动服务器

#### 方法1: 使用启动脚本（推荐）

```bash
# 给脚本执行权限
chmod +x start_qwen_server.sh

# 启动服务器
./start_qwen_server.sh
```

#### 方法2: 直接运行Python脚本

```bash
python3 deploy_qwen_server.py \
    --model "Qwen/Qwen3-Coder-30B-A3B-Instruct" \
    --port 6006 \
    --host 0.0.0.0
```

### 4. 验证部署

服务器启动后，你应该看到类似以下的输出：

```
INFO:__main__:检测到设备: musa
INFO:__main__:MUSA 设备数量: 2
INFO:__main__:MUSA 设备 0: MTT S4000
INFO:__main__:MUSA 设备 1: MTT S4000
INFO:__main__:开始加载模型: Qwen/Qwen3-Coder-30B-A3B-Instruct
INFO:__main__:正在加载分词器...
INFO:__main__:正在加载模型...
INFO:__main__:检测到多张MUSA卡，启用模型并行
INFO:__main__:模型加载完成！
INFO:__main__:启动Qwen服务器，端口: 6006
 * Running on all addresses (0.0.0.0)
 * Running on http://127.0.0.1:6006
 * Running on http://[容器IP]:6006
```

## 测试方法

### 1. 运行测试脚本

在另一个终端窗口中运行：

```bash
python3 test_qwen_server.py
```

### 2. 手动测试API

#### 健康检查
```bash
curl -X GET http://localhost:6006/health
```

#### 代码生成测试
```bash
curl -X POST http://localhost:6006/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "# 写一个Python函数计算阶乘\ndef factorial(n):",
    "max_length": 200,
    "temperature": 0.7
  }'
```

#### OpenAI兼容接口测试
```bash
curl -X POST http://localhost:6006/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-coder",
    "messages": [
      {"role": "user", "content": "写一个冒泡排序算法"}
    ],
    "max_tokens": 300
  }'
```

## 配置lingma IDE

### 1. 在VS Code中安装lingma IDE插件

在VS Code扩展商店搜索并安装"lingma IDE"插件。


### 2. 配置lingma IDE设置

打开VS Code设置，搜索"lingma"，然后配置：

```json
{
  "lingma.apiUrl": "http://localhost:6006",
  "lingma.apiKey": "dummy_key",  // 我们的服务器不需要认证
  "lingma.model": "qwen3-coder",
  "lingma.maxTokens": 2048,
  "lingma.temperature": 0.7
}
```

### 3. 使用lingma IDE

- 在代码编辑器中写注释或部分代码
- 使用快捷键触发代码补全（通常是Tab或Ctrl+Space）
- lingma IDE会调用你的本地Qwen服务器生成代码建议

## 性能优化建议

### 1. 内存优化

如果遇到显存不足，可以尝试：

```python
# 在deploy_qwen_server.py中修改模型加载参数
self.model = AutoModelForCausalLM.from_pretrained(
    self.model_name,
    torch_dtype=torch.bfloat16,  # 使用bfloat16而不是float16
    load_in_8bit=True,          # 启用8bit量化
    device_map="auto",
    mirror='https://hf-mirror.com'
)
```

### 2. 推理优化

```python
# 启用编译优化（如果支持）
self.model = torch.compile(self.model)
```

### 3. 并发优化

如果需要处理多个并发请求，可以考虑：
- 使用Gunicorn替代Flask开发服务器
- 实现请求队列和批处理

## 故障排除

### 1. 模型下载失败

```bash
# 检查网络连接和镜像源
ping hf-mirror.com

# 手动下载模型
git lfs install
git clone https://hf-mirror.com/Qwen/Qwen3-Coder-30B-A3B-Instruct
```

### 2. MUSA设备未识别

```bash
# 检查MUSA环境
python3 -c "import torch_musa; print(torch.musa.is_available())"

# 检查设备
python3 -c "import torch_musa; print([torch.musa.get_device_name(i) for i in range(torch.musa.device_count())])"
```

### 3. 内存不足

- 减少max_length参数
- 使用更小的batch_size
- 启用8bit量化

### 4. 端口被占用

```bash
# 检查端口占用
netstat -tulpn | grep 6006

# 杀死占用进程
sudo kill -9 <PID>

# 或者使用其他端口
python3 deploy_qwen_server.py --port 6007
```

## 日志和监控

服务器日志会输出到：
- 控制台（实时查看）
- `qwen_server.log`文件（使用启动脚本时）

监控GPU使用情况：
```bash
# 如果有nvidia-smi的MUSA等价工具
watch -n 1 musa-smi

# 或者使用Python监控
python3 -c "
import torch_musa
while True:
    print(f'GPU 0: {torch.musa.memory_allocated(0)/1e9:.2f}GB')
    print(f'GPU 1: {torch.musa.memory_allocated(1)/1e9:.2f}GB')
    time.sleep(5)
"
```

## API文档

### 接口列表

1. `GET /health` - 健康检查
2. `POST /generate` - 代码生成（lingma兼容）
3. `POST /chat/completions` - OpenAI兼容接口

### 请求格式

详见test_qwen_server.py中的示例请求格式。

## 安全注意事项

- 当前配置为开发环境，生产环境需要添加：
  - API认证
  - 请求限流
  - HTTPS支持
  - 输入验证和过滤
