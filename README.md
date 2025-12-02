# 企业级 Audio-to-Audio 智能客服系统

基于 Pipecat 框架构建的企业级语音交互智能客服系统，支持实时语音输入、智能对话和语音输出。

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        客户端 (Web/App)                          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      输入层 (Input Layer)                        │
│                  WebSocket / WebRTC 音频流传输                    │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     感知层 (Perception Layer)                    │
│            Silero VAD (语音检测) + SenseVoice (语音识别)          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     认知层 (Cognition Layer)                     │
│              Qwen2.5-Instruct (LLM) + 向量数据库 (RAG)           │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     表达层 (Expression Layer)                    │
│                    CosyVoice (流式语音合成)                       │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                        客户端 (Web/App)                          │
│                         播放响应语音                              │
└─────────────────────────────────────────────────────────────────┘
```

## ✨ 功能特性

- **实时语音交互**: 支持 WebSocket 和 WebRTC 协议的实时音频流传输
- **智能语音检测**: 使用 Silero VAD 实现精准的语音活动检测
- **多语言语音识别**: 集成 SenseVoice 支持中英文等多语言识别
- **智能对话**: 基于 Qwen2.5-Instruct 大语言模型的智能问答
- **知识增强**: RAG 系统支持企业知识库检索增强
- **流式语音合成**: CosyVoice 流式 TTS 实现低延迟语音输出
- **可配置架构**: 灵活的 YAML 配置支持各种部署场景

## 📁 项目结构

```
.
├── src/
│   ├── __init__.py
│   ├── main.py              # 主入口
│   ├── pipeline.py          # 核心管道集成
│   ├── config/              # 配置管理
│   │   └── __init__.py
│   ├── input/               # 输入层
│   │   ├── __init__.py
│   │   ├── websocket_transport.py
│   │   └── audio_processor.py
│   ├── perception/          # 感知层
│   │   ├── __init__.py
│   │   ├── vad.py          # Silero VAD
│   │   └── stt.py          # SenseVoice STT
│   ├── cognition/           # 认知层
│   │   ├── __init__.py
│   │   ├── llm.py          # Qwen LLM
│   │   └── rag.py          # RAG 引擎
│   ├── expression/          # 表达层
│   │   ├── __init__.py
│   │   └── tts.py          # CosyVoice TTS
│   └── utils/               # 工具模块
│       ├── __init__.py
│       └── logging.py
├── tests/                   # 测试
│   ├── __init__.py
│   └── test_components.py
├── web/                     # Web 客户端
│   └── index.html
├── config.yaml              # 配置文件
├── requirements.txt         # 依赖
├── pyproject.toml          # 项目配置
├── .env.example            # 环境变量示例
└── README.md
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 克隆项目
git clone <repository-url>
cd chat

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置

复制环境变量示例文件并配置：

```bash
cp .env.example .env
```

编辑 `.env` 文件，填入您的 API 密钥：

```bash
DASHSCOPE_API_KEY=your_dashscope_api_key_here
```

### 3. 启动服务

```bash
# 使用默认配置启动
python -m src.main

# 或指定配置文件
python -m src.main -c config.yaml

# 指定端口
python -m src.main -p 8080

# 启用详细日志
python -m src.main -v
```

### 4. 访问客户端

打开浏览器访问 `web/index.html`，或使用 HTTP 服务器：

```bash
cd web
python -m http.server 8000
# 访问 http://localhost:8000
```

## ⚙️ 配置说明

`config.yaml` 配置文件说明：

```yaml
# 服务器配置
server:
  host: "0.0.0.0"
  port: 8765

# 音频配置
audio:
  sample_rate: 16000
  channels: 1
  chunk_size: 480

# VAD 配置
vad:
  threshold: 0.5
  min_speech_duration_ms: 250
  min_silence_duration_ms: 500

# STT 配置
stt:
  model: "iic/SenseVoiceSmall"
  language: "auto"

# LLM 配置
llm:
  model: "qwen2.5-instruct"
  api_base: "https://dashscope.aliyuncs.com/compatible-mode/v1"
  temperature: 0.7
  max_tokens: 1024
  system_prompt: |
    你是一个专业的智能客服助手。

# RAG 配置
rag:
  enabled: true
  vector_db_path: "./data/vector_db"
  embedding_model: "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
  top_k: 3

# TTS 配置
tts:
  model: "CosyVoice-300M"
  voice: "中文女"
  speed: 1.0
  streaming: true
```

## 📚 知识库管理

### 添加知识库

支持两种格式的知识库文件：

**TXT 格式** (每行一个文档):
```text
如何重置密码：点击设置 -> 账户安全 -> 重置密码
订单查询：登录后在"我的订单"中查看
退款流程：订单详情页点击"申请退款"
```

**JSON 格式**:
```json
[
  {
    "id": "faq_001",
    "content": "如何重置密码：点击设置 -> 账户安全 -> 重置密码",
    "metadata": {"category": "账户"}
  },
  {
    "id": "faq_002",
    "content": "订单查询：登录后在"我的订单"中查看",
    "metadata": {"category": "订单"}
  }
]
```

启动时加载知识库：

```bash
python -m src.main -k knowledge_base.txt
```

## 🧪 测试

运行测试：

```bash
# 安装测试依赖
pip install pytest pytest-asyncio

# 运行所有测试
pytest tests/ -v

# 运行特定测试
pytest tests/test_components.py::TestVAD -v
```

## 🔧 开发说明

### 组件扩展

每个层的组件都可以独立扩展或替换：

```python
# 自定义 STT
from src.perception.stt import SenseVoiceSTT

class CustomSTT(SenseVoiceSTT):
    def transcribe(self, audio, sample_rate=16000):
        # 自定义实现
        pass
```

### API 接口

WebSocket 消息格式：

**客户端 -> 服务器**:
- 二进制数据: 音频帧 (PCM int16, 16kHz)
- JSON: `{"type": "config", "sample_rate": 16000}`

**服务器 -> 客户端**:
- 二进制数据: TTS 音频输出
- JSON:
  - `{"type": "transcription", "text": "用户说的话"}`
  - `{"type": "response_chunk", "text": "响应片段"}`
  - `{"type": "response_complete", "text": "完整响应"}`
  - `{"type": "audio_complete"}`
  - `{"type": "error", "message": "错误信息"}`

## 📋 依赖说明

主要依赖：

| 组件 | 库 | 用途 |
|------|-----|------|
| WebSocket | websockets | 实时通信 |
| VAD | silero-vad, torch | 语音检测 |
| STT | funasr | SenseVoice 语音识别 |
| LLM | openai, dashscope | Qwen 大语言模型 |
| RAG | chromadb, sentence-transformers | 向量检索 |
| TTS | cosyvoice | 语音合成 |

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

MIT License