"""
配置管理模块
Handles configuration loading and validation
"""
import os
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv
from loguru import logger
from pydantic import BaseModel, Field


class ServerConfig(BaseModel):
    """服务器配置"""
    host: str = "0.0.0.0"
    port: int = 8765
    websocket_path: str = "/ws"


class AudioConfig(BaseModel):
    """音频配置"""
    sample_rate: int = 16000
    channels: int = 1
    chunk_size: int = 480
    format: str = "int16"


class VADConfig(BaseModel):
    """VAD 配置"""
    threshold: float = 0.5
    min_speech_duration_ms: int = 250
    max_speech_duration_s: int = 30
    min_silence_duration_ms: int = 500
    speech_pad_ms: int = 300


class STTConfig(BaseModel):
    """STT 配置"""
    model: str = "iic/SenseVoiceSmall"
    language: str = "auto"
    use_itn: bool = True
    batch_size: int = 1


class LLMConfig(BaseModel):
    """LLM 配置"""
    model: str = "qwen2.5-instruct"
    api_base: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    api_key: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 1024
    system_prompt: str = "你是一个专业的智能客服助手。"


class RAGConfig(BaseModel):
    """RAG 配置"""
    enabled: bool = True
    vector_db_path: str = "./data/vector_db"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    top_k: int = 3
    score_threshold: float = 0.7


class TTSConfig(BaseModel):
    """TTS 配置"""
    model: str = "CosyVoice-300M"
    voice: str = "中文女"
    speed: float = 1.0
    streaming: bool = True


class LoggingConfig(BaseModel):
    """日志配置"""
    level: str = "INFO"
    format: str = "{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}"
    file: str = "./logs/app.log"
    rotation: str = "10 MB"


class AppConfig(BaseModel):
    """应用程序总配置"""
    server: ServerConfig = Field(default_factory=ServerConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    stt: STTConfig = Field(default_factory=STTConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def load_config(config_path: Optional[str] = None) -> AppConfig:
    """
    加载配置文件
    
    Args:
        config_path: 配置文件路径，默认为项目根目录的 config.yaml
        
    Returns:
        AppConfig 实例
    """
    # 加载环境变量
    load_dotenv()
    
    # 确定配置文件路径
    if config_path is None:
        config_path = os.getenv("CONFIG_PATH", "config.yaml")
    
    config_file = Path(config_path)
    
    if config_file.exists():
        logger.info(f"Loading configuration from {config_file}")
        with open(config_file, "r", encoding="utf-8") as f:
            config_data = yaml.safe_load(f)
        config = AppConfig(**config_data)
    else:
        logger.warning(f"Configuration file {config_file} not found, using defaults")
        config = AppConfig()
    
    # 从环境变量覆盖 API Key
    if os.getenv("DASHSCOPE_API_KEY"):
        config.llm.api_key = os.getenv("DASHSCOPE_API_KEY")
    
    return config


# 全局配置实例
_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """获取全局配置实例"""
    global _config
    if _config is None:
        _config = load_config()
    return _config


def set_config(config: AppConfig) -> None:
    """设置全局配置实例"""
    global _config
    _config = config
