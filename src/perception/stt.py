"""
语音识别 (STT) 模块
Uses SenseVoice for speech-to-text conversion
"""
import asyncio
from dataclasses import dataclass
from typing import Optional

import numpy as np
from loguru import logger


@dataclass
class STTResult:
    """STT 识别结果"""
    text: str
    language: str = "zh"
    confidence: float = 1.0
    duration: float = 0.0
    timestamps: Optional[list] = None


class SenseVoiceSTT:
    """
    SenseVoice 语音识别
    
    支持多语言语音识别，包括中文、英文等
    """
    
    def __init__(
        self,
        model: str = "iic/SenseVoiceSmall",
        language: str = "auto",
        use_itn: bool = True,
        device: str = "cpu"
    ):
        """
        初始化 SenseVoice STT
        
        Args:
            model: 模型名称或路径
            language: 语言设置 ("auto" 表示自动检测)
            use_itn: 是否使用逆文本规范化
            device: 计算设备 ("cpu" 或 "cuda")
        """
        self.model_name = model
        self.language = language
        self.use_itn = use_itn
        self.device = device
        
        self._model = None
        self._sample_rate = 16000
    
    def load_model(self) -> None:
        """加载 SenseVoice 模型"""
        logger.info(f"Loading SenseVoice model: {self.model_name}")
        try:
            from funasr import AutoModel
            
            self._model = AutoModel(
                model=self.model_name,
                vad_model="fsmn-vad",
                vad_kwargs={"max_single_segment_time": 30000},
                device=self.device
            )
            logger.info("SenseVoice model loaded successfully")
        except ImportError:
            logger.warning("FunASR not available, using mock STT")
            self._model = None
        except Exception as e:
            logger.error(f"Failed to load SenseVoice model: {e}")
            self._model = None
    
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> STTResult:
        """
        转录音频
        
        Args:
            audio: 音频数据 (float32, -1 to 1)
            sample_rate: 采样率
            
        Returns:
            STT 识别结果
        """
        if self._model is None:
            logger.warning("STT model not loaded, returning empty result")
            return STTResult(text="", confidence=0.0)
        
        try:
            # 确保音频格式正确
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            
            # 如果是归一化的音频，转换为 16-bit 范围
            if audio.max() <= 1.0 and audio.min() >= -1.0:
                audio = audio * 32768
            
            # 调用模型
            result = self._model.generate(
                input=audio,
                cache={},
                language=self.language if self.language != "auto" else None,
                use_itn=self.use_itn
            )
            
            if result and len(result) > 0:
                text = result[0].get("text", "")
                return STTResult(
                    text=text,
                    language=self.language,
                    confidence=1.0,
                    duration=len(audio) / sample_rate
                )
            
            return STTResult(text="", confidence=0.0)
            
        except Exception as e:
            logger.error(f"STT transcription error: {e}")
            return STTResult(text="", confidence=0.0)
    
    async def transcribe_async(self, audio: np.ndarray, sample_rate: int = 16000) -> STTResult:
        """异步转录音频"""
        return await asyncio.to_thread(self.transcribe, audio, sample_rate)
    
    def transcribe_streaming(self, audio_stream) -> STTResult:
        """
        流式转录（收集完整音频后处理）
        
        对于 SenseVoice，目前使用非流式方式处理
        """
        # 收集所有音频
        audio_chunks = []
        for chunk in audio_stream:
            audio_chunks.append(chunk)
        
        if not audio_chunks:
            return STTResult(text="", confidence=0.0)
        
        # 合并音频
        full_audio = np.concatenate(audio_chunks)
        
        return self.transcribe(full_audio)


class MockSTT:
    """
    模拟 STT（用于测试）
    """
    
    def __init__(self):
        self._responses = [
            "你好，请问有什么可以帮助您的？",
            "好的，我来帮您查询一下。",
            "请稍等，正在处理中。",
        ]
        self._index = 0
    
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> STTResult:
        """模拟转录"""
        # 简单的能量检测，判断是否有有效语音
        energy = np.sqrt(np.mean(audio ** 2))
        
        if energy > 0.01:  # 有语音
            text = f"[模拟输入] 用户说了一些话"
            return STTResult(text=text, confidence=0.8)
        
        return STTResult(text="", confidence=0.0)
    
    async def transcribe_async(self, audio: np.ndarray, sample_rate: int = 16000) -> STTResult:
        """异步模拟转录"""
        return self.transcribe(audio, sample_rate)
