"""
语音活动检测 (VAD) 模块
Uses Silero VAD for voice activity detection
"""
import asyncio
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from loguru import logger

try:
    import torch
except ImportError:
    torch = None


@dataclass
class VADResult:
    """VAD 检测结果"""
    is_speech: bool
    confidence: float
    audio_chunk: np.ndarray
    start_time: float = 0.0
    end_time: float = 0.0


class SileroVAD:
    """
    Silero VAD 语音活动检测器
    
    用于检测音频流中的语音活动，支持流式处理
    """
    
    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 500,
        speech_pad_ms: int = 300,
        sample_rate: int = 16000
    ):
        """
        初始化 Silero VAD
        
        Args:
            threshold: 语音检测阈值 (0-1)
            min_speech_duration_ms: 最小语音持续时间（毫秒）
            min_silence_duration_ms: 最小静音持续时间（毫秒）
            speech_pad_ms: 语音填充时间（毫秒）
            sample_rate: 采样率
        """
        self.threshold = threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms
        self.speech_pad_ms = speech_pad_ms
        self.sample_rate = sample_rate
        
        self._model = None
        self._is_speaking = False
        self._speech_buffer = []
        self._silence_samples = 0
        self._speech_samples = 0
        
        self._on_speech_start: Optional[Callable] = None
        self._on_speech_end: Optional[Callable] = None
        self._on_speech_chunk: Optional[Callable] = None
        
        self._torch_available = torch is not None
    
    def load_model(self) -> None:
        """加载 Silero VAD 模型"""
        if not self._torch_available:
            logger.warning("torch not available, using energy-based VAD")
            return
            
        logger.info("Loading Silero VAD model...")
        try:
            self._model, utils = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model='silero_vad',
                force_reload=False,
                onnx=False
            )
            self._model.eval()
            logger.info("Silero VAD model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Silero VAD model: {e}")
            # 使用简单的能量检测作为后备
            logger.warning("Using energy-based VAD as fallback")
            self._model = None
    
    def on_speech_start(self, callback: Callable[[], None]) -> None:
        """设置语音开始回调"""
        self._on_speech_start = callback
    
    def on_speech_end(self, callback: Callable[[np.ndarray], None]) -> None:
        """设置语音结束回调"""
        self._on_speech_end = callback
    
    def on_speech_chunk(self, callback: Callable[[np.ndarray], None]) -> None:
        """设置语音块回调"""
        self._on_speech_chunk = callback
    
    def process(self, audio_chunk: np.ndarray) -> VADResult:
        """
        处理音频块
        
        Args:
            audio_chunk: 音频数据 (float32, -1 to 1)
            
        Returns:
            VAD 检测结果
        """
        if self._model is not None:
            confidence = self._run_model(audio_chunk)
        else:
            confidence = self._energy_vad(audio_chunk)
        
        is_speech = confidence >= self.threshold
        
        result = VADResult(
            is_speech=is_speech,
            confidence=confidence,
            audio_chunk=audio_chunk
        )
        
        self._update_state(result)
        
        return result
    
    async def process_async(self, audio_chunk: np.ndarray) -> VADResult:
        """异步处理音频块"""
        return await asyncio.to_thread(self.process, audio_chunk)
    
    def _run_model(self, audio_chunk: np.ndarray) -> float:
        """运行 Silero VAD 模型"""
        if not self._torch_available or self._model is None:
            return self._energy_vad(audio_chunk)
            
        # 确保音频长度正确 (512 samples for 16kHz)
        if len(audio_chunk) < 512:
            audio_chunk = np.pad(audio_chunk, (0, 512 - len(audio_chunk)))
        elif len(audio_chunk) > 512:
            audio_chunk = audio_chunk[:512]
        
        tensor = torch.from_numpy(audio_chunk).float()
        
        with torch.no_grad():
            confidence = self._model(tensor, self.sample_rate).item()
        
        return confidence
    
    def _energy_vad(self, audio_chunk: np.ndarray) -> float:
        """基于能量的简单 VAD（后备方案）"""
        energy = np.sqrt(np.mean(audio_chunk ** 2))
        # 将能量归一化到 0-1 范围
        # 假设典型语音能量在 0.01-0.3 范围内
        confidence = min(1.0, energy / 0.1)
        return confidence
    
    def _update_state(self, result: VADResult) -> None:
        """更新 VAD 状态"""
        samples_per_ms = self.sample_rate / 1000
        chunk_duration_ms = len(result.audio_chunk) / samples_per_ms
        
        if result.is_speech:
            self._silence_samples = 0
            self._speech_samples += len(result.audio_chunk)
            self._speech_buffer.append(result.audio_chunk)
            
            # 检查是否开始说话
            if not self._is_speaking:
                speech_duration_ms = self._speech_samples / samples_per_ms
                if speech_duration_ms >= self.min_speech_duration_ms:
                    self._is_speaking = True
                    if self._on_speech_start:
                        self._on_speech_start()
            
            # 语音块回调
            if self._is_speaking and self._on_speech_chunk:
                self._on_speech_chunk(result.audio_chunk)
        else:
            self._silence_samples += len(result.audio_chunk)
            
            if self._is_speaking:
                self._speech_buffer.append(result.audio_chunk)
                
                # 检查是否停止说话
                silence_duration_ms = self._silence_samples / samples_per_ms
                if silence_duration_ms >= self.min_silence_duration_ms:
                    self._is_speaking = False
                    
                    # 合并所有语音缓冲区
                    full_speech = np.concatenate(self._speech_buffer)
                    self._speech_buffer = []
                    self._speech_samples = 0
                    
                    if self._on_speech_end:
                        self._on_speech_end(full_speech)
            else:
                # 不在说话状态，清空缓冲区
                self._speech_buffer = []
                self._speech_samples = 0
    
    def reset(self) -> None:
        """重置 VAD 状态"""
        self._is_speaking = False
        self._speech_buffer = []
        self._silence_samples = 0
        self._speech_samples = 0
    
    @property
    def is_speaking(self) -> bool:
        """当前是否在说话"""
        return self._is_speaking
