"""
语音合成 (TTS) 模块
Uses CosyVoice for text-to-speech synthesis
"""
import asyncio
from dataclasses import dataclass
from typing import AsyncGenerator, Generator, Optional

import numpy as np
from loguru import logger


@dataclass
class TTSResult:
    """TTS 合成结果"""
    audio: np.ndarray
    sample_rate: int = 22050
    duration: float = 0.0


class CosyVoiceTTS:
    """
    CosyVoice 语音合成
    
    支持流式语音合成，生成高质量的中文语音
    """
    
    def __init__(
        self,
        model: str = "CosyVoice-300M",
        voice: str = "中文女",
        speed: float = 1.0,
        sample_rate: int = 22050
    ):
        """
        初始化 CosyVoice TTS
        
        Args:
            model: 模型名称
            voice: 声音名称
            speed: 语速倍率
            sample_rate: 输出采样率
        """
        self.model_name = model
        self.voice = voice
        self.speed = speed
        self.sample_rate = sample_rate
        
        self._model = None
        self._initialized = False
    
    def load_model(self) -> None:
        """加载 CosyVoice 模型"""
        logger.info(f"Loading CosyVoice model: {self.model_name}")
        
        try:
            # 尝试加载 CosyVoice
            # 注意：CosyVoice 可能需要特定的安装方式
            from cosyvoice.cli.cosyvoice import CosyVoice
            
            self._model = CosyVoice(self.model_name)
            self._initialized = True
            logger.info("CosyVoice model loaded successfully")
        except ImportError:
            logger.warning("CosyVoice not available, using mock TTS")
            self._model = None
            self._initialized = True
        except Exception as e:
            logger.error(f"Failed to load CosyVoice model: {e}")
            self._model = None
            self._initialized = True
    
    def synthesize(self, text: str) -> TTSResult:
        """
        合成语音
        
        Args:
            text: 要合成的文本
            
        Returns:
            TTS 合成结果
        """
        if not self._initialized:
            self.load_model()
        
        if self._model is None:
            return self._mock_synthesize(text)
        
        try:
            # 使用 CosyVoice 合成
            # 这里的 API 调用需要根据实际的 CosyVoice 接口调整
            output = self._model.inference_sft(text, self.voice)
            
            # 假设输出是一个生成器，我们需要收集所有音频
            audio_chunks = []
            for chunk in output:
                if 'tts_speech' in chunk:
                    audio_chunks.append(chunk['tts_speech'].numpy())
            
            if audio_chunks:
                audio = np.concatenate(audio_chunks)
            else:
                audio = np.array([], dtype=np.float32)
            
            return TTSResult(
                audio=audio,
                sample_rate=self.sample_rate,
                duration=len(audio) / self.sample_rate
            )
            
        except Exception as e:
            logger.error(f"TTS synthesis error: {e}")
            return self._mock_synthesize(text)
    
    async def synthesize_async(self, text: str) -> TTSResult:
        """异步合成语音"""
        return await asyncio.to_thread(self.synthesize, text)
    
    def synthesize_stream(self, text: str) -> Generator[np.ndarray, None, None]:
        """
        流式合成语音
        
        Args:
            text: 要合成的文本
            
        Yields:
            音频块
        """
        if not self._initialized:
            self.load_model()
        
        if self._model is None:
            # 使用模拟的流式输出
            result = self._mock_synthesize(text)
            chunk_size = self.sample_rate // 10  # 100ms 块
            
            for i in range(0, len(result.audio), chunk_size):
                yield result.audio[i:i + chunk_size]
            return
        
        try:
            # CosyVoice 流式合成
            for chunk in self._model.inference_sft(text, self.voice):
                if 'tts_speech' in chunk:
                    yield chunk['tts_speech'].numpy()
                    
        except Exception as e:
            logger.error(f"TTS streaming error: {e}")
            # 回退到模拟输出
            result = self._mock_synthesize(text)
            yield result.audio
    
    async def synthesize_stream_async(self, text: str) -> AsyncGenerator[np.ndarray, None]:
        """
        异步流式合成语音
        
        Args:
            text: 要合成的文本
            
        Yields:
            音频块
        """
        if not self._initialized:
            await asyncio.to_thread(self.load_model)
        
        # 包装同步生成器
        for chunk in self.synthesize_stream(text):
            yield chunk
            await asyncio.sleep(0)  # 让出控制权
    
    def _mock_synthesize(self, text: str) -> TTSResult:
        """
        模拟语音合成（无模型时使用）
        
        生成一个简单的测试音频
        """
        # 根据文本长度估算音频时长（假设每秒 4 个字）
        duration = len(text) / 4.0 * (1.0 / self.speed)
        duration = max(0.5, min(duration, 30.0))  # 限制在 0.5-30 秒
        
        # 生成静音或简单的测试音频
        num_samples = int(duration * self.sample_rate)
        
        # 生成一个简单的 440Hz 音调（用于测试）
        t = np.linspace(0, duration, num_samples, dtype=np.float32)
        audio = 0.3 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
        
        # 添加淡入淡出
        fade_samples = int(0.05 * self.sample_rate)
        if len(audio) > 2 * fade_samples:
            fade_in = np.linspace(0, 1, fade_samples, dtype=np.float32)
            fade_out = np.linspace(1, 0, fade_samples, dtype=np.float32)
            audio[:fade_samples] *= fade_in
            audio[-fade_samples:] *= fade_out
        
        logger.debug(f"Mock TTS generated {duration:.2f}s audio for text: {text[:20]}...")
        
        return TTSResult(
            audio=audio,
            sample_rate=self.sample_rate,
            duration=duration
        )
    
    def convert_sample_rate(self, audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """
        转换采样率
        
        Args:
            audio: 输入音频
            orig_sr: 原始采样率
            target_sr: 目标采样率
            
        Returns:
            转换后的音频
        """
        if orig_sr == target_sr:
            return audio
        
        # 简单的线性插值重采样
        ratio = target_sr / orig_sr
        new_length = int(len(audio) * ratio)
        indices = np.linspace(0, len(audio) - 1, new_length)
        resampled = np.interp(indices, np.arange(len(audio)), audio)
        
        return resampled.astype(np.float32)
    
    def to_int16(self, audio: np.ndarray) -> np.ndarray:
        """将 float32 音频转换为 int16"""
        audio = np.clip(audio, -1.0, 1.0)
        return (audio * 32767).astype(np.int16)
