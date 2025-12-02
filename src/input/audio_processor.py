"""
音频处理器
Handles audio preprocessing and format conversion
"""
import numpy as np
from loguru import logger

from .websocket_transport import AudioFrame


class AudioProcessor:
    """
    音频处理器
    负责音频预处理、格式转换等
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_size: int = 480
    ):
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size
        self._buffer = np.array([], dtype=np.int16)
    
    def process_frame(self, frame: AudioFrame) -> np.ndarray:
        """
        处理音频帧
        
        Args:
            frame: 输入音频帧
            
        Returns:
            处理后的音频数据 (float32, -1 to 1)
        """
        audio = frame.to_numpy()
        
        # 重采样（如果需要）
        if frame.sample_rate != self.sample_rate:
            audio = self._resample(audio, frame.sample_rate, self.sample_rate)
        
        # 转换为 float32 并归一化
        audio_float = audio.astype(np.float32) / 32768.0
        
        return audio_float
    
    def buffer_audio(self, frame: AudioFrame) -> list[np.ndarray]:
        """
        缓冲音频并返回完整的块
        
        Args:
            frame: 输入音频帧
            
        Returns:
            完整的音频块列表
        """
        audio = frame.to_numpy()
        self._buffer = np.concatenate([self._buffer, audio])
        
        chunks = []
        while len(self._buffer) >= self.chunk_size:
            chunk = self._buffer[:self.chunk_size]
            self._buffer = self._buffer[self.chunk_size:]
            chunks.append(chunk.astype(np.float32) / 32768.0)
        
        return chunks
    
    def clear_buffer(self) -> None:
        """清空缓冲区"""
        self._buffer = np.array([], dtype=np.int16)
    
    def _resample(self, audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """
        简单的重采样实现
        
        Args:
            audio: 输入音频
            orig_sr: 原始采样率
            target_sr: 目标采样率
            
        Returns:
            重采样后的音频
        """
        if orig_sr == target_sr:
            return audio
        
        # 计算重采样比例
        ratio = target_sr / orig_sr
        new_length = int(len(audio) * ratio)
        
        # 使用线性插值进行重采样
        indices = np.linspace(0, len(audio) - 1, new_length)
        resampled = np.interp(indices, np.arange(len(audio)), audio)
        
        return resampled.astype(np.int16)
    
    @staticmethod
    def float_to_int16(audio: np.ndarray) -> np.ndarray:
        """将 float32 音频转换为 int16"""
        audio = np.clip(audio, -1.0, 1.0)
        return (audio * 32767).astype(np.int16)
    
    @staticmethod
    def int16_to_float(audio: np.ndarray) -> np.ndarray:
        """将 int16 音频转换为 float32"""
        return audio.astype(np.float32) / 32768.0
