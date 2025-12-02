"""
感知层模块
Handles VAD (Voice Activity Detection) and STT (Speech-to-Text)
"""
from .vad import SileroVAD, VADResult
from .stt import SenseVoiceSTT, STTResult

__all__ = ["SileroVAD", "VADResult", "SenseVoiceSTT", "STTResult"]
