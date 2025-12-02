"""
表达层模块
Handles TTS (Text-to-Speech) with CosyVoice
"""
from .tts import CosyVoiceTTS, TTSResult

__all__ = ["CosyVoiceTTS", "TTSResult"]
