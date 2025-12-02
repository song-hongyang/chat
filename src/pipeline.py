"""
Pipecat 管道集成
Integrates all components into a unified pipeline using Pipecat framework
"""
import asyncio
from typing import Any, Optional

import numpy as np
from loguru import logger

from .config import AppConfig, get_config
from .input import WebSocketTransport, AudioFrame, AudioProcessor
from .perception import SileroVAD, SenseVoiceSTT
from .cognition import QwenLLM, RAGEngine
from .expression import CosyVoiceTTS


class AudioPipeline:
    """
    音频处理管道
    
    集成 VAD -> STT -> LLM (+ RAG) -> TTS 的完整流程
    """
    
    def __init__(self, config: Optional[AppConfig] = None):
        """
        初始化管道
        
        Args:
            config: 应用配置，如果为 None 则使用默认配置
        """
        self.config = config or get_config()
        
        # 输入层
        self.transport = WebSocketTransport(
            host=self.config.server.host,
            port=self.config.server.port,
            sample_rate=self.config.audio.sample_rate
        )
        self.audio_processor = AudioProcessor(
            sample_rate=self.config.audio.sample_rate,
            chunk_size=self.config.audio.chunk_size
        )
        
        # 感知层
        self.vad = SileroVAD(
            threshold=self.config.vad.threshold,
            min_speech_duration_ms=self.config.vad.min_speech_duration_ms,
            min_silence_duration_ms=self.config.vad.min_silence_duration_ms,
            sample_rate=self.config.audio.sample_rate
        )
        self.stt = SenseVoiceSTT(
            model=self.config.stt.model,
            language=self.config.stt.language
        )
        
        # 认知层
        self.llm = QwenLLM(
            model=self.config.llm.model,
            api_base=self.config.llm.api_base,
            api_key=self.config.llm.api_key,
            temperature=self.config.llm.temperature,
            max_tokens=self.config.llm.max_tokens,
            system_prompt=self.config.llm.system_prompt
        )
        self.rag = RAGEngine(
            vector_db_path=self.config.rag.vector_db_path,
            embedding_model=self.config.rag.embedding_model,
            top_k=self.config.rag.top_k,
            score_threshold=self.config.rag.score_threshold
        ) if self.config.rag.enabled else None
        
        # 表达层
        self.tts = CosyVoiceTTS(
            model=self.config.tts.model,
            voice=self.config.tts.voice,
            speed=self.config.tts.speed
        )
        
        # 客户端状态
        self._client_states: dict[Any, dict] = {}
        self._running = False
    
    def initialize(self) -> None:
        """初始化所有组件"""
        logger.info("Initializing audio pipeline components...")
        
        try:
            self.vad.load_model()
        except Exception as e:
            logger.warning(f"VAD model loading failed: {e}, using energy-based VAD")
        
        try:
            self.stt.load_model()
        except Exception as e:
            logger.warning(f"STT model loading failed: {e}")
        
        self.llm.initialize()
        
        if self.rag:
            try:
                self.rag.initialize()
            except Exception as e:
                logger.warning(f"RAG initialization failed: {e}")
        
        try:
            self.tts.load_model()
        except Exception as e:
            logger.warning(f"TTS model loading failed: {e}")
        
        logger.info("Pipeline components initialized")
    
    async def start(self) -> None:
        """启动管道"""
        self.initialize()
        
        # 设置回调
        self.transport.on_connect(self._on_client_connect)
        self.transport.on_disconnect(self._on_client_disconnect)
        self.transport.on_audio(self._on_audio_received)
        
        self._running = True
        logger.info("Starting audio pipeline...")
        
        await self.transport.start()
    
    async def stop(self) -> None:
        """停止管道"""
        self._running = False
        await self.transport.stop()
        logger.info("Audio pipeline stopped")
    
    async def run_forever(self) -> None:
        """运行管道直到停止"""
        await self.start()
        try:
            while self._running:
                await asyncio.sleep(1)
        finally:
            await self.stop()
    
    async def _on_client_connect(self, client: Any) -> None:
        """客户端连接回调"""
        client_id = id(client)
        self._client_states[client_id] = {
            "vad": SileroVAD(
                threshold=self.config.vad.threshold,
                min_speech_duration_ms=self.config.vad.min_speech_duration_ms,
                min_silence_duration_ms=self.config.vad.min_silence_duration_ms,
                sample_rate=self.config.audio.sample_rate
            ),
            "audio_buffer": [],
            "processing": False
        }
        
        # 为每个客户端设置 VAD 回调
        state = self._client_states[client_id]
        state["vad"].on_speech_end(
            lambda audio: asyncio.create_task(
                self._process_speech(client, audio)
            )
        )
        
        logger.info(f"Client {client_id} state initialized")
    
    async def _on_client_disconnect(self, client: Any) -> None:
        """客户端断开连接回调"""
        client_id = id(client)
        if client_id in self._client_states:
            del self._client_states[client_id]
            logger.info(f"Client {client_id} state cleaned up")
    
    async def _on_audio_received(self, frame: AudioFrame, client: Any) -> None:
        """音频接收回调"""
        client_id = id(client)
        
        if client_id not in self._client_states:
            return
        
        state = self._client_states[client_id]
        
        if state["processing"]:
            return  # 正在处理中，跳过新的音频
        
        # 处理音频帧
        audio_chunks = self.audio_processor.buffer_audio(frame)
        
        for chunk in audio_chunks:
            # VAD 处理
            state["vad"].process(chunk)
    
    async def _process_speech(self, client: Any, audio: np.ndarray) -> None:
        """
        处理完整的语音
        
        Args:
            client: WebSocket 客户端
            audio: 完整的语音音频
        """
        client_id = id(client)
        
        if client_id not in self._client_states:
            return
        
        state = self._client_states[client_id]
        state["processing"] = True
        
        try:
            logger.info(f"Processing speech for client {client_id}, audio length: {len(audio)}")
            
            # 1. STT: 语音转文字
            stt_result = await self.stt.transcribe_async(audio, self.config.audio.sample_rate)
            user_text = stt_result.text.strip()
            
            if not user_text:
                logger.debug("Empty transcription, skipping")
                return
            
            logger.info(f"User said: {user_text}")
            
            # 通知客户端转录结果
            await self.transport.send_message(client, {
                "type": "transcription",
                "text": user_text
            })
            
            # 2. RAG: 检索上下文
            context = ""
            if self.rag and self.config.rag.enabled:
                context = await self.rag.get_context_async(user_text)
                if context:
                    logger.debug(f"RAG context: {context[:100]}...")
            
            # 3. LLM: 生成响应
            response_text = ""
            async for chunk in self.llm.generate_stream(user_text, context):
                response_text += chunk
                
                # 发送流式文本响应
                await self.transport.send_message(client, {
                    "type": "response_chunk",
                    "text": chunk
                })
            
            logger.info(f"Assistant response: {response_text}")
            
            # 通知文本响应完成
            await self.transport.send_message(client, {
                "type": "response_complete",
                "text": response_text
            })
            
            # 4. TTS: 文字转语音
            async for audio_chunk in self.tts.synthesize_stream_async(response_text):
                # 转换采样率并发送
                if self.tts.sample_rate != self.config.audio.sample_rate:
                    audio_chunk = self.tts.convert_sample_rate(
                        audio_chunk,
                        self.tts.sample_rate,
                        self.config.audio.sample_rate
                    )
                
                # 转换为 int16
                audio_int16 = self.tts.to_int16(audio_chunk)
                
                # 发送音频
                await self.transport.send_audio(
                    client,
                    AudioFrame(data=audio_int16.tobytes())
                )
            
            # 通知音频响应完成
            await self.transport.send_message(client, {
                "type": "audio_complete"
            })
            
        except Exception as e:
            logger.error(f"Error processing speech: {e}")
            await self.transport.send_message(client, {
                "type": "error",
                "message": str(e)
            })
        finally:
            state["processing"] = False
    
    def load_knowledge_base(self, file_path: str) -> None:
        """加载知识库"""
        if self.rag:
            self.rag.load_knowledge_base(file_path)
        else:
            logger.warning("RAG is not enabled, knowledge base not loaded")


class SimplePipeline:
    """
    简化的管道（用于测试）
    
    不依赖外部模型，使用模拟实现
    """
    
    def __init__(self):
        self.sample_rate = 16000
    
    async def process_audio(self, audio: np.ndarray) -> tuple[str, np.ndarray]:
        """
        处理音频并返回文本响应和语音响应
        
        Args:
            audio: 输入音频
            
        Returns:
            (响应文本, 响应音频)
        """
        # 模拟 STT
        text = "用户输入测试"
        
        # 模拟 LLM 响应
        response = "您好，这是一个测试响应。"
        
        # 模拟 TTS
        duration = len(response) / 4.0
        t = np.linspace(0, duration, int(duration * self.sample_rate), dtype=np.float32)
        response_audio = 0.3 * np.sin(2 * np.pi * 440 * t)
        
        return response, response_audio.astype(np.int16)
