"""
Tests for the audio customer service system
"""
import asyncio
import numpy as np
import pytest

from src.input import AudioFrame, AudioProcessor
from src.perception import SileroVAD, VADResult
from src.cognition import QwenLLM, LLMResponse, RAGEngine, Document
from src.expression import CosyVoiceTTS, TTSResult


class TestAudioFrame:
    """测试 AudioFrame"""
    
    def test_create_frame(self):
        """测试创建音频帧"""
        data = np.zeros(480, dtype=np.int16).tobytes()
        frame = AudioFrame(data=data, sample_rate=16000)
        
        assert frame.sample_rate == 16000
        assert frame.channels == 1
        assert len(frame.data) == 960  # 480 samples * 2 bytes
    
    def test_to_numpy(self):
        """测试转换为 numpy"""
        audio = np.array([0, 100, -100, 32767, -32768], dtype=np.int16)
        frame = AudioFrame(data=audio.tobytes())
        
        result = frame.to_numpy()
        np.testing.assert_array_equal(result, audio)
    
    def test_from_numpy(self):
        """测试从 numpy 创建"""
        audio = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
        audio_int16 = (audio * 32767).astype(np.int16)
        
        frame = AudioFrame.from_numpy(audio_int16)
        result = frame.to_numpy()
        
        np.testing.assert_array_equal(result, audio_int16)


class TestAudioProcessor:
    """测试 AudioProcessor"""
    
    def test_process_frame(self):
        """测试处理音频帧"""
        processor = AudioProcessor(sample_rate=16000)
        
        audio = np.array([0, 16384, -16384], dtype=np.int16)
        frame = AudioFrame(data=audio.tobytes())
        
        result = processor.process_frame(frame)
        
        assert result.dtype == np.float32
        assert len(result) == 3
        assert abs(result[0]) < 0.01
        assert abs(result[1] - 0.5) < 0.01
        assert abs(result[2] + 0.5) < 0.01
    
    def test_buffer_audio(self):
        """测试音频缓冲"""
        processor = AudioProcessor(sample_rate=16000, chunk_size=100)
        
        # 发送 250 个样本
        audio = np.random.randint(-32768, 32767, 250, dtype=np.int16)
        frame = AudioFrame(data=audio.tobytes())
        
        chunks = processor.buffer_audio(frame)
        
        # 应该返回 2 个完整块
        assert len(chunks) == 2
        assert all(len(c) == 100 for c in chunks)
    
    def test_clear_buffer(self):
        """测试清空缓冲区"""
        processor = AudioProcessor(chunk_size=100)
        
        audio = np.random.randint(-32768, 32767, 50, dtype=np.int16)
        frame = AudioFrame(data=audio.tobytes())
        processor.buffer_audio(frame)
        
        processor.clear_buffer()
        
        # 再次缓冲应该没有残留
        chunks = processor.buffer_audio(frame)
        assert len(chunks) == 0  # 50 < 100


class TestVAD:
    """测试 VAD"""
    
    def test_energy_vad_silence(self):
        """测试能量 VAD - 静音"""
        vad = SileroVAD(threshold=0.1)
        # VAD should use energy detection when model not loaded
        
        # 静音
        audio = np.zeros(512, dtype=np.float32)
        result = vad.process(audio)
        
        assert result.confidence < 0.1
        assert not result.is_speech
    
    def test_energy_vad_speech(self):
        """测试能量 VAD - 语音"""
        vad = SileroVAD(threshold=0.1)
        # VAD should use energy detection when model not loaded
        
        # 模拟语音（有能量）
        t = np.linspace(0, 0.032, 512, dtype=np.float32)
        audio = 0.3 * np.sin(2 * np.pi * 440 * t)
        
        result = vad.process(audio)
        
        assert result.confidence > 0.1
        assert result.is_speech
    
    def test_vad_reset(self):
        """测试 VAD 重置"""
        vad = SileroVAD()
        vad._is_speaking = True
        vad._speech_buffer = [np.zeros(100)]
        
        vad.reset()
        
        assert not vad._is_speaking
        assert len(vad._speech_buffer) == 0


class TestLLM:
    """测试 LLM"""
    
    def test_mock_response(self):
        """测试模拟响应"""
        llm = QwenLLM()
        llm._client = None  # 使用模拟响应
        
        response = llm.generate("你好")
        
        assert isinstance(response, LLMResponse)
        assert len(response.text) > 0
        assert "您好" in response.text or "欢迎" in response.text
    
    def test_clear_history(self):
        """测试清空历史"""
        llm = QwenLLM()
        llm._conversation_history = [{"role": "user", "content": "test"}]
        
        llm.clear_history()
        
        assert len(llm._conversation_history) == 0
    
    def test_build_messages(self):
        """测试构建消息"""
        llm = QwenLLM(system_prompt="测试系统提示")
        
        messages = llm._build_messages("用户输入", "上下文信息", use_history=False)
        
        assert len(messages) >= 2
        assert messages[0].role == "system"
        assert "测试系统提示" in messages[0].content


class TestRAG:
    """测试 RAG"""
    
    def test_add_document(self):
        """测试添加文档"""
        rag = RAGEngine()
        # Don't initialize to avoid needing chromadb
        doc = Document(id="test1", content="测试文档内容")
        
        # Manually add to documents dict
        rag._documents[doc.id] = doc
        
        assert "test1" in rag._documents
    
    def test_keyword_search(self):
        """测试关键词搜索"""
        rag = RAGEngine()
        rag._embedder = None  # 使用关键词搜索
        rag._collection = None
        
        # 手动添加测试文档
        rag._documents["1"] = Document(id="1", content="如何重置密码")
        rag._documents["2"] = Document(id="2", content="订单查询方法")
        rag._documents["3"] = Document(id="3", content="退款流程说明")
        
        results = rag.search("密码重置")
        
        assert len(results) > 0
        assert results[0].document.id == "1"
    
    def test_get_context(self):
        """测试获取上下文"""
        rag = RAGEngine()
        rag._embedder = None
        rag._collection = None
        
        rag._documents["1"] = Document(id="1", content="产品价格是100元")
        
        context = rag.get_context("价格")
        
        assert "100元" in context


class TestTTS:
    """测试 TTS"""
    
    def test_mock_synthesize(self):
        """测试模拟合成"""
        tts = CosyVoiceTTS()
        tts._model = None
        tts._initialized = True
        
        result = tts.synthesize("测试文本")
        
        assert isinstance(result, TTSResult)
        assert len(result.audio) > 0
        assert result.sample_rate == 22050
    
    def test_to_int16(self):
        """测试转换为 int16"""
        tts = CosyVoiceTTS()
        
        audio = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
        result = tts.to_int16(audio)
        
        assert result.dtype == np.int16
        assert result[0] == 0
        assert result[1] == 16383 or result[1] == 16384  # 约等于 0.5 * 32767
    
    def test_convert_sample_rate(self):
        """测试采样率转换"""
        tts = CosyVoiceTTS()
        
        # 1秒 22050Hz -> 16000Hz
        audio = np.random.randn(22050).astype(np.float32)
        result = tts.convert_sample_rate(audio, 22050, 16000)
        
        assert len(result) == 16000


class TestIntegration:
    """集成测试"""
    
    @pytest.mark.asyncio
    async def test_simple_pipeline(self):
        """测试简化管道"""
        from src.pipeline import SimplePipeline
        
        pipeline = SimplePipeline()
        
        # 创建测试音频
        audio = np.random.randn(16000).astype(np.float32)  # 1秒音频
        
        response_text, response_audio = await pipeline.process_audio(audio)
        
        assert len(response_text) > 0
        assert len(response_audio) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
