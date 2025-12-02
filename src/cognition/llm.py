"""
大语言模型 (LLM) 模块
Uses Qwen2.5-Instruct for intelligent response generation
"""
import asyncio
from dataclasses import dataclass, field
from typing import AsyncGenerator, Optional

from loguru import logger


@dataclass
class LLMResponse:
    """LLM 响应结果"""
    text: str
    finish_reason: str = "stop"
    usage: dict = field(default_factory=dict)


@dataclass
class Message:
    """对话消息"""
    role: str  # "system", "user", "assistant"
    content: str


class QwenLLM:
    """
    Qwen2.5-Instruct 大语言模型
    
    支持通过 DashScope API 或 OpenAI 兼容接口调用
    """
    
    def __init__(
        self,
        model: str = "qwen2.5-instruct",
        api_base: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        system_prompt: Optional[str] = None
    ):
        """
        初始化 Qwen LLM
        
        Args:
            model: 模型名称
            api_base: API 基础 URL
            api_key: API 密钥
            temperature: 生成温度
            max_tokens: 最大生成令牌数
            system_prompt: 系统提示词
        """
        self.model = model
        self.api_base = api_base
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt or "你是一个专业的智能客服助手。"
        
        self._client = None
        self._conversation_history: list[Message] = []
    
    def initialize(self) -> None:
        """初始化 OpenAI 客户端"""
        try:
            from openai import OpenAI
            
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.api_base
            )
            logger.info(f"LLM client initialized with model: {self.model}")
        except ImportError:
            logger.warning("OpenAI package not available")
            self._client = None
        except Exception as e:
            logger.error(f"Failed to initialize LLM client: {e}")
            self._client = None
    
    def generate(
        self,
        prompt: str,
        context: Optional[str] = None,
        use_history: bool = True
    ) -> LLMResponse:
        """
        生成响应
        
        Args:
            prompt: 用户输入
            context: RAG 上下文
            use_history: 是否使用对话历史
            
        Returns:
            LLM 响应
        """
        messages = self._build_messages(prompt, context, use_history)
        
        if self._client is None:
            # 返回模拟响应
            return self._mock_response(prompt)
        
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            assistant_message = response.choices[0].message.content
            
            # 更新对话历史
            self._conversation_history.append(Message(role="user", content=prompt))
            self._conversation_history.append(Message(role="assistant", content=assistant_message))
            
            return LLMResponse(
                text=assistant_message,
                finish_reason=response.choices[0].finish_reason,
                usage={
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }
            )
            
        except Exception as e:
            logger.error(f"LLM generation error: {e}")
            return LLMResponse(
                text="抱歉，我现在无法处理您的请求，请稍后再试。",
                finish_reason="error"
            )
    
    async def generate_async(
        self,
        prompt: str,
        context: Optional[str] = None,
        use_history: bool = True
    ) -> LLMResponse:
        """异步生成响应"""
        return await asyncio.to_thread(self.generate, prompt, context, use_history)
    
    async def generate_stream(
        self,
        prompt: str,
        context: Optional[str] = None,
        use_history: bool = True
    ) -> AsyncGenerator[str, None]:
        """
        流式生成响应
        
        Args:
            prompt: 用户输入
            context: RAG 上下文
            use_history: 是否使用对话历史
            
        Yields:
            生成的文本片段
        """
        messages = self._build_messages(prompt, context, use_history)
        
        if self._client is None:
            # 模拟流式响应
            response = self._mock_response(prompt)
            for char in response.text:
                yield char
                await asyncio.sleep(0.02)
            return
        
        try:
            from openai import AsyncOpenAI
            
            async_client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.api_base
            )
            
            stream = await async_client.chat.completions.create(
                model=self.model,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True
            )
            
            full_response = ""
            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    full_response += content
                    yield content
            
            # 更新对话历史
            self._conversation_history.append(Message(role="user", content=prompt))
            self._conversation_history.append(Message(role="assistant", content=full_response))
            
        except Exception as e:
            logger.error(f"LLM streaming error: {e}")
            yield "抱歉，我现在无法处理您的请求，请稍后再试。"
    
    def _build_messages(
        self,
        prompt: str,
        context: Optional[str],
        use_history: bool
    ) -> list[Message]:
        """构建消息列表"""
        messages = [Message(role="system", content=self.system_prompt)]
        
        # 添加 RAG 上下文
        if context:
            context_message = f"以下是相关的参考信息：\n{context}\n\n请基于以上信息回答用户问题。"
            messages.append(Message(role="system", content=context_message))
        
        # 添加对话历史
        if use_history:
            messages.extend(self._conversation_history[-10:])  # 最近 10 条
        
        # 添加当前用户输入
        messages.append(Message(role="user", content=prompt))
        
        return messages
    
    def _mock_response(self, prompt: str) -> LLMResponse:
        """模拟响应（无 API 时使用）"""
        responses = {
            "你好": "您好！欢迎使用智能客服系统，请问有什么可以帮助您的？",
            "帮助": "我可以帮助您解答产品相关问题、处理订单查询、提供技术支持等。请告诉我您需要什么帮助？",
        }
        
        for key, response in responses.items():
            if key in prompt:
                return LLMResponse(text=response)
        
        return LLMResponse(
            text=f"感谢您的咨询。关于「{prompt[:20]}...」，我已记录您的问题，会尽快为您处理。"
        )
    
    def clear_history(self) -> None:
        """清空对话历史"""
        self._conversation_history = []
    
    def get_history(self) -> list[Message]:
        """获取对话历史"""
        return self._conversation_history.copy()
