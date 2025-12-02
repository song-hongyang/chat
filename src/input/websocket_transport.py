"""
WebSocket 传输层
Handles WebSocket connections and audio streaming
"""
import asyncio
import json
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np
from loguru import logger

try:
    import websockets
    from websockets.server import WebSocketServerProtocol
except ImportError:
    websockets = None
    WebSocketServerProtocol = Any


@dataclass
class AudioFrame:
    """音频帧数据结构"""
    data: bytes
    sample_rate: int = 16000
    channels: int = 1
    timestamp: float = 0.0
    
    def to_numpy(self) -> np.ndarray:
        """转换为 numpy 数组"""
        return np.frombuffer(self.data, dtype=np.int16)
    
    @classmethod
    def from_numpy(cls, arr: np.ndarray, sample_rate: int = 16000) -> "AudioFrame":
        """从 numpy 数组创建"""
        return cls(
            data=arr.astype(np.int16).tobytes(),
            sample_rate=sample_rate
        )


class WebSocketTransport:
    """
    WebSocket 传输层
    处理 WebSocket 连接和音频流传输
    """
    
    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8765,
        sample_rate: int = 16000,
        channels: int = 1
    ):
        self.host = host
        self.port = port
        self.sample_rate = sample_rate
        self.channels = channels
        
        self._server = None
        self._clients: set = set()
        self._on_audio_callback: Optional[Callable] = None
        self._on_connect_callback: Optional[Callable] = None
        self._on_disconnect_callback: Optional[Callable] = None
        self._running = False
    
    def on_audio(self, callback: Callable[[AudioFrame, Any], None]) -> None:
        """设置音频接收回调"""
        self._on_audio_callback = callback
    
    def on_connect(self, callback: Callable[[Any], None]) -> None:
        """设置连接回调"""
        self._on_connect_callback = callback
    
    def on_disconnect(self, callback: Callable[[Any], None]) -> None:
        """设置断开连接回调"""
        self._on_disconnect_callback = callback
    
    async def _handle_client(self, websocket: WebSocketServerProtocol) -> None:
        """处理单个客户端连接"""
        client_id = id(websocket)
        self._clients.add(websocket)
        logger.info(f"Client {client_id} connected. Total clients: {len(self._clients)}")
        
        if self._on_connect_callback:
            await self._on_connect_callback(websocket)
        
        try:
            async for message in websocket:
                if isinstance(message, bytes):
                    # 二进制音频数据
                    frame = AudioFrame(
                        data=message,
                        sample_rate=self.sample_rate,
                        channels=self.channels
                    )
                    if self._on_audio_callback:
                        await self._on_audio_callback(frame, websocket)
                elif isinstance(message, str):
                    # JSON 控制消息
                    try:
                        data = json.loads(message)
                        await self._handle_control_message(data, websocket)
                    except json.JSONDecodeError:
                        logger.warning(f"Invalid JSON message: {message}")
        except websockets.exceptions.ConnectionClosed:
            logger.info(f"Client {client_id} connection closed")
        except Exception as e:
            logger.error(f"Error handling client {client_id}: {e}")
        finally:
            self._clients.discard(websocket)
            if self._on_disconnect_callback:
                await self._on_disconnect_callback(websocket)
            logger.info(f"Client {client_id} disconnected. Total clients: {len(self._clients)}")
    
    async def _handle_control_message(self, data: dict, websocket: WebSocketServerProtocol) -> None:
        """处理控制消息"""
        msg_type = data.get("type")
        
        if msg_type == "config":
            # 客户端配置更新
            if "sample_rate" in data:
                logger.info(f"Client sample rate updated to {data['sample_rate']}")
        elif msg_type == "ping":
            await websocket.send(json.dumps({"type": "pong"}))
        else:
            logger.debug(f"Unknown control message type: {msg_type}")
    
    async def send_audio(self, websocket: WebSocketServerProtocol, frame: AudioFrame) -> None:
        """发送音频到客户端"""
        try:
            await websocket.send(frame.data)
        except Exception as e:
            logger.error(f"Error sending audio: {e}")
    
    async def broadcast_audio(self, frame: AudioFrame) -> None:
        """广播音频到所有客户端"""
        if not self._clients:
            return
        
        await asyncio.gather(
            *[self.send_audio(client, frame) for client in self._clients],
            return_exceptions=True
        )
    
    async def send_message(self, websocket: WebSocketServerProtocol, message: dict) -> None:
        """发送 JSON 消息到客户端"""
        try:
            await websocket.send(json.dumps(message))
        except Exception as e:
            logger.error(f"Error sending message: {e}")
    
    async def start(self) -> None:
        """启动 WebSocket 服务器"""
        if websockets is None:
            raise ImportError("websockets package is required")
        
        self._running = True
        self._server = await websockets.serve(
            self._handle_client,
            self.host,
            self.port
        )
        logger.info(f"WebSocket server started on ws://{self.host}:{self.port}")
    
    async def stop(self) -> None:
        """停止 WebSocket 服务器"""
        self._running = False
        if self._server:
            self._server.close()
            await self._server.wait_closed()
            logger.info("WebSocket server stopped")
    
    async def run_forever(self) -> None:
        """运行服务器直到停止"""
        await self.start()
        try:
            while self._running:
                await asyncio.sleep(1)
        finally:
            await self.stop()
