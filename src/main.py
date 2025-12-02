"""
主入口模块
Main entry point for the audio customer service system
"""
import argparse
import asyncio
import signal
from pathlib import Path

from loguru import logger

from .config import load_config, AppConfig
from .pipeline import AudioPipeline
from .utils import setup_logging


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="企业级 Audio-to-Audio 智能客服系统"
    )
    parser.add_argument(
        "-c", "--config",
        type=str,
        default="config.yaml",
        help="配置文件路径"
    )
    parser.add_argument(
        "-p", "--port",
        type=int,
        default=None,
        help="服务端口"
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="服务主机"
    )
    parser.add_argument(
        "-k", "--knowledge-base",
        type=str,
        default=None,
        help="知识库文件路径"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="详细日志输出"
    )
    return parser.parse_args()


async def run_server(config: AppConfig, knowledge_base: str = None):
    """运行服务器"""
    pipeline = AudioPipeline(config)
    
    # 加载知识库
    if knowledge_base:
        kb_path = Path(knowledge_base)
        if kb_path.exists():
            pipeline.load_knowledge_base(str(kb_path))
        else:
            logger.warning(f"Knowledge base file not found: {knowledge_base}")
    
    # 设置信号处理
    loop = asyncio.get_event_loop()
    stop_event = asyncio.Event()
    
    def signal_handler():
        logger.info("Received shutdown signal")
        stop_event.set()
    
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, signal_handler)
    
    # 启动管道
    await pipeline.start()
    
    logger.info(f"Server running on ws://{config.server.host}:{config.server.port}")
    logger.info("Press Ctrl+C to stop")
    
    # 等待停止信号
    await stop_event.wait()
    
    # 关闭管道
    await pipeline.stop()
    logger.info("Server stopped")


def main():
    """主函数"""
    args = parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 命令行参数覆盖配置
    if args.port:
        config.server.port = args.port
    if args.host:
        config.server.host = args.host
    
    # 设置日志
    log_level = "DEBUG" if args.verbose else config.logging.level
    setup_logging(
        level=log_level,
        log_format=config.logging.format,
        log_file=config.logging.file,
        rotation=config.logging.rotation
    )
    
    logger.info("=" * 60)
    logger.info("企业级 Audio-to-Audio 智能客服系统")
    logger.info("=" * 60)
    logger.info(f"配置文件: {args.config}")
    logger.info(f"服务地址: ws://{config.server.host}:{config.server.port}")
    
    # 运行服务
    try:
        asyncio.run(run_server(config, args.knowledge_base))
    except KeyboardInterrupt:
        logger.info("Server interrupted by user")


if __name__ == "__main__":
    main()
