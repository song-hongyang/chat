"""
日志工具
Logging configuration and utilities
"""
import sys
from pathlib import Path

from loguru import logger


def setup_logging(
    level: str = "INFO",
    log_format: str = "{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
    log_file: str = "./logs/app.log",
    rotation: str = "10 MB"
) -> None:
    """
    设置日志配置
    
    Args:
        level: 日志级别
        log_format: 日志格式
        log_file: 日志文件路径
        rotation: 日志轮转大小
    """
    # 移除默认处理器
    logger.remove()
    
    # 添加控制台处理器
    logger.add(
        sys.stderr,
        format=log_format,
        level=level,
        colorize=True
    )
    
    # 确保日志目录存在
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 添加文件处理器
    logger.add(
        log_file,
        format=log_format,
        level=level,
        rotation=rotation,
        retention="7 days",
        compression="gz"
    )
    
    logger.info(f"Logging initialized with level: {level}")
