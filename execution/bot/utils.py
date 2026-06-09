"""
utils.py
--------
Shared utilities: logging setup and alert notifications.
"""

import logging
import sys
import requests
from pathlib import Path


def setup_logging(log_file: Path, level: int = logging.INFO) -> logging.Logger:
    """
    Configure root logger to write to both console and a log file.
    Returns the root logger.
    """
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    formatter = logging.Formatter(fmt, datefmt=datefmt)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)

    # File handler
    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    return root_logger


def send_alert(message: str, discord_url: str = "", telegram_token: str = "", telegram_chat_id: str = "") -> None:
    """
    Send an alert message to Discord and/or Telegram.
    Silently skips if webhook URLs are not configured.
    """
    logger = logging.getLogger(__name__)

    # ── Discord ──────────────────────────────────────────────────────────────
    if discord_url:
        try:
            resp = requests.post(discord_url, json={"content": message}, timeout=5)
            resp.raise_for_status()
            logger.debug("Discord alert sent.")
        except Exception as e:
            logger.warning(f"Discord alert failed: {e}")

    # ── Telegram ─────────────────────────────────────────────────────────────
    if telegram_token and telegram_chat_id:
        try:
            url = f"https://api.telegram.org/bot{telegram_token}/sendMessage"
            resp = requests.post(
                url,
                json={"chat_id": telegram_chat_id, "text": message},
                timeout=5,
            )
            resp.raise_for_status()
            logger.debug("Telegram alert sent.")
        except Exception as e:
            logger.warning(f"Telegram alert failed: {e}")
