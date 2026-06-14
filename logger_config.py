"""
Configuração central de logging para o PropVision.
Importar e chamar setup_logging() no main.py antes de iniciar o app.
"""
from __future__ import annotations

import logging
import sys


def setup_logging(level: str = "DEBUG") -> None:
    """Configura logging colorido e detalhado para todos os módulos PropVision."""
    fmt = "%(asctime)s [%(levelname)-8s] %(name)s — %(message)s"
    date_fmt = "%H:%M:%S"

    handler = logging.StreamHandler(sys.stdout)
    # Forca UTF-8 no Windows (evita UnicodeEncodeError com CP1252)
    if hasattr(handler.stream, "reconfigure"):
        handler.stream.reconfigure(encoding="utf-8", errors="replace")
    handler.setFormatter(logging.Formatter(fmt=fmt, datefmt=date_fmt))

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.DEBUG),
        format=fmt,
        datefmt=date_fmt,
        handlers=[handler],
        force=True,
    )

    # Silencia libs muito verbosas
    for noisy in ("httpx", "httpcore", "urllib3", "anthropic._base_client"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
