"""Colourful, tqdm-safe console logging for the v2 scripts.

Log lines are written through ``tqdm.write`` so they never break active progress
bars. Colours are ANSI codes, disabled automatically when stderr is not a
terminal or when ``NO_COLOR`` is set (https://no-color.org).
"""
import logging
import os
import sys

from tqdm import tqdm

RESET, BOLD, DIM = "\033[0m", "\033[1m", "\033[2m"
RED, GREEN, YELLOW, BLUE, MAGENTA, CYAN = (f"\033[{n}m" for n in (31, 32, 33, 34, 35, 36))
LEVEL_COLORS = {logging.DEBUG: DIM, logging.INFO: CYAN, logging.WARNING: YELLOW,
                logging.ERROR: RED, logging.CRITICAL: BOLD + RED}


def use_color(stream=sys.stderr):
    return "NO_COLOR" not in os.environ and hasattr(stream, "isatty") and stream.isatty()


def paint(text, *codes):
    """Wrap text in ANSI codes when colour is enabled."""
    return f"{''.join(codes)}{text}{RESET}" if use_color() else str(text)


class ColorFormatter(logging.Formatter):
    def format(self, record):
        time = self.formatTime(record, "%H:%M:%S")
        level = f"{record.levelname:<7}"
        if use_color():
            time, level = f"{DIM}{time}{RESET}", f"{LEVEL_COLORS.get(record.levelno, '')}{level}{RESET}"
        return f"{time} {level} {record.getMessage()}"


class TqdmHandler(logging.Handler):
    def emit(self, record):
        try:
            tqdm.write(self.format(record), file=sys.stderr)
        except Exception:
            self.handleError(record)


def get_logger(name):
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = TqdmHandler()
        handler.setFormatter(ColorFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


RAINBOW = tuple(f"\033[38;5;{n}m" for n in (196, 208, 226, 46, 51, 21, 129, 201))


def rainbow(text):
    """Colour each visible character in turn through the rainbow (plain text without a TTY)."""
    if not use_color():
        return str(text)
    out, i = [], 0
    for ch in str(text):
        if ch.isspace():
            out.append(ch)
        else:
            out.append(f"{BOLD}{RAINBOW[i % len(RAINBOW)]}{ch}")
            i += 1
    return "".join(out) + RESET
