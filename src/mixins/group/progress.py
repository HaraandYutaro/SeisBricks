"""CMP-CC 重合・分散曲線ピッキング・逆解析の進捗通知（任意の callback）。

``progress(phase, done, total, **info)`` の形で呼ばれる。callback が ``None`` なら何もしない。
callback の例外は握りつぶさない（呼び手のバグを隠さない）。
"""

from __future__ import annotations

from typing import Any, Callable, Optional

ProgressCallback = Callable[..., None]


def notify(
    progress: Optional[ProgressCallback],
    phase: str,
    done: int,
    total: int,
    **info: Any,
) -> None:
    """``progress`` があれば ``progress(phase, done, total, **info)`` を呼ぶ。"""
    if progress is not None:
        progress(phase, done, total, **info)
