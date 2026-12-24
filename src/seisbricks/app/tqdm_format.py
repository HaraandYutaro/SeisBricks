"""tqdm 風の 1 行進捗文字列 (Qt 非依存の純関数)。

もとは ``ui/docks/progress.py`` にあったものを app 層へ移した (plan53 D-1)。
``ui.docks.progress`` からも従来どおり import できる。
"""

from __future__ import annotations

_BAR_WIDTH = 24
_BAR_FULL = "█"
_BAR_EMPTY = "░"


def format_clock(seconds: float) -> str:
    """tqdm の ``{elapsed}`` と同じ字面 (``MM:SS`` / 1 時間以上で ``H:MM:SS``)。"""
    if not (seconds == seconds) or seconds < 0.0 or seconds == float("inf"):
        return "??:??"
    total = int(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


_clock = format_clock


def _rate(done: int, elapsed_s: float) -> str:
    """tqdm の ``{rate_fmt}``。1 件 1 秒以上なら ``s/it``、未満なら ``it/s``。"""
    if done <= 0 or elapsed_s <= 0.0:
        return "?it/s"
    per_item = elapsed_s / done
    if per_item >= 1.0:
        return f"{per_item:.2f}s/it"
    return f"{1.0 / per_item:.2f}it/s"


def format_tqdm_line(
    done: int,
    total: int,
    *,
    desc: str = "",
    elapsed_s: float = 0.0,
    postfix: str = "",
    width: int = _BAR_WIDTH,
) -> str:
    """1 行の tqdm 風進捗文字列 (plan41.md §5、R3/R4)。

    ``total <= 0`` のときは tqdm の「総数不明」形に落ちる。
    """
    head = f"{desc}: " if desc else ""
    tail = f" {postfix}" if postfix else ""
    if total <= 0:
        return f"{head}{done}it [{_clock(elapsed_s)}, {_rate(done, elapsed_s)}]{tail}"
    done = max(0, min(int(done), int(total)))
    ratio = done / total
    filled = int(round(width * ratio))
    bar = _BAR_FULL * filled + _BAR_EMPTY * (width - filled)
    remaining = (elapsed_s / done) * (total - done) if done > 0 else float("inf")
    return (
        f"{head}{ratio * 100:3.0f}%|{bar}| {done}/{total} "
        f"[{_clock(elapsed_s)}<{_clock(remaining)}, {_rate(done, elapsed_s)}]{tail}"
    )
