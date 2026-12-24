"""描画 API の旧キーワード名を受け付けるための小さなヘルパ。"""

from __future__ import annotations

import warnings


def _renamed_kwarg(new_value, old_value, *, old: str, new: str, stacklevel: int = 3):
    """改名された引数の値を決める。

    旧名だけが渡されたら ``DeprecationWarning`` を出してその値を返す。
    新旧の両方が渡されたら ``TypeError``。
    """
    if old_value is None:
        return new_value
    if new_value is not None:
        raise TypeError(f"'{old}' と '{new}' は同時に指定できません ('{old}' は旧名)")
    warnings.warn(
        f"'{old}' は '{new}' に改名されました。'{new}=' を使ってください",
        DeprecationWarning,
        stacklevel=stacklevel,
    )
    return old_value
