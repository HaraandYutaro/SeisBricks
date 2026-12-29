"""ShotDataRef implementations (prompt3.md タスク3).

Two refs, both satisfying ``core/model/shot_data.py``'s Protocol:

* ``SyntheticShotDataRef`` — a deterministic generated shot, for
  development and for tests that must stay fast and offline. It is also
  what the 96ch × 10k-samples first-paint budget in prompt3.md 受け入れ条件
  is measured against.
* ``NpzShotDataRef`` — a real ``sample_data/npz/**.npz`` file, loaded
  through ``SingleProcesser`` and turned into a ``SensorGeometry`` by
  ``adapters/geometry_bridge.py`` (prompt3.md タスク3: "読み込みは
  prompt2 の adapters/ 経由"). ``geometry`` is ``None`` when neither
  ``x_distance`` nor ``distance`` is available
  (specs/ui/sensor_geometry_schema.md §2 "どちらも無い").

Both live in ``adapters/`` rather than ``core/`` because loading is exactly
the boundary that touches the existing ``src/`` tree: ``SingleProcesser``
runs ``warnings.filterwarnings("ignore")`` and ``plt.style.use("fast")`` at
import time, so it is imported lazily inside ``load()`` and never at module
scope.
"""

from __future__ import annotations

import copy
import hashlib
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.seisbricks.core.model.axes import valid_axes_of
from src.seisbricks.core.model.geometry import (
    Channels,
    CoordinateSystem,
    Provenance,
    SensorGeometry,
    Source,
    Spacing,
)


@dataclass
class SyntheticShot:
    """A ``SingleProcesser``-shaped stand-in carrying just what the wiggle
    view and the synthetic ops need.

    Attribute names are the existing ones on purpose
    (``y`` / ``analysis_y`` / ``fs`` / ``interval`` / ``distance`` /
    ``source`` / ``name``), so ``app/waveform_frame.py`` and
    ``adapters/synthetic_ops.py`` work on it unchanged.
    """

    y: np.ndarray
    analysis_y: str = ""
    fs: float = 10000.0
    interval: float = 0.25
    sensor1_x: float = 0.0
    source: float | None = -0.125
    distance: np.ndarray = field(default_factory=lambda: np.zeros(0))
    name: str = "synthetic"
    unit: str = "v"
    Num_sensor: int = 0  # noqa: N815 - matches the existing npz attribute name

    def __post_init__(self) -> None:
        if self.Num_sensor == 0:
            self.Num_sensor = int(self.y.shape[0])


def generate_synthetic_shot(
    *,
    n_channels: int = 96,
    n_samples: int = 10000,
    fs: float = 10000.0,
    interval: float = 0.25,
    sensor1_x: float = 0.0,
    source: float = -0.125,
    velocities: tuple[float, ...] = (450.0, 1100.0),
    peak_frequency: float = 220.0,
    noise: float = 0.02,
    name: str = "synthetic",
    seed: int = 0,
) -> SyntheticShot:
    """A deterministic multi-arrival shot gather.

    One Ricker wavelet per (channel, velocity) laid on a straight-ray
    moveout ``t = |x_ch - x_src| / v``, amplitudes falling off with offset,
    plus a little reproducible noise. Purely synthetic — no attempt to be
    physically faithful; it exists so the GUI and its tests have something
    with realistic *shape and size* to draw.
    """
    if n_channels < 1 or n_samples < 1:
        raise ValueError(
            f"n_channels/n_samples must be >= 1 (got {n_channels}, {n_samples})"
        )
    distance = sensor1_x + interval * np.arange(n_channels, dtype=float)
    offsets = np.abs(distance - source)
    t = np.arange(n_samples, dtype=float) / fs

    values = np.zeros((n_channels, n_samples), dtype=float)
    for order, velocity in enumerate(velocities):
        arrival = offsets / velocity
        # Ricker wavelet, evaluated on the whole (ch, sample) grid at once.
        tau = t[None, :] - arrival[:, None]
        a = (np.pi * peak_frequency * tau) ** 2
        wavelet = (1.0 - 2.0 * a) * np.exp(-a)
        amplitude = (0.7**order) / (1.0 + offsets[:, None] / max(interval, 1e-9) * 0.05)
        values += amplitude * wavelet

    if noise:
        rng = np.random.default_rng(seed)
        values += noise * rng.standard_normal(values.shape)

    return SyntheticShot(
        y=values,
        fs=fs,
        interval=interval,
        sensor1_x=sensor1_x,
        source=source,
        distance=distance,
        name=name,
    )


def synthetic_geometry(shot: SyntheticShot) -> SensorGeometry:
    """``SensorGeometry`` for a generated shot.

    ``horizontal="s"``: the generator only produces an along-line
    ``distance``, exactly like the real npz files
    (specs/ui/sensor_geometry_schema.md §2 "npzから" — no ``x_distance``,
    so the arc-length branch), and §1 forbids passing one off as the other.
    """
    x_values = np.asarray(shot.distance, dtype=float)
    return SensorGeometry(
        coordinate_system=CoordinateSystem(
            horizontal="s", vertical="elevation", datum=None, unit="m"
        ),
        channels=Channels(
            count=int(x_values.shape[0]),
            index_base=1,
            axis="y",
            x=x_values.tolist(),
            z=None,
            s=x_values.tolist(),
            labels=None,
        ),
        source=Source(x=None, z=None, s=shot.source),
        spacing=Spacing(sensor1_x=shot.sensor1_x, interval=shot.interval),
        provenance=Provenance(origin="manual", is_fallback=False, path=None),
    )


class SyntheticShotDataRef:
    """``ShotDataRef`` over :func:`generate_synthetic_shot`."""

    def __init__(self, *, name: str = "synthetic", **kwargs: Any) -> None:
        self._kwargs = dict(kwargs, name=name)
        self._shot: SyntheticShot | None = None
        self.name = name

    def fingerprint(self) -> str:
        payload = "|".join(f"{k}={self._kwargs[k]!r}" for k in sorted(self._kwargs))
        return "synthetic:" + hashlib.sha1(payload.encode("utf-8")).hexdigest()

    def load(self) -> SyntheticShot:
        if self._shot is None:
            self._shot = generate_synthetic_shot(**self._kwargs)
        # The engine caches op *outputs*, and ops deepcopy their input — but
        # the lane root is handed out raw, so copy here too rather than
        # letting a caller mutate the memoized shot.
        return copy.deepcopy(self._shot)

    @property
    def geometry(self) -> SensorGeometry | None:
        if self._shot is None:
            self._shot = generate_synthetic_shot(**self._kwargs)
        return synthetic_geometry(self._shot)

    # -- valid axes (v6 p.1, 仕様確認事項(6)) ---------------------------
    @property
    def valid_axes(self) -> tuple[str, ...]:
        """描ける軸 —— 合成ショットは ``y`` だけ。

        ``geometry`` と同じく、生成済みの ``_shot`` を使い回すので
        2 回目の呼び出しでは何も生成しない。
        """
        if self._shot is None:
            self._shot = generate_synthetic_shot(**self._kwargs)
        return valid_axes_of(self._shot)

    @property
    def known_valid_axes(self) -> tuple[str, ...] | None:
        """既に判っている :attr:`valid_axes`、まだなら ``None``。

        ``GridStackView.rebuild()`` 用の「**絶対に読みに行かない**」口。
        なぜ 2 つ口が要るかは :class:`NpzShotDataRef` の同名プロパティを
        参照 —— 合成ショットにも同じ形を持たせておくのは、ヘッダ側が
        ref の種類で分岐しなくて済むようにするためである。
        """
        if self._shot is None:
            return None
        return valid_axes_of(self._shot)


class NpzShotDataRef:
    """``ShotDataRef`` over one real ``.npz`` (or ``.sg2``) file."""

    def __init__(
        self,
        path: str,
        *,
        datasheet_path: str | None = None,
        obs_id: str | None = None,
    ) -> None:
        self.path = str(path)
        self.datasheet_path = datasheet_path
        self.obs_id = obs_id
        """seg2 のサイドカー生成用 (plan50 T2)。**fingerprint には含めない**:
        datasheet は読込経路の入力でしかなく、データ内容の同一性は
        path + mtime + size が表す。含めるとキャッシュが全て無効になる。"""
        self.name = os.path.splitext(os.path.basename(self.path))[0]
        self._derived: tuple[SensorGeometry | None, tuple[str, ...]] | None = None
        """``(geometry, valid_axes)``: **1 回の** ``load()`` で両方を埋める。

        以前は ``geometry`` だけを遅延キャッシュしていた。v6 p.1 が
        ``valid_axes`` も要求するが、別々に持つと 1 列につき npz を
        2 回開くことになる (実測: ``geometry`` に触ると ``load()`` が
        ちょうど 1 回走る) —— 24×16384 を 2 度読む理由は無い。
        """
        self._axes_failed = False
        """壊れた npz で ``valid_axes`` が諦めたか (再挑戦しないため)。"""

    def fingerprint(self) -> str:
        """Path + mtime + size.

        ``ShotDataRef.fingerprint`` must change whenever the referenced
        content would; hashing the file itself would be the exact answer
        but costs a full read of a 24×16384 (or 96×11999) array on every
        re-execution, so file identity + mtime + size is the pragmatic
        stand-in. Editing a shot in place without changing size *and*
        keeping the mtime would fool it; nothing in this application does
        that (npz writes go through ``TraceEditor.save``'s tmp +
        ``os.replace``, which always moves the mtime).
        """
        try:
            stat = os.stat(self.path)
            token = f"{self.path}:{stat.st_mtime_ns}:{stat.st_size}"
        except OSError:
            token = self.path
        return "npz:" + hashlib.sha1(token.encode("utf-8")).hexdigest()

    def load(self) -> Any:
        from src.processor.single_processor import SingleProcesser

        data = SingleProcesser(
            self.path, datasheet_path=self.datasheet_path, obs_id=self.obs_id
        )
        # 仮の位置 (震源 0 m・間隔 1 m) のデータは画面に出さない。開くときの検査
        # (datasheet_preflight) の後に .json や datasheet が無くなった場合の備え。
        if getattr(data, "metadata_is_fallback", False):
            raise ValueError(
                f"{os.path.basename(self.path)} の位置情報を読めません。"
                "サイドカー JSON が無く、datasheet からも作れませんでした。"
                "この列を削除し、データシートを設定してからデータを開き直してください。"
            )
        # 読込時に常に距離順へ並べる (ツールの「距離順ソート」ブロックの代わり)。
        # geometry もこの並びから作られるので、波形・ch 番号・位置が揃う。
        data.sort_distance()
        return data

    def _derive(self) -> tuple[SensorGeometry | None, tuple[str, ...]]:
        """``geometry`` と ``valid_axes`` を 1 回の ``load()`` で埋める。

        例外は**握り潰さない**: ``geometry`` は以前から壊れたファイルで
        送出する契約で、それを変えるのはこのプロンプトの仕事ではない。
        「例外を投げない」のは :attr:`valid_axes` 側の約束である。
        """
        if self._derived is None:
            from src.seisbricks.adapters.geometry_bridge import (
                from_single_processer,
            )

            data = self.load()
            self._derived = (from_single_processer(data), valid_axes_of(data))
        return self._derived

    @property
    def geometry(self) -> SensorGeometry | None:
        return self._derive()[0]

    # -- valid axes (v6 p.1, 仕様確認事項(1)(6)) ------------------------
    @property
    def valid_axes(self) -> tuple[str, ...]:
        """このデータが実際に描ける軸。読めなければ ``()``。

        **例外を投げない。** 壊れた npz が列に 1 本混ざっているだけで
        GUI が落ちてはいけないし、「軸が読めない」ことは
        ``()`` = ⚠ として画面に出る方が、例外ダイアログより正確である。
        一度諦めたら再挑戦しない —— 再描画のたびに壊れたファイルを
        開き直すことになるため。
        """
        if self._axes_failed:
            return ()
        try:
            return self._derive()[1]
        except Exception:  # 壊れた npz / 消えたファイル / 読めない中身
            self._axes_failed = True
            return ()

    @property
    def known_valid_axes(self) -> tuple[str, ...] | None:
        """既に判っている :attr:`valid_axes`、まだなら ``None``。

        「まだ読んでいない」(``None``) と「読んだが 1 本も無い」(``()``)
        は**別の状態**であり、ヘッダはそれを別の絵で出す (空欄 / ⚠)。

        ``GridStackView.rebuild()`` は Document が変わるたびに走るので、
        そこから :attr:`valid_axes` を引くと**列を 25 本置いた瞬間に
        25 ファイルを開く**ことになる (v6 仕様確認事項(6))。この口は
        絶対に読みに行かない。実際の値は、その列が最初に実行された
        ときに ``Executor`` が ``lane.data.geometry`` へ触るのと同じ
        ``load()`` で埋まる。
        """
        if self._derived is not None:
            return self._derived[1]
        return () if self._axes_failed else None
