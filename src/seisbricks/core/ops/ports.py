"""Typed connections between Group tools (prompt6.md タスク6, p.70-72).

``Seismo_UI.pdf`` p.70 wants a tomography result usable as another
analysis's input, and p.71-72 says the *wrong* wiring must raise a
**Caution** and **not kill the analysis** — the op continues with the
fallback it declares ("Reflection には均質地盤モデルを用います").

That splits cleanly into three things, all of which live here because none
of them needs Qt or the engine:

``DataType``
    What flows along a connection. A closed vocabulary on purpose: the
    check is "does the producer's type satisfy this port", and an open
    string space would make every typo silently pass.

``PortSpec``
    One input port of a Group tool: which types it accepts, whether it
    needs a ``SensorGeometry``, and what the op falls back to when the
    check fails. ``fallback`` is *the op's own* declaration (prompt6.md
    前提コンテキスト: "op が宣言する fallback"), never invented here.

``Caution``
    A non-fatal finding. ``check_connection`` returns a list of them; an
    empty list means the wiring is clean. Nothing in this module raises —
    raising is exactly the "kill" behaviour p.72 rules out.

Geometry cautions (prompt6.md タスク6 second bullet) are the same shape:
a geometry-dependent port fed data whose ``SensorGeometry`` is ``None`` or
whose ``provenance.is_fallback`` is true is reported, not refused.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from src.seisbricks.core.model.geometry import SensorGeometry

DataType = Literal[
    "shot_gather",
    "cmp_gather",
    "dispersion_curve",
    "reflection_section",
    "ground_model",
    "image",
]
"""What one connection carries.

``shot_gather``       per-shot waveforms — what a GroupLane produces
``cmp_gather``        CMP-sorted gather (``GroupProcesser.cmp_gathering``)
``dispersion_curve``  f-c spectrum / picked curve (``dispersion_curve``)
``reflection_section``NMO / migration output (時間 or 深度断面)
``ground_model``      ``GroundModel`` (p.69 の統一 output 形式)
``image``             a rendered distribution, not re-inputtable as data
"""

Severity = Literal["caution", "info"]

CautionKind = Literal["type_mismatch", "missing_geometry", "fallback_geometry", "cycle"]


@dataclass(frozen=True)
class FallbackSpec:
    """What an op does instead when a port's input is unusable (p.72)."""

    strategy: str
    """Machine-readable id, e.g. ``"homogeneous_ground_model"``."""

    message: str
    """The Japanese sentence the CautionBanner shows (p.72 の文面)."""


@dataclass(frozen=True)
class PortSpec:
    """One declared input port of a Group tool."""

    name: str
    accepts: tuple[DataType, ...]
    requires_geometry: bool = False
    required: bool = True
    fallback: FallbackSpec | None = None

    def accepts_type(self, data_type: str) -> bool:
        return data_type in self.accepts


@dataclass(frozen=True)
class Caution:
    """One non-fatal finding about a connection (p.72 の Caution)."""

    kind: CautionKind
    port: str
    message: str
    fallback: FallbackSpec | None = None
    severity: Severity = "caution"

    @property
    def text(self) -> str:
        """The banner line: the finding, then what happens instead."""
        if self.fallback is None:
            return self.message
        return f"{self.message} {self.fallback.message}"


@dataclass
class ConnectionReport:
    """Every finding for one AnalysisBlock's inputs, plus the fallbacks."""

    cautions: list[Caution] = field(default_factory=list)
    fallbacks: dict[str, FallbackSpec] = field(default_factory=dict)
    """port name -> the fallback that will actually be used."""

    @property
    def ok(self) -> bool:
        return not self.cautions

    def add(self, caution: Caution) -> None:
        self.cautions.append(caution)
        if caution.fallback is not None:
            self.fallbacks[caution.port] = caution.fallback

    def texts(self) -> list[str]:
        return [caution.text for caution in self.cautions]


def check_connection(
    port: PortSpec,
    *,
    data_type: str | None,
    geometry: SensorGeometry | None = None,
    source_label: str = "上流",
) -> list[Caution]:
    """Check one wired port. Returns findings; never raises (p.72)."""
    cautions: list[Caution] = []

    if data_type is None:
        if port.required:
            cautions.append(
                Caution(
                    kind="type_mismatch",
                    port=port.name,
                    message=(
                        f"入力ポート「{port.name}」に接続がありません"
                        f"(必要な型: {'/'.join(port.accepts)})。"
                    ),
                    fallback=port.fallback,
                )
            )
        return cautions

    if not port.accepts_type(data_type):
        cautions.append(
            Caution(
                kind="type_mismatch",
                port=port.name,
                message=(
                    f"入力ポート「{port.name}」に {source_label} の "
                    f"{data_type} は使えません"
                    f"(受け付ける型: {'/'.join(port.accepts)})。"
                ),
                fallback=port.fallback,
            )
        )
        # 型が合っていない時点で幾何の話は無意味なので、ここで打ち切る。
        return cautions

    if port.requires_geometry:
        if geometry is None:
            cautions.append(
                Caution(
                    kind="missing_geometry",
                    port=port.name,
                    message=(
                        f"入力ポート「{port.name}」のデータにセンサー位置"
                        f"(SensorGeometry)がありません。"
                    ),
                    fallback=port.fallback,
                )
            )
        elif geometry.provenance.is_fallback:
            cautions.append(
                Caution(
                    kind="fallback_geometry",
                    port=port.name,
                    message=(
                        f"入力ポート「{port.name}」のセンサー位置は既定値からの"
                        f"フォールバック(provenance.is_fallback)です。"
                    ),
                    fallback=port.fallback,
                )
            )

    return cautions
