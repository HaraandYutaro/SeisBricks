"""Project save / restore (prompt6.md タスク7).

One JSON file holding the grid (lanes, rows, blocks, params), the folded
groups and their analyses, every expansion flag, and the ``AxisSpec``
ViewState. The acceptance condition is a *round trip that costs nothing*:
saving and reloading must produce identical fingerprints, so the reopened
project shows its results straight from cache instead of recomputing
(受け入れ条件 "保存→再読込で fingerprint が一致し再計算が走らない").

Two decisions make that work.

**``SensorGeometry`` is embedded, not referenced.**
specs/ui/sensor_geometry_schema.md §6 requires it, and the fingerprint
depends on it: a geometry re-derived from the npz at load time could differ
(a sidecar edited meanwhile, a file moved) and would silently invalidate
every cached result. The saved geometry is therefore authoritative for the
restored lane, and the underlying file is only read for waveform values.

**``AxisSpec`` is saved but kept off the DAG.** See ``app/view_state.py``.

Lane data is stored as a tagged descriptor rather than a pickle:
``{"kind": "npz", "path": ...}`` or ``{"kind": "synthetic", "kwargs": ...}``.
Restoring an unknown kind produces a :class:`MissingShotDataRef` — the
project still opens, the lane says why it is empty, and nothing raises
during load. Losing one file must not cost the user the whole project.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any

from src.seisbricks.app.document import Document
from src.seisbricks.app.view_state import ViewState
from src.seisbricks.core.model.geometry import SensorGeometry
from src.seisbricks.core.model.grid import Block, Grid, Lane, Row
from src.seisbricks.core.model.group import (
    AnalysisBlock,
    GroupLane,
    PortBinding,
    Stage,
)
from src.seisbricks.core.model.ids import BlockId, LaneId

SCHEMA_VERSION = "seisbricks_project/1.0"
LEGACY_SCHEMA_VERSIONS = frozenset({"seismo_studio_project/1.0"})
"""Tags written before the SeisBricks rename. The layout is identical, so
they load as-is and are saved back under :data:`SCHEMA_VERSION`."""

LEGACY_OP_IDS: dict[str, str] = {
    "core_bridge.zerofill": "core_bridge.mute_initial",
}
"""旧 op_id -> 正規 op_id。改名前に保存された block を読込時に読み替え、
次回保存で正規 op_id に書き戻す (group 側は ``LEGACY_GROUP_OP_ALIASES``)。"""


def _canonical_op_id(op_id: str) -> str:
    return LEGACY_OP_IDS.get(op_id, op_id)


# ---------------------------------------------------------------- refs


class MissingShotDataRef:
    """Stand-in for lane data the project file could not restore.

    Satisfies ``ShotDataRef`` so the rest of the application does not need
    a special case: it fingerprints deterministically (from the descriptor
    that failed, so it stays stable across reloads) and raises only if
    something actually tries to *read* it.
    """

    def __init__(self, descriptor: dict[str, Any], reason: str) -> None:
        self.descriptor = dict(descriptor)
        self.reason = reason
        self.name = str(descriptor.get("name") or "(missing)")
        self._geometry: SensorGeometry | None = None

    def fingerprint(self) -> str:
        return "missing:" + json.dumps(self.descriptor, sort_keys=True)

    def load(self) -> Any:
        raise FileNotFoundError(
            f"データを復元できません ({self.name}): {self.reason}"
        )

    @property
    def geometry(self) -> SensorGeometry | None:
        return self._geometry


class RestoredGeometryRef:
    """Wraps a restored ref so the *saved* geometry wins over a re-derived one.

    Without this the reopened project would ask ``NpzShotDataRef`` to build
    a ``SensorGeometry`` from the file again. That is a second source of
    truth for something already in the project file, and any drift between
    them changes ``geometry_fp`` and re-runs the whole chain — precisely
    what the round-trip acceptance condition forbids.
    """

    def __init__(self, inner: Any, geometry: SensorGeometry | None) -> None:
        self._inner = inner
        self._geometry = geometry
        self.name = getattr(inner, "name", "")

    def fingerprint(self) -> str:
        return self._inner.fingerprint()

    def load(self) -> Any:
        return self._inner.load()

    @property
    def geometry(self) -> SensorGeometry | None:
        return self._geometry

    # ``valid_axes`` は保存されない (v6 p.1): geometry と違って
    # プロジェクトファイルの中に第 2 の真実を作る理由が無く、npz を
    # 読めば必ず同じ答えが出る。包んだ ref にそのまま委譲する ——
    # 転送しないと、開き直したプロジェクトだけチップが出なくなる。
    @property
    def valid_axes(self) -> tuple[str, ...]:
        axes = getattr(self._inner, "valid_axes", None)
        return () if axes is None else tuple(axes)

    @property
    def known_valid_axes(self) -> tuple[str, ...] | None:
        axes = getattr(self._inner, "known_valid_axes", None)
        return None if axes is None else tuple(axes)

    @property
    def inner(self) -> Any:
        return self._inner


def describe_ref(ref: Any) -> dict[str, Any]:
    """Serialize a ``ShotDataRef`` to a tagged descriptor."""
    ref = getattr(ref, "inner", ref)
    kind = type(ref).__name__
    if kind == "NpzShotDataRef":
        return {"kind": "npz", "path": ref.path, "name": ref.name}
    if kind == "SyntheticShotDataRef":
        return {
            "kind": "synthetic",
            "name": ref.name,
            "kwargs": _jsonable(dict(getattr(ref, "_kwargs", {}))),
        }
    if kind == "MissingShotDataRef":
        return dict(ref.descriptor)
    # 未知の ref: 少なくとも名前と fingerprint は残し、復元時に理由を出す。
    return {
        "kind": "unknown",
        "type": kind,
        "name": str(getattr(ref, "name", "")),
        "fingerprint": str(ref.fingerprint()),
    }


def restore_ref(descriptor: dict[str, Any], geometry: SensorGeometry | None) -> Any:
    kind = descriptor.get("kind")
    try:
        if kind == "npz":
            from src.seisbricks.adapters.shot_data import NpzShotDataRef

            return RestoredGeometryRef(NpzShotDataRef(descriptor["path"]), geometry)
        if kind == "synthetic":
            from src.seisbricks.adapters.shot_data import SyntheticShotDataRef

            kwargs = dict(descriptor.get("kwargs") or {})
            kwargs.setdefault("name", descriptor.get("name", "synthetic"))
            return RestoredGeometryRef(SyntheticShotDataRef(**kwargs), geometry)
    except Exception as error:  # noqa: BLE001 - 1 列の失敗で全体を落とさない
        return MissingShotDataRef(descriptor, f"{type(error).__name__}: {error}")
    return MissingShotDataRef(descriptor, f"未対応のデータ種別: {kind!r}")


# ---------------------------------------------------------------- project


@dataclass
class Project:
    """A document plus its view state, as one saveable unit."""

    document: Document
    view_state: ViewState = field(default_factory=ViewState)


def to_dict(document: Document, view_state: ViewState | None = None) -> dict[str, Any]:
    return {
        "_schema_version": SCHEMA_VERSION,
        "grid": _grid_to_dict(document.grid),
        "view_state": (view_state or ViewState()).to_dict(),
    }


def from_dict(payload: dict[str, Any]) -> Project:
    version = payload.get("_schema_version")
    if version != SCHEMA_VERSION and version not in LEGACY_SCHEMA_VERSIONS:
        raise ValueError(
            f"未対応のプロジェクト形式です: {version!r} "
            f"(対応: {SCHEMA_VERSION!r})"
        )
    document = Document(_grid_from_dict(payload.get("grid") or {}))
    view_state = ViewState.from_dict(payload.get("view_state") or {})
    return Project(document=document, view_state=view_state)


def save(path: str, document: Document, view_state: ViewState | None = None) -> str:
    """Atomic write (tmp file + ``os.replace``), like ``TraceEditor.save``.

    A half-written project file is worse than no project file: the user
    would open it, see a truncated grid, and have no way back.
    """
    payload = to_dict(document, view_state)
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    handle, tmp_path = tempfile.mkstemp(suffix=".json", dir=directory)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=False)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return path


def load(path: str) -> Project:
    with open(path, encoding="utf-8") as stream:
        return from_dict(json.load(stream))


# ---------------------------------------------------------------- grid


def _grid_to_dict(grid: Grid) -> dict[str, Any]:
    return {
        "lanes": [
            {
                "id": str(lane.id),
                "order": lane.order,
                "data": describe_ref(lane.data),
                # schema §6: SensorGeometry はそのまま埋め込む (別ファイルにしない)
                "geometry": _geometry_to_dict(lane.data.geometry),
            }
            for lane in sorted(grid.lanes, key=lambda lane: lane.order)
        ],
        "rows": [
            {
                "index": row.index,
                "blocks": [
                    {
                        "id": str(block.id),
                        "op_id": block.op_id,
                        "params": _jsonable(block.params),
                        "span": sorted(str(lane_id) for lane_id in block.span),
                    }
                    for block in row.blocks
                ],
            }
            for row in sorted(grid.rows, key=lambda row: row.index)
        ],
        "group_lanes": [
            {
                "id": str(group.id),
                "name": group.name,
                "order": group.order,
                "expanded": group.expanded,
                "child": _grid_to_dict(group.child),
                "analyses": [_analysis_to_dict(block) for block in group.analyses],
            }
            for group in sorted(grid.group_lanes, key=lambda group: group.order)
        ],
    }


def _grid_from_dict(payload: dict[str, Any]) -> Grid:
    lanes = [
        Lane(
            id=LaneId(str(entry["id"])),
            data=restore_ref(
                dict(entry.get("data") or {}), _geometry_from_dict(entry.get("geometry"))
            ),
            order=int(entry.get("order", index)),
        )
        for index, entry in enumerate(payload.get("lanes") or [])
    ]
    rows = [
        Row(
            index=int(entry["index"]),
            blocks=[
                Block(
                    id=BlockId(str(block["id"])),
                    op_id=_canonical_op_id(str(block["op_id"])),
                    params=dict(block.get("params") or {}),
                    span={LaneId(str(lane_id)) for lane_id in block.get("span") or []},
                )
                for block in entry.get("blocks") or []
            ],
        )
        for entry in payload.get("rows") or []
    ]
    groups = [
        GroupLane(
            id=LaneId(str(entry["id"])),
            name=str(entry.get("name", "")),
            child=_grid_from_dict(entry.get("child") or {}),
            order=int(entry.get("order", 0)),
            expanded=bool(entry.get("expanded", False)),
            analyses=[
                _analysis_from_dict(block) for block in entry.get("analyses") or []
            ],
        )
        for entry in payload.get("group_lanes") or []
    ]
    return Grid(lanes=lanes, rows=rows, group_lanes=groups)


def _analysis_to_dict(block: AnalysisBlock) -> dict[str, Any]:
    return {
        "id": str(block.id),
        "op_id": block.op_id,
        "params": _jsonable(block.params),
        "expanded": block.expanded,
        "input_ports": {
            port: {
                "source_kind": binding.source_kind,
                "source_id": binding.source_id,
                "data_type": binding.data_type,
            }
            for port, binding in sorted(block.input_ports.items())
        },
        "stages": [
            {
                "id": stage.id,
                "op_id": stage.op_id,
                "display_name": stage.display_name,
                "params": _jsonable(stage.params),
                # override は lane id 順に固定して書く: dict の挿入順が
                # fingerprint を動かさないようにするため (group_executor の
                # _overrides_key と同じ規則)。
                "overrides": {
                    str(lane_id): _jsonable(stage.overrides[lane_id])
                    for lane_id in sorted(stage.overrides, key=str)
                },
            }
            for stage in block.stages
        ],
    }


def _analysis_from_dict(payload: dict[str, Any]) -> AnalysisBlock:
    return AnalysisBlock(
        id=BlockId(str(payload["id"])),
        op_id=str(payload["op_id"]),
        params=dict(payload.get("params") or {}),
        expanded=bool(payload.get("expanded", False)),
        input_ports={
            port: PortBinding(
                source_kind=binding["source_kind"],
                source_id=str(binding["source_id"]),
                data_type=str(binding["data_type"]),
            )
            for port, binding in (payload.get("input_ports") or {}).items()
        },
        stages=[
            Stage(
                id=str(stage["id"]),
                op_id=str(stage.get("op_id", "")),
                display_name=str(stage.get("display_name", "")),
                params=dict(stage.get("params") or {}),
                overrides={
                    LaneId(str(lane_id)): dict(patch)
                    for lane_id, patch in (stage.get("overrides") or {}).items()
                },
            )
            for stage in payload.get("stages") or []
        ],
    )


def _geometry_to_dict(geometry: SensorGeometry | None) -> dict[str, Any] | None:
    if geometry is None:
        return None
    return geometry.model_dump(mode="json", by_alias=True)


def _geometry_from_dict(payload: Any) -> SensorGeometry | None:
    if not payload:
        return None
    return SensorGeometry.model_validate(payload)


def _jsonable(value: Any) -> Any:
    """numpy arrays/scalars -> plain JSON, recursively.

    Manual picks arrive as ``np.ndarray`` (``FirstBreakPickResult``'s
    convention), and NaN survives ``json.dump``/``json.load`` as
    ``NaN``/``float('nan')`` — the invalid marker therefore round-trips
    without a separate encoding.
    """
    tolist = getattr(value, "tolist", None)
    if callable(tolist) and not isinstance(value, (str, bytes)):
        return tolist()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value
