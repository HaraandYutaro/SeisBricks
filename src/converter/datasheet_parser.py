#! /usr/bin/python3
"""
Datasheet parser for the canonical seismic-survey Excel workbook.

This module is the dedicated **datasheet parsing layer** introduced as
Slice 2 of the SEG-2 / JSON sidecar input refactor (see
the repository's AI-refactor rules, §3 and §6). Its sole responsibility is
to read a survey datasheet workbook and turn one observation row into a
normalized in-memory record.

A ``.csv`` path is read as the template layout with one file per sheet: the
given file is ``Parameters`` and the optional sheets are the files next to it
(:func:`datasheet_files`).

Two layouts are recognised (``docs/datasheet_guide_free.md`` of the repository):

- **template** (``sample_data/datasheet/datasheet.xlsx``, 2026-10-18): a
  ``Parameters`` sheet plus optional ``distance`` / ``z_distance`` /
  ``source_x`` sheets. Rows 1-2 of every sheet are explanations; the header
  row is the first row whose first cell is ``No``. Per-receiver values are
  indexed by **receiver number** (``ch1`` = the first receiver of every
  component) and expanded here onto each component's channel range.
- **legacy** (``Sheet1`` + optional per-channel sheets, described below).
  A legacy workbook with a ``source`` sheet (amenomiya type) reads that
  sheet as ``source`` (arc length) and ``Sheet1``'s ``起振位置x`` as
  ``source_x`` (horizontal) — user decision 2026-10-18.

This module:

- never modifies the Excel workbook (opened with ``read_only=True``,
  no ``save()`` is ever called)
- never reads or writes ``.sg2`` files
- never produces JSON sidecars or NPZ snapshots
- never touches ``SingleProcesser`` or any plotting code

The workbook must contain ``Sheet1`` and may contain three per-channel
sheets (canonical data-parameter vocabulary §1 / prompt_mig4 R6):

- ``Sheet1``      survey-/acquisition-level metadata, keyed by ``No``
- ``distance``    (optional) per-channel arc-length (along-line)
  coordinates [m], in the same system as ``source`` / ``sensor1``.
  When absent, downstream consumers derive ``sensor1 + i*interval``.
- ``x_distance``  (optional) per-channel horizontal coordinates [m].
  When absent, consumers use ``distance`` in its place.
- ``z_distance``  (optional) per-channel absolute elevation [m], up is
  positive. When absent, consumers treat the line as flat.

A per-channel sheet that is missing, has no row for the observation id,
or has an all-empty row for it yields ``None`` for that field.

``Sheet1`` columns are bound through :data:`_HDR_ALIASES`: the canonical
(English) header is the primary name and the legacy Japanese header is an
alias, so existing workbooks keep loading. ``No`` / ``source`` are the
required columns; ``Num_sensor`` is optional and derived from the channel
ranges (2026-10-18). Receiver positions need either
``interval`` & ``sensor1`` or a ``distance`` row (§2 rule 3). The legacy
``起振位置x`` column is read as the **arc-length** source position
(user decision Q7, 2026-10-17).

Public entry points:

- :func:`load_datasheet`  — open the workbook, scan all rows, return a
  fully-loaded :class:`DatasheetIndex` (the workbook handle is closed
  before returning).
- :func:`get_record`      — pull one normalized
  :class:`NormalizedMetadata` record out of the index by observation id.

Design boundaries for this slice (intentionally narrow):

- Column binding is by **header name only** (never positional indices).
  A canonical name and one of its aliases in the same sheet is an error.
- Schema mismatches fail loudly with human-readable :class:`ValueError`
  messages that include sheet name, row number, and observation id.
- Cross-checks against ``SEG2Reader.get_max_ch()`` are explicitly
  out-of-scope for this slice (deferred to the dataset-loader slice).
- The legacy ``Sheet1.x_chN`` columns are intentionally not consumed
  here; the canonical x-distance source is the ``x_distance`` sheet.
"""

from __future__ import annotations

import csv
import io
import logging
import re
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional, Tuple, Union

import openpyxl as xl

from src.io.params import MISSING_GEOMETRY_MESSAGE

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Canonical workbook schema (frozen for this phase).
# ---------------------------------------------------------------------------

_SHEET_META: str = "Sheet1"
# Optional per-channel sheets. Intentionally NOT underscored, per project spec.
_SHEET_Z: str = "z_distance"
_SHEET_X: str = "x_distance"
_SHEET_DISTANCE: str = "distance"
# Template layout (sample_data/datasheet/datasheet.xlsx).
_SHEET_PARAMETERS: str = "Parameters"
_SHEET_SOURCE_XZ: str = "source_x"
# Legacy amenomiya-type workbooks carry the arc-length source here.
_SHEET_LEGACY_SOURCE: str = "source"
# CSV input: one file per template sheet, "<stem>_<sheet>.csv".
_CSV_SUFFIX: str = ".csv"
_CSV_OPTIONAL_SHEETS: Tuple[str, ...] = (_SHEET_DISTANCE, _SHEET_Z, _SHEET_SOURCE_XZ)
# Excel's "CSV UTF-8" writes a BOM; its plain "CSV" on Japanese Windows is cp932.
_CSV_ENCODINGS: Tuple[str, ...] = ("utf-8-sig", "cp932")
# How far down to look for a sheet's ``No`` header row.
_HEADER_SEARCH_ROWS: int = 10

# Canonical Sheet1 header names (prompt_mig4 R6).
_HDR_NO: str = "No"
_HDR_SHOT_METHOD: str = "shot"
_HDR_CONDITION: str = "condition"
_HDR_EXCDISTANCE: str = "excdistance"
_HDR_SOURCE: str = "source"
_HDR_SOURCE_X: str = "source_x"
_HDR_SOURCE_Z: str = "source_z"
_HDR_SENSOR1: str = "sensor1"
_HDR_INTERVAL: str = "interval"
_HDR_NUM_SENSOR: str = "Num_sensor"
_HDR_X_CHS: str = "x_chs"
_HDR_Y_CHS: str = "y_chs"
_HDR_Z_CHS: str = "z_chs"
_HDR_X_REVERSE: str = "x_reverse"
_HDR_Y_REVERSE: str = "y_reverse"
_HDR_Z_REVERSE: str = "z_reverse"
_HDR_UNIT: str = "unit"
_HDR_FS: str = "fs"

# Canonical name -> accepted header strings (canonical first, then the
# legacy Japanese headers of the old Sheet1 workbooks; "source(m)" is the
# template header of sample_data/datasheet/datasheet.xlsx).
# ``excdistance`` has no canonical header: the column is retired
# (00_vocabulary.md §1.3) and is only read from legacy workbooks.
_HDR_ALIASES: Dict[str, Tuple[str, ...]] = {
    _HDR_NO: ("No",),
    _HDR_SHOT_METHOD: ("shot", "起振方法"),
    _HDR_CONDITION: ("condition", "側線条件"),
    _HDR_EXCDISTANCE: ("起振点とセンサー1との距離(センサーの並ぶ方向が正)",),
    _HDR_SOURCE: ("source", "source(m)", "起振位置x"),
    _HDR_SOURCE_X: ("source_x",),
    _HDR_SOURCE_Z: ("source_z",),
    _HDR_SENSOR1: ("sensor1", "x(sensor1)"),
    _HDR_INTERVAL: ("interval", "間隔"),
    _HDR_NUM_SENSOR: ("Num_sensor", "センサー数"),
    _HDR_X_CHS: ("x_chs", "X方向のch"),
    _HDR_Y_CHS: ("y_chs", "Y方向のch"),
    _HDR_Z_CHS: ("z_chs", "Z方向のch"),
    _HDR_X_REVERSE: ("x_reverse", "X-反転"),
    _HDR_Y_REVERSE: ("y_reverse", "Y-反転"),
    _HDR_Z_REVERSE: ("z_reverse", "Z-反転"),
    _HDR_UNIT: ("unit",),
    _HDR_FS: ("fs",),
}

# Required Sheet1 columns, by canonical name.
_REQUIRED_META_HEADERS: Tuple[str, ...] = (
    _HDR_NO,
    _HDR_SOURCE,
)

# Required headers on the per-channel sheets (the join column).
_REQUIRED_DIST_HEADERS: Tuple[str, ...] = (_HDR_NO,)

# Per-channel column prefix on the distance / x_distance / z_distance sheets ("ch1", "ch2", ...).
_DIST_CHANNEL_PREFIX: str = "ch"


# ---------------------------------------------------------------------------
# Public data types.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NormalizedMetadata:
    """One observation's normalized metadata, parsed from the workbook.

    Field names follow the canonical vocabulary
    (canonical data-parameter vocabulary §1): ``source`` and
    ``sensor1`` are **arc-length** (along-line) coordinates, in the same
    system as ``distance``. ``source_x`` / ``source_z`` are the optional
    horizontal position / elevation of the source and are ``None`` unless
    the workbook gives them.

    Channel arrays (``distance`` / ``x_distance`` / ``z_distance``) are
    exposed as ``tuple[float, ...]`` so the record stays hashable and
    immutable. Each is optional (``None`` when its sheet or row is
    absent). They are indexed in **total-channel** space: a survey may
    record several components per physical sensor (e.g. 24 sensors x 2
    components Y+Z = 48 channels), so their length equals
    ``num_sensor * n_components`` (``n_components >= 1``) after
    validation in :func:`get_record`. For single-component sheets this
    reduces to ``num_sensor``.

    ``interval`` / ``sensor1`` may be ``None`` only when ``distance`` is
    given (§2 rule 3). Consumers derive ``sensor1 + i*interval`` when
    ``distance`` is ``None``.

    ``excdistance`` is kept only so legacy (schema ``"1.0"``) sidecars
    still load; it is never written to new sidecars.
    """

    obs_id: Any
    shot_method: Any
    condition: Any
    excdistance: Any
    source: float
    sensor1: Optional[float]
    interval: Optional[float]
    num_sensor: int
    x_chs_range: Any
    y_chs_range: Any
    z_chs_range: Any
    x_reverse: Any
    y_reverse: Any
    z_reverse: Any
    z_distance: Optional[Tuple[float, ...]] = None
    x_distance: Optional[Tuple[float, ...]] = None
    distance: Optional[Tuple[float, ...]] = None
    source_x: Optional[float] = None
    source_z: Optional[float] = None
    unit: Optional[str] = None
    fs: Optional[float] = None

    @property
    def total_channels(self) -> int:
        """Total-channel count (``num_sensor * n_components``).

        The length of the first given per-channel array (``z_distance``,
        ``x_distance``, ``distance``; :func:`get_record` guarantees they
        agree). When none is given, the last channel number of the channel
        ranges (at least ``num_sensor``).
        """
        for arr in (self.z_distance, self.x_distance, self.distance):
            if arr:
                return len(arr)
        return _total_channels(_axis_channels_of(self), int(self.num_sensor))


@dataclass(frozen=True)
class DatasheetIndex:
    """In-memory index built by :func:`load_datasheet`.

    All sheet contents needed to answer :func:`get_record` queries are
    pre-extracted into plain Python dicts, so the workbook handle is
    closed before this object is returned and no file I/O happens at
    lookup time.
    """

    path: Path
    # Observation key (str-normalized) -> {header_name: raw cell value}
    meta_records: Mapping[str, Mapping[str, Any]]
    # Observation key (str-normalized) -> per-channel z values (ch1, ch2, ...)
    z_records: Mapping[str, Tuple[float, ...]]
    # Observation key (str-normalized) -> per-channel x values (ch1, ch2, ...)
    x_records: Mapping[str, Tuple[float, ...]]
    # Optional per-channel ground-distance values, keyed the same way.
    # Empty when the workbook lacks a 'distance' sheet entirely.
    distance_records: Mapping[str, Tuple[float, ...]]
    # Source row numbers (1-based, including the header row) for error messages.
    meta_row_numbers: Mapping[str, int]
    z_row_numbers: Mapping[str, int]
    x_row_numbers: Mapping[str, int]
    distance_row_numbers: Mapping[str, int]
    # "legacy": per-channel arrays are in total-channel space.
    # "template": per-channel arrays are per receiver and are expanded onto
    # each component's channel range in get_record.
    layout: str = "legacy"


# ---------------------------------------------------------------------------
# Public API.
# ---------------------------------------------------------------------------


def datasheet_files(path: Union[str, Path]) -> Dict[str, Path]:
    """Sheet name -> existing file, for a datasheet given as CSV files.

    ``path`` is the ``Parameters`` file, named ``<stem>.csv`` or
    ``<stem>_Parameters.csv``. The optional sheets are ``<stem>_distance.csv``,
    ``<stem>_z_distance.csv`` and ``<stem>_source_x.csv`` in the same folder;
    those that do not exist are left out (= the sheet is absent).
    """
    path = Path(path)
    stem = path.stem.removesuffix(f"_{_SHEET_PARAMETERS}")
    files = {_SHEET_PARAMETERS: path}
    for sheet in _CSV_OPTIONAL_SHEETS:
        sibling = path.with_name(f"{stem}_{sheet}{path.suffix}")
        if sibling.is_file():
            files[sheet] = sibling
    return files


def load_datasheet(path: Union[str, Path]) -> DatasheetIndex:
    """Open the canonical workbook read-only and build a :class:`DatasheetIndex`.

    A ``.csv`` path is read as the template layout, one file per sheet
    (see :func:`datasheet_files`).

    The Excel workbook is opened with ``read_only=True, data_only=True``
    and closed before this function returns. The returned index holds
    only plain Python dicts, so no file handle is retained.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If a required sheet is missing, a required header is missing,
        a duplicate observation id is found, or any other schema
        violation is detected.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Datasheet not found: {path}")

    if path.suffix.lower() == _CSV_SUFFIX:
        wb: Any = _CsvBook(datasheet_files(path))
    else:
        wb = xl.load_workbook(path, read_only=True, data_only=True)
    try:
        layout = "template" if _SHEET_PARAMETERS in wb.sheetnames else "legacy"
        meta_sheet = _SHEET_PARAMETERS if layout == "template" else _SHEET_META
        if meta_sheet not in wb.sheetnames:
            raise ValueError(
                f"Datasheet '{path}' is missing required sheet "
                f"'{_SHEET_PARAMETERS}' (template) or '{_SHEET_META}' "
                f"(legacy). Found sheets: {wb.sheetnames}."
            )

        meta_records, meta_rows = _index_meta_sheet(
            wb[meta_sheet], path, _REQUIRED_META_HEADERS
        )

        if layout == "template":
            # source_x / source_z live on their own optional sheet.
            if _SHEET_SOURCE_XZ in wb.sheetnames:
                _merge_source_sheet(
                    meta_records, wb[_SHEET_SOURCE_XZ], path,
                    fields=(_HDR_SOURCE_X, _HDR_SOURCE_Z),
                )
        elif _SHEET_LEGACY_SOURCE in wb.sheetnames:
            # amenomiya type: the 'source' sheet is the arc-length source and
            # Sheet1's 起振位置x was the hand-computed horizontal position.
            _merge_legacy_source_sheet(
                meta_records, wb[_SHEET_LEGACY_SOURCE], path
            )

        # The per-channel sheets are optional (00_vocabulary.md §1.2).
        # When absent we expose empty maps so lookups simply find no row.
        def _optional_dist_sheet(name: str):
            if name not in wb.sheetnames:
                return {}, {}
            return _index_dist_sheet(wb[name], path, _REQUIRED_DIST_HEADERS)

        z_records, z_rows = _optional_dist_sheet(_SHEET_Z)
        # The template has no x_distance sheet: horizontal positions are
        # derived from distance and z_distance (src.io.params).
        x_records, x_rows = (
            ({}, {}) if layout == "template" else _optional_dist_sheet(_SHEET_X)
        )
        distance_records, distance_rows = _optional_dist_sheet(_SHEET_DISTANCE)
    finally:
        wb.close()

    return DatasheetIndex(
        path=path,
        meta_records=meta_records,
        z_records=z_records,
        x_records=x_records,
        distance_records=distance_records,
        meta_row_numbers=meta_rows,
        z_row_numbers=z_rows,
        x_row_numbers=x_rows,
        distance_row_numbers=distance_rows,
        layout=layout,
    )


def get_record(
    index: DatasheetIndex, obs_id: Union[int, str]
) -> NormalizedMetadata:
    """Return the :class:`NormalizedMetadata` for one observation id.

    The lookup key is str-normalized so ``891`` and ``"891"`` are
    treated as the same record. The per-channel arrays (``distance`` /
    ``x_distance`` / ``z_distance``) are optional; those that are given
    are indexed in total-channel space, so their length must be a
    positive integer multiple of ``Num_sensor`` (``num_sensor *
    n_components``) and they must agree with each other. Violations
    raise a :class:`ValueError` with sheet/row/observation context.

    Raises
    ------
    ValueError
        If the observation id is missing from ``Sheet1``, if
        ``Num_sensor`` is missing or non-integer, if ``source`` is empty
        or non-numeric, if neither ``interval`` & ``sensor1`` nor a
        ``distance`` row is given (00_vocabulary.md §2 rule 3), or if the
        given channel arrays are not a consistent positive multiple of
        ``Num_sensor``.
    """
    key = _obs_key(obs_id)
    if key is None:
        raise ValueError(
            f"Observation id must be a non-empty value, got {obs_id!r}."
        )

    meta_sheet = _SHEET_PARAMETERS if index.layout == "template" else _SHEET_META
    if key not in index.meta_records:
        raise ValueError(
            f"Observation id '{obs_id}' not found in sheet "
            f"'{meta_sheet}' of datasheet '{index.path}'."
        )

    meta_row_num = index.meta_row_numbers[key]
    meta = index.meta_records[key]

    # Channel ranges, 1-based, per component (only the non-empty ones).
    axis_channels: Dict[str, Tuple[int, ...]] = {}
    for axis, header in (("x", _HDR_X_CHS), ("y", _HDR_Y_CHS), ("z", _HDR_Z_CHS)):
        try:
            channels = _chs_indices(meta.get(header))
        except ValueError as exc:
            raise ValueError(
                f"Observation id '{obs_id}': '{header}' in sheet "
                f"'{meta_sheet}' row {meta_row_num} of datasheet "
                f"'{index.path}': {exc}"
            ) from exc
        if channels:
            axis_channels[axis] = channels

    # Num_sensor is optional (2026-10-18): the receivers per component are
    # the length of each channel range. When given, it must agree.
    counts = sorted({len(c) for c in axis_channels.values()})
    raw_num_sensor = meta.get(_HDR_NUM_SENSOR)
    if raw_num_sensor is None or (
        isinstance(raw_num_sensor, str) and not raw_num_sensor.strip()
    ):
        if not counts:
            raise ValueError(
                f"Observation id '{obs_id}': none of x_chs / y_chs / z_chs is "
                f"given in sheet '{meta_sheet}' row {meta_row_num} of "
                f"datasheet '{index.path}'; at least one component's channel "
                f"range is required (e.g. '1-24')."
            )
        if len(counts) > 1:
            raise ValueError(
                f"Observation id '{obs_id}': the channel ranges give different "
                f"receiver counts per component {dict((a, len(c)) for a, c in axis_channels.items())} "
                f"in sheet '{meta_sheet}' row {meta_row_num} of datasheet "
                f"'{index.path}'; every component must have the same number "
                f"of receivers."
            )
        num_sensor = counts[0]
    else:
        num_sensor = _coerce_num_sensor(
            raw_num_sensor,
            obs_id=obs_id,
            sheet=meta_sheet,
            row=meta_row_num,
            path=index.path,
        )
        if counts and counts != [num_sensor]:
            raise ValueError(
                f"Observation id '{obs_id}': '{_HDR_NUM_SENSOR}'={num_sensor} "
                f"disagrees with the channel ranges "
                f"{dict((a, len(c)) for a, c in axis_channels.items())} in sheet "
                f"'{meta_sheet}' row {meta_row_num} of datasheet '{index.path}'."
            )

    # A missing row and an all-empty row both mean "not given".
    def _channel_row(records, row_numbers):
        arr = records.get(key)
        if not arr:
            return None, None
        return arr, row_numbers[key]

    z_arr, z_row_num = _channel_row(index.z_records, index.z_row_numbers)
    x_arr, x_row_num = _channel_row(index.x_records, index.x_row_numbers)
    distance_arr, distance_row_num = _channel_row(
        index.distance_records, index.distance_row_numbers
    )

    # Per-receiver values -> total-channel space (the contract of
    # NormalizedMetadata / the sidecar JSON / dataset_loader). Each sheet is
    # handled on its own: one row may give 'distance' per channel and
    # 'z_distance' per receiver.
    z_arr, x_arr, distance_arr = (
        _to_total_channels(
            arr, axis_channels, num_sensor, layout=index.layout,
            obs_id=obs_id, sheet=sheet, row=row, path=index.path,
        )
        for arr, sheet, row in (
            (z_arr, _SHEET_Z, z_row_num),
            (x_arr, _SHEET_X, x_row_num),
            (distance_arr, _SHEET_DISTANCE, distance_row_num),
        )
    )

    # Per-channel arrays are indexed in total-channel space. A survey
    # may record several components per physical sensor (e.g. amenomiya:
    # 24 sensors x 2 components Y+Z = 48 channels), so the array length
    # is num_sensor * n_components (n_components >= 1). A length that is
    # not a positive multiple of num_sensor, or arrays whose lengths
    # disagree, indicates a genuine data-entry error.
    total_channels: Optional[int] = None
    total_sheet: Optional[str] = None
    total_row: Optional[int] = None
    for sheet, arr, row_num in (
        (_SHEET_Z, z_arr, z_row_num),
        (_SHEET_X, x_arr, x_row_num),
    ):
        if arr is None:
            continue
        if total_channels is None:
            if len(arr) % num_sensor != 0:
                raise ValueError(
                    f"Observation id '{obs_id}': sheet '{sheet}' row "
                    f"{row_num} provides {len(arr)} non-null channel "
                    f"values, which is not a positive multiple of "
                    f"'{_HDR_NUM_SENSOR}'={num_sensor} in sheet "
                    f"'{meta_sheet}' row {meta_row_num} of datasheet "
                    f"'{index.path}'."
                )
            total_channels, total_sheet, total_row = len(arr), sheet, row_num
        elif len(arr) != total_channels:
            raise ValueError(
                f"Observation id '{obs_id}': sheet '{sheet}' row "
                f"{row_num} provides {len(arr)} non-null channel "
                f"values, but sheet '{total_sheet}' row {total_row} "
                f"provides {total_channels}; the per-channel arrays must "
                f"share the same total-channel length in datasheet "
                f"'{index.path}'."
            )

    if distance_arr is not None:
        if total_channels is None:
            if len(distance_arr) % num_sensor != 0:
                raise ValueError(
                    f"Observation id '{obs_id}': sheet '{_SHEET_DISTANCE}' "
                    f"row {distance_row_num} provides {len(distance_arr)} "
                    f"non-null channel values, which is not a positive "
                    f"multiple of '{_HDR_NUM_SENSOR}'={num_sensor} in sheet "
                    f"'{meta_sheet}' row {meta_row_num} of datasheet "
                    f"'{index.path}'."
                )
        elif len(distance_arr) != total_channels:
            raise ValueError(
                f"Observation id '{obs_id}': sheet '{_SHEET_DISTANCE}' "
                f"row {distance_row_num} provides {len(distance_arr)} "
                f"non-null channel values, but the per-channel arrays "
                f"have total-channel length {total_channels} in "
                f"datasheet '{index.path}'."
            )

    def _float(name: str, *, required: bool = False) -> Optional[float]:
        return _coerce_float(
            meta.get(name),
            field=name,
            obs_id=obs_id,
            sheet=meta_sheet,
            row=meta_row_num,
            path=index.path,
            required=required,
        )

    source = _float(_HDR_SOURCE, required=True)
    sensor1 = _float(_HDR_SENSOR1)
    interval = _float(_HDR_INTERVAL)

    # 00_vocabulary.md §2 rule 3: interval & sensor1, or distance.
    if distance_arr is None and (interval is None or sensor1 is None):
        raise ValueError(
            f"Observation id '{obs_id}' (sheet '{meta_sheet}' row "
            f"{meta_row_num} of datasheet '{index.path}'): "
            f"{MISSING_GEOMETRY_MESSAGE}"
        )

    unit = meta.get(_HDR_UNIT)
    return NormalizedMetadata(
        obs_id=meta.get(_HDR_NO),
        shot_method=meta.get(_HDR_SHOT_METHOD),
        condition=meta.get(_HDR_CONDITION),
        excdistance=meta.get(_HDR_EXCDISTANCE),
        source=source,
        sensor1=sensor1,
        interval=interval,
        num_sensor=num_sensor,
        x_chs_range=meta.get(_HDR_X_CHS),
        y_chs_range=meta.get(_HDR_Y_CHS),
        z_chs_range=meta.get(_HDR_Z_CHS),
        x_reverse=meta.get(_HDR_X_REVERSE),
        y_reverse=meta.get(_HDR_Y_REVERSE),
        z_reverse=meta.get(_HDR_Z_REVERSE),
        z_distance=z_arr,
        x_distance=x_arr,
        distance=distance_arr,
        source_x=_float(_HDR_SOURCE_X),
        source_z=_float(_HDR_SOURCE_Z),
        unit=str(unit).strip() if unit is not None and str(unit).strip() else None,
        fs=_float(_HDR_FS),
    )


# ---------------------------------------------------------------------------
# Internal helpers.
# ---------------------------------------------------------------------------


_CSV_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")


def _csv_value(text: str) -> Any:
    """A CSV cell as openpyxl would return it: ``None`` / int / float / str.

    Integers with a leading zero stay strings (``"0568"`` is a label that
    must match the digits of the SEG-2 file name).
    """
    s = text.strip()
    if not s:
        return None
    if not _CSV_NUMBER.fullmatch(s):
        return s
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s) if str(int(s)) == s else s
    return float(s)


class _CsvSheet:
    """The part of an openpyxl worksheet this module uses, over one CSV file."""

    def __init__(self, title: str, path: Path) -> None:
        self.title = title
        raw = path.read_bytes()
        for encoding in _CSV_ENCODINGS:
            try:
                text = raw.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError(
                f"CSV datasheet '{path}' is neither UTF-8 nor Shift_JIS (cp932)."
            )
        self._rows = [
            tuple(_csv_value(cell) for cell in row)
            for row in csv.reader(io.StringIO(text, newline=""))
        ]

    def iter_rows(
        self, min_row: int = 1, max_row: Optional[int] = None, values_only: bool = True
    ) -> Iterator[Tuple[Any, ...]]:
        return iter(self._rows[min_row - 1 : max_row])


class _CsvBook:
    """The part of an openpyxl workbook this module uses, over CSV files."""

    def __init__(self, files: Mapping[str, Path]) -> None:
        self._sheets = {name: _CsvSheet(name, p) for name, p in files.items()}
        self.sheetnames = list(self._sheets)

    def __getitem__(self, name: str) -> _CsvSheet:
        return self._sheets[name]

    def close(self) -> None:
        """Nothing to close: the files are read in full."""


def _obs_key(value: Any) -> Optional[str]:
    """Normalize an observation id to a canonical string lookup key.

    - ``None`` and empty strings -> ``None`` (treated as "no key").
    - Plain integers and integer-valued floats -> their decimal string
      (so ``891`` and ``891.0`` and ``"891"`` all map to ``"891"``).
    - Strings -> stripped string.
    - Anything else -> ``str(value)``.
    """
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        return s if s else None
    if isinstance(value, bool):
        # bool is a subclass of int; keep an explicit branch for clarity.
        return str(int(value))
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value:  # NaN
            return None
        if value.is_integer():
            return str(int(value))
        return str(value)
    return str(value)


def _index_meta_sheet(
    ws: Any, path: Path, required_headers: Tuple[str, ...]
) -> Tuple[Dict[str, Mapping[str, Any]], Dict[str, int]]:
    """Scan ``Sheet1`` once and return (records, row_numbers) maps.

    ``records[obs_key]`` is a dict keyed by **canonical** header name
    (:data:`_HDR_ALIASES`) with the raw cell value for each recognized
    Sheet1 column; unrecognized columns are ignored.
    ``row_numbers[obs_key]`` is the 1-based row index in the source
    workbook (header row is row 1).
    """
    header_row_num = _find_header_row(ws)
    rows = ws.iter_rows(min_row=header_row_num, values_only=True)
    header = next(rows, None)
    if header is None:
        raise ValueError(
            f"Sheet '{ws.title}' in datasheet '{path}' is empty."
        )

    header_to_idx = _resolve_header_aliases(
        ws.title, _build_header_index(ws.title, header, path), path
    )
    _check_required_headers(ws.title, header_to_idx, required_headers, path)

    no_idx = header_to_idx[_HDR_NO]
    records: Dict[str, Mapping[str, Any]] = {}
    row_numbers: Dict[str, int] = {}

    for row_num, row in enumerate(rows, start=header_row_num + 1):
        if no_idx >= len(row):
            continue
        raw_no = row[no_idx]
        key = _obs_key(raw_no)
        if key is None:
            continue
        if key in records:
            raise ValueError(
                f"Sheet '{ws.title}' in datasheet '{path}' has a "
                f"duplicate observation id {raw_no!r} at row {row_num} "
                f"(already seen at row {row_numbers[key]})."
            )
        record: Dict[str, Any] = {}
        for header_name, idx in header_to_idx.items():
            record[header_name] = row[idx] if idx < len(row) else None
        records[key] = record
        row_numbers[key] = row_num

    return records, row_numbers


def _index_dist_sheet(
    ws: Any, path: Path, required_headers: Tuple[str, ...]
) -> Tuple[Dict[str, Tuple[float, ...]], Dict[str, int]]:
    """Scan a distance sheet once and return (channel_arrays, row_numbers).

    Channels are read as the contiguous run ``ch1``, ``ch2``, ... and
    truncated at the first column whose value is ``None``. The run does
    not stop at the last declared ``chN`` header: columns to its right
    whose header cell is blank are read as ``chN+1``, ``chN+2``, ... (a
    workbook may declare only ``ch1..ch24`` and still list 47 values in
    an observation row). A column with any other header ends the run.
    The returned tuple length therefore reflects the actual non-null run
    of each observation row; the ``num_sensor`` cross-check happens later
    in :func:`get_record`.

    A non-``None`` cell that cannot be converted to ``float`` (e.g. a
    stray text string) does **not** abort the load: it is logged as a
    warning and recorded as ``nan`` instead, so the array length and the
    ``num_sensor`` cross-check are unaffected. ``dataset_loader`` later
    drops any total-channel index whose ``distance`` / ``x_distance`` /
    ``z_distance`` value is ``nan`` from the waveform and per-channel
    arrays, excluding that channel from the analysis entirely.
    """
    header_row_num = _find_header_row(ws)
    rows = ws.iter_rows(min_row=header_row_num, values_only=True)
    header = next(rows, None)
    if header is None:
        raise ValueError(
            f"Sheet '{ws.title}' in datasheet '{path}' is empty."
        )

    header_to_idx = _build_header_index(ws.title, header, path)
    _check_required_headers(ws.title, header_to_idx, required_headers, path)

    # Collect ch1, ch2, ... in declared order, stopping at the first
    # missing channel header (so a workbook that declares ch1..ch96
    # contributes 96 column indices regardless of where they sit).
    ch_indices = []
    n = 1
    while True:
        header_name = f"{_DIST_CHANNEL_PREFIX}{n}"
        idx = header_to_idx.get(header_name)
        if idx is None:
            break
        ch_indices.append(idx)
        n += 1
    if not ch_indices:
        raise ValueError(
            f"Sheet '{ws.title}' in datasheet '{path}' has no '"
            f"{_DIST_CHANNEL_PREFIX}1' column; expected at least one "
            f"per-channel column starting at '{_DIST_CHANNEL_PREFIX}1'."
        )

    no_idx = header_to_idx[_HDR_NO]
    arrays: Dict[str, Tuple[float, ...]] = {}
    row_numbers: Dict[str, int] = {}

    for row_num, row in enumerate(rows, start=header_row_num + 1):
        if no_idx >= len(row):
            continue
        raw_no = row[no_idx]
        key = _obs_key(raw_no)
        if key is None:
            continue
        if key in arrays:
            raise ValueError(
                f"Sheet '{ws.title}' in datasheet '{path}' has a "
                f"duplicate observation id {raw_no!r} at row {row_num} "
                f"(already seen at row {row_numbers[key]})."
            )

        values = []
        for ch_num, ci in enumerate(
            _dist_columns(header, ch_indices, len(row)), start=1
        ):
            if ci >= len(row):
                break
            v = row[ci]
            if v is None:
                break
            try:
                values.append(float(v))
            except (TypeError, ValueError) as exc:
                _logger.warning(
                    "Sheet '%s' row %s (observation id %r) in datasheet "
                    "'%s': channel %s%d value %r is not convertible to "
                    "float (%s); excluding this channel from the analysis.",
                    ws.title, row_num, raw_no, path,
                    _DIST_CHANNEL_PREFIX, ch_num, v, exc,
                )
                values.append(float("nan"))
        arrays[key] = tuple(values)
        row_numbers[key] = row_num

    return arrays, row_numbers


def _dist_columns(
    header: Tuple[Any, ...], ch_indices: list, row_len: int
) -> Iterator[int]:
    """Column indices of ``ch1..chN``, then of the blank-header columns
    right of ``chN`` (up to ``row_len``)."""
    yield from ch_indices
    ci = ch_indices[-1] + 1
    while ci < row_len:
        cell = header[ci] if ci < len(header) else None
        if cell is not None and str(cell).strip():
            return
        yield ci
        ci += 1


def _find_header_row(ws: Any) -> int:
    """1-based row number of the sheet's header (first cell ``No``).

    Legacy workbooks put the header in row 1; the template puts two rows of
    explanations above it. Falls back to row 1 (the old behaviour) when no
    ``No`` cell is found in the first :data:`_HEADER_SEARCH_ROWS` rows.
    """
    for row_num, row in enumerate(
        ws.iter_rows(max_row=_HEADER_SEARCH_ROWS, values_only=True), start=1
    ):
        if row and isinstance(row[0], str) and row[0].strip() == _HDR_NO:
            return row_num
    return 1


def _merge_source_sheet(
    meta_records: Dict[str, Dict[str, Any]],
    ws: Any,
    path: Path,
    *,
    fields: Tuple[str, ...],
) -> None:
    """Copy ``fields`` from an auxiliary per-shot sheet into ``meta_records``.

    Used for the template's ``source_x`` sheet (``source_x`` / ``source_z``).
    Empty cells are skipped. A row whose ``No`` is not in the main sheet, or a
    field already given on the main sheet, is a data-entry error.
    """
    records, rows = _index_meta_sheet(ws, path, (_HDR_NO,))
    for key, record in records.items():
        if key not in meta_records:
            raise ValueError(
                f"Sheet '{ws.title}' row {rows[key]} of datasheet '{path}': "
                f"observation id {record.get(_HDR_NO)!r} is not on the main sheet."
            )
        target = meta_records[key]
        for name in fields:
            value = record.get(name)
            if value is None or (isinstance(value, str) and not value.strip()):
                continue
            if target.get(name) is not None:
                raise ValueError(
                    f"Datasheet '{path}': '{name}' of observation id "
                    f"{record.get(_HDR_NO)!r} is given on both the main sheet "
                    f"and sheet '{ws.title}'; keep only one."
                )
            target[name] = value


def _merge_legacy_source_sheet(
    meta_records: Dict[str, Dict[str, Any]], ws: Any, path: Path
) -> None:
    """amenomiya-type legacy workbook: ``source`` sheet -> ``source``.

    In these workbooks ``Sheet1``'s ``起振位置x`` holds the horizontal source
    position computed by hand (before x_distance could be derived), so for
    every row the ``source`` sheet covers, that value moves to ``source_x``
    and the sheet's value becomes the arc-length ``source`` (2026-10-18 user
    decision). Rows the sheet does not cover keep the Q7 reading
    (``起振位置x`` = ``source``).
    """
    records, _ = _index_meta_sheet(ws, path, (_HDR_NO, _HDR_SOURCE))
    for key, record in records.items():
        arc = record.get(_HDR_SOURCE)
        if key not in meta_records or arc is None:
            continue
        target = meta_records[key]
        if target.get(_HDR_SOURCE_X) is None:
            target[_HDR_SOURCE_X] = target.get(_HDR_SOURCE)
        target[_HDR_SOURCE] = arc


def _chs_indices(spec: Any) -> Tuple[int, ...]:
    """1-based channel numbers of a channel-range cell (``"1-24"``, ``"1-24,30"``,
    ``7``). Empty -> ``()``. This only counts / places receivers; the
    authoritative range validation (against the SEG-2 file) stays in
    ``src.io.dataset_loader._parse_chs_range``.
    """
    if spec is None or isinstance(spec, bool):
        return ()
    if isinstance(spec, date):  # datetime is a subclass
        raise ValueError(
            f"the cell holds a date ({spec:%Y-%m-%d}), not a channel range; Excel "
            f"turns '1-24' into a date unless the cell is formatted as text"
        )
    if isinstance(spec, (int, float)):
        if float(spec) != int(spec) or int(spec) < 1:
            raise ValueError(f"invalid channel number {spec!r}")
        return (int(spec),)
    text = str(spec).strip()
    if not text:
        return ()
    out = []
    for seg in text.split(","):
        seg = seg.strip()
        lo, sep, hi = seg.partition("-")
        try:
            a = int(lo)
            b = int(hi) if sep else a
        except ValueError as exc:
            raise ValueError(f"invalid channel range {spec!r}") from exc
        if a < 1 or b < a:
            raise ValueError(f"invalid channel range {spec!r}")
        out.extend(range(a, b + 1))
    return tuple(out)


def _axis_channels_of(md: NormalizedMetadata) -> Dict[str, Tuple[int, ...]]:
    """Channel numbers per component of ``md``; ``{}`` when a range is not
    readable here (``dataset_loader._parse_chs_range`` then reports it)."""
    out: Dict[str, Tuple[int, ...]] = {}
    for axis in ("x", "y", "z"):
        spec = getattr(md, f"{axis}_chs_range")
        try:
            if isinstance(spec, (list, tuple)):  # allowed in a sidecar
                channels = tuple(int(v) for v in spec)
            else:
                channels = _chs_indices(spec)
        except (TypeError, ValueError):
            return {}
        if channels:
            out[axis] = channels
    return out


def _total_channels(
    axis_channels: Mapping[str, Tuple[int, ...]], num_sensor: int
) -> int:
    """The last channel number of the ranges, at least ``num_sensor``."""
    return max([num_sensor, *(max(c) for c in axis_channels.values())])


def _covers_all_channels(
    axis_channels: Mapping[str, Tuple[int, ...]], total: int
) -> bool:
    return len({ch for c in axis_channels.values() for ch in c}) == total


def expand_receiver_metadata(md: NormalizedMetadata) -> NormalizedMetadata:
    """``md`` with its per-receiver arrays expanded to total-channel space.

    For sidecars written before 2026-12-29, which could hold one value per
    receiver for a multi-component record. Anything else is returned as is.
    """
    num_sensor = int(md.num_sensor)
    axis_channels = _axis_channels_of(md)
    total = _total_channels(axis_channels, num_sensor)
    if total == num_sensor or not _covers_all_channels(axis_channels, total):
        return md
    if any(len(c) != num_sensor for c in axis_channels.values()):
        return md
    changes = {}
    for name in ("z_distance", "x_distance", "distance"):
        arr = getattr(md, name)
        if arr is not None and len(arr) == num_sensor:
            changes[name] = _place_receiver_values(arr, axis_channels, total)
    return replace(md, **changes) if changes else md


def _to_total_channels(
    values: Optional[Tuple[float, ...]],
    axis_channels: Mapping[str, Tuple[int, ...]],
    num_sensor: int,
    *,
    layout: str,
    obs_id: Any,
    sheet: str,
    row: Optional[int],
    path: Path,
) -> Optional[Tuple[float, ...]]:
    """One row of a per-channel sheet -> total-channel space.

    A multi-component row may give one value per receiver (expanded onto every
    component) or repeat the receivers once per component (kept as is). The
    template refuses repeats that disagree; legacy rows of any other length
    are left to the length checks of :func:`get_record`.
    """
    if values is None:
        return None
    total = _total_channels(axis_channels, num_sensor)
    if (
        total > num_sensor
        and len(values) == total
        and _covers_all_channels(axis_channels, total)
    ):
        if layout == "template":
            first, *others = axis_channels.values()
            for other in others:
                for i, (a, b) in enumerate(zip(first, other), start=1):
                    if abs(values[a - 1] - values[b - 1]) > 1e-6:
                        raise ValueError(
                            f"Observation id '{obs_id}': sheet '{sheet}' row "
                            f"{row} of datasheet '{path}' gives different "
                            f"positions for receiver {i} (ch{a}="
                            f"{values[a - 1]:g}, ch{b}={values[b - 1]:g})."
                        )
        return values
    if layout != "template" and (total == num_sensor or len(values) != num_sensor):
        return values
    return _expand_receiver_values(
        values, axis_channels, num_sensor,
        obs_id=obs_id, sheet=sheet, row=row, path=path,
    )


def _place_receiver_values(
    values: Tuple[float, ...],
    axis_channels: Mapping[str, Tuple[int, ...]],
    total: int,
) -> Tuple[Optional[float], ...]:
    """``values[i]`` at the i-th channel of every range; ``None`` in the gaps."""
    out: list = [None] * total
    for channels in axis_channels.values():
        for i, ch in enumerate(channels):
            out[ch - 1] = values[i]
    return tuple(out)


def _expand_receiver_values(
    values: Optional[Tuple[float, ...]],
    axis_channels: Mapping[str, Tuple[int, ...]],
    num_sensor: int,
    *,
    obs_id: Any,
    sheet: str,
    row: Optional[int],
    path: Path,
) -> Optional[Tuple[float, ...]]:
    """Per-receiver values -> total-channel space.

    ``values[i]`` is receiver ``i+1``; every component's channel range gets
    the same receiver values, so the result can be sliced by any component's
    channel range like a legacy total-channel row. The ranges must cover
    channels ``1..max`` without gaps (true of every datasheet in the repo).
    """
    if values is None:
        return None
    if len(values) != num_sensor:
        raise ValueError(
            f"Observation id '{obs_id}': sheet '{sheet}' row {row} of datasheet "
            f"'{path}' gives {len(values)} receiver values, but the channel "
            f"ranges have {num_sensor} receivers per component."
        )
    if not axis_channels:
        return values
    total = max(max(c) for c in axis_channels.values())
    out = _place_receiver_values(values, axis_channels, total)
    if any(v is None for v in out):
        missing = [i + 1 for i, v in enumerate(out) if v is None]
        raise ValueError(
            f"Observation id '{obs_id}': the channel ranges leave channels "
            f"{missing[:10]} unassigned in datasheet '{path}'; per-receiver "
            f"sheets need ranges that cover 1..{total} without gaps."
        )
    return out


def _build_header_index(
    sheet_name: str, header_row: Tuple[Any, ...], path: Path
) -> Dict[str, int]:
    """Build a {header_name: column_index_0_based} map from row 1."""
    header_to_idx: Dict[str, int] = {}
    for i, value in enumerate(header_row):
        if value is None:
            continue
        if value in header_to_idx:
            raise ValueError(
                f"Sheet '{sheet_name}' in datasheet '{path}' has a "
                f"duplicate header {value!r} at column {i + 1} "
                f"(already at column {header_to_idx[value] + 1})."
            )
        header_to_idx[value] = i
    return header_to_idx


def _resolve_header_aliases(
    sheet_name: str, header_to_idx: Mapping[str, int], path: Path
) -> Dict[str, int]:
    """Map Sheet1 headers to canonical names via :data:`_HDR_ALIASES`.

    Raises :class:`ValueError` when a canonical name and one of its
    aliases (or two aliases) are both present: which column is the true
    value cannot be decided.
    """
    resolved: Dict[str, int] = {}
    for canonical, aliases in _HDR_ALIASES.items():
        found = [a for a in aliases if a in header_to_idx]
        if len(found) > 1:
            raise ValueError(
                f"Sheet '{sheet_name}' in datasheet '{path}' has both "
                f"{found!r} headers for '{canonical}' (columns "
                f"{[header_to_idx[a] + 1 for a in found]}); keep only one."
            )
        if found:
            resolved[canonical] = header_to_idx[found[0]]
    return resolved


def _check_required_headers(
    sheet_name: str,
    header_to_idx: Mapping[str, int],
    required: Tuple[str, ...],
    path: Path,
) -> None:
    missing = [h for h in required if h not in header_to_idx]
    if missing:
        accepted = [_HDR_ALIASES.get(h, (h,)) for h in missing]
        raise ValueError(
            f"Sheet '{sheet_name}' in datasheet '{path}' is missing "
            f"required header(s): {missing} (accepted names: {accepted}). "
            f"Found headers: "
            f"{list(header_to_idx)[:20]}{'...' if len(header_to_idx) > 20 else ''}."
        )


def _coerce_num_sensor(
    value: Any, *, obs_id: Any, sheet: str, row: int, path: Path
) -> int:
    if value is None:
        raise ValueError(
            f"Observation id '{obs_id}': '{_HDR_NUM_SENSOR}' is empty "
            f"in sheet '{sheet}' row {row} of datasheet '{path}'."
        )
    try:
        coerced = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Observation id '{obs_id}': '{_HDR_NUM_SENSOR}' must be "
            f"an integer, got {value!r} in sheet '{sheet}' row {row} "
            f"of datasheet '{path}' ({exc})."
        ) from exc
    if coerced <= 0:
        raise ValueError(
            f"Observation id '{obs_id}': '{_HDR_NUM_SENSOR}' must be "
            f"a positive integer, got {coerced} in sheet '{sheet}' "
            f"row {row} of datasheet '{path}'."
        )
    return coerced


def _coerce_float(
    value: Any,
    *,
    field: str,
    obs_id: Any,
    sheet: str,
    row: int,
    path: Path,
    required: bool = True,
) -> Optional[float]:
    """Coerce a cell to float. Empty cells raise when ``required``, else
    return ``None``; non-numeric values always raise."""
    if value is None or (isinstance(value, str) and not value.strip()):
        if not required:
            return None
        raise ValueError(
            f"Observation id '{obs_id}': '{field}' is empty in sheet "
            f"'{sheet}' row {row} of datasheet '{path}'."
        )
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Observation id '{obs_id}': '{field}' must be numeric, "
            f"got {value!r} in sheet '{sheet}' row {row} of datasheet "
            f"'{path}' ({exc})."
        ) from exc


__all__ = [
    "DatasheetIndex",
    "NormalizedMetadata",
    "datasheet_files",
    "load_datasheet",
    "get_record",
]
