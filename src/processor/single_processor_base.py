#! /usr/bin/python3
"""
SingleProcesserBase: the edition-independent core of ``SingleProcesser``.

Holds ``__init__`` and the common (free) mixins only. ``SingleProcesser``
(``src/processor/single_processor.py``) adds the edition's extra mixins in
front of this class; see ``src/seisbricks/edition.py``.
"""

#! /usr/bin/python3
import copy
import os
import warnings

import numpy as np
from matplotlib import pyplot as plt

warnings.filterwarnings("ignore")

plt.style.use("fast")

## Mixin import ##
from src.io.dataset_loader import FallbackMetadataWarning, load_dataset
from src.io.params import (
    REQUIRED_KEYS,
    normalize_acquisition_params,
    optional_params,
    resolve_source_x,
)
from src.plotting.wrapper import PlotterWrapperMixin

# The module-level ``filterwarnings("ignore")`` above silences every
# UserWarning, including the fallback-metadata warnings emitted by
# load_dataset() on the sg2 path. Re-arm just our category so the user
# always hears about JSON / Excel / default-metadata transitions.
warnings.simplefilter("always", FallbackMetadataWarning)
from src.mixins.single.cmp_params import CmpParams
from src.mixins.single.fft1d import FFT1D
from src.mixins.single.fft2d import FFT2D
from src.mixins.single.filter import Filter
from src.mixins.single.spectra import Spectra
from src.mixins.single.trace_editor import TraceEditor


class SingleProcesserBase(
    CmpParams,
    FFT1D,
    FFT2D,
    Filter,
    Spectra,
    TraceEditor,
    PlotterWrapperMixin,
):
    """
    単一ファイルの地震波データを解析・描画するプロセッサ

    描画メソッド (seismogram, spectra_image, cmap 等) は
    ``PlotterWrapperMixin`` から継承しており、各メソッドの代表 kwargs は
    ``src/plotting/wrapper.py`` の docstring に記載されている。
    描画 kwargs の完全一覧は
    ``src/plotting/backends/matplotlib_backend.py`` /
    ``src/plotting/backends/plotly_backend.py`` 冒頭を参照
    """
    def __init__(self, file_path, backend="mpl", *, datasheet_path=None, obs_id=None):
        """
        Load a single seismic survey record from a ``.npz`` or ``.sg2`` file.

        Parameters
        ----------
        file_path : str
            Path to the input file. ``.npz`` is loaded directly. ``.sg2``
            is loaded together with metadata resolved in the order
            JSON sidecar -> Excel datasheet -> default placeholders.
        backend : str, default "mpl"
            Plotting backend identifier forwarded to the plotter wrapper.
            ``"mpl"`` selects Matplotlib.
        datasheet_path, obs_id : optional
            Used only on the ``.sg2`` path to enable the Excel fallback
            when the JSON sidecar is absent. Both must be supplied;
            ``obs_id`` is **never** inferred from the filename. If
            either is missing, the sg2 path skips Excel and falls
            through to default metadata.

        Notes
        -----
        ``unit`` encodes the physical quantity recorded on the axis
        arrays: ``"v"`` — particle velocity [m/s], ``"u"`` — displacement
        [m], ``"a"`` — acceleration [m/s²].

        ``analysis_x``, ``analysis_y``, and ``analysis_z`` are string
        attributes initialised to ``""`` that accumulate a history of
        processing steps applied to the corresponding axis array
        (e.g. ``"_lowpass_highpass"``).

        Two provenance attributes are always set:

        - ``metadata_source`` — one of ``"json"``, ``"excel"``,
          ``"fallback_default"``, or ``None`` (npz path).
        - ``metadata_is_fallback`` — ``True`` only when default
          placeholder values were used. Check this before running
          geometry-sensitive analyses on sg2 inputs.
        """
        file = load_dataset(
            file_path, datasheet_path=datasheet_path, obs_id=obs_id
        )
        self._input_name(file_path)
        self._input_axis(file)
        self._input_acquisition_parameters(file)
        self._input_conditions(file)
        self._input_optional_parameters(file)
        self.metadata_source = file.get("metadata_source")
        self.metadata_is_fallback = bool(file.get("metadata_is_fallback", False))
        self.backend = backend

    def _loaded_n_traces(self):
        """``_input_axis`` が既に読んだ軸から ch 数を得る。無ければ ``None``。

        ``normalize_acquisition_params`` に渡して、npz の ``y`` を二度
        展開しないようにするためのもの。軸が 1 本も無ければ ``None`` を
        返し、必須検査 (§2 規則 1) は正規化層に任せる。
        """
        for axis in ("x", "y", "z"):
            value = getattr(self, axis, None)
            if value is None:
                continue
            arr = np.asarray(value)
            if arr.ndim >= 1:
                return int(arr.shape[0])
        return None

    def _input_optional_parameters(self, file):
        """任意パラメータ (``x_distance`` / ``z_distance`` / ``source_x`` /
        ``source_z``) を、入力にあったものだけ属性にする。

        ``distance_x`` / ``distance_z`` のレガシー名も読む (バグ B2)。
        既定値は **格納しない** —— 参照は ``src/io/params.py`` の resolver
        経由で行う (``00_vocabulary.md`` §3.1)。
        """
        for key, value in optional_params(file).items():
            setattr(self, key, value)

    def _input_name(self, file_path):
        self.name = os.path.splitext(os.path.basename(file_path))[0]

    def _input_conditions(self, file):
        if "shot" in file:
            self.shot = file["shot"]
        if "condition" in file:
            self.condition = str(file["condition"])

    def _input_acquisition_parameters(self, file):
        """必須の取得パラメータを正規語彙で属性にする。

        規則の実体は ``src/io/params.normalize_acquisition_params``
        (``00_vocabulary.md`` §2) にあり、ここでは流し込むだけ。これにより

        - ``sensor1`` / ``sensor1_x`` の **どちらのキーでも** ``self.sensor1``
          が埋まる (バグ B1)
        - ``source`` が無い npz でも ``source_x`` の値から埋まる
        - ``distance`` だけ / ``interval`` & ``sensor1`` だけの npz が
          どちらも読める

        ``unit`` は取得パラメータではなく §1.4 の「変更しないもの」なので、
        正規化層を通さずそのまま読む。
        """
        params = normalize_acquisition_params(
            file, n_traces=self._loaded_n_traces()
        )
        # 任意パラメータは _input_optional_parameters が唯一の持ち主なので、
        # ここでは必須パラメータだけを流し込む。
        for key in REQUIRED_KEYS:
            setattr(self, key, params[key])
        if "unit" in file:
            self.unit = str(file["unit"])

    # ``sensor1_x`` は ``sensor1`` へ改名された (00_vocabulary.md §1.3 / K6)。
    # 読み取りだけ後方互換で残す。**setter は作らない** —— 代入したいコードは
    # ``sensor1`` を使う。
    @property
    def sensor1_x(self):
        warnings.warn(
            "sensor1_x は sensor1 に改名されました。sensor1 を使ってください。",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.sensor1

    def _input_axis(self, file):
        if "x" in file:
            self.x = file["x"]
            self.analysis_x = ""
        if "y" in file:
            self.y = file["y"]
            self.analysis_y = ""
        if "z" in file:
            self.z = file["z"]
            self.analysis_z = ""

    # =================================================================
    # インスタンス複製用メソッド
    # =================================================================
    def _singleprocessor(self, sp):
        """
        SingleProcesserインスタンスの読み込み用内部メソッド。
        データの意図しない書き換え（副作用）を防ぐため、配列はコピーして引き継ぐ。
        """
        self.name = getattr(sp, "name", "Copied_Data")

        # 1. 軸データと解析履歴のコピー
        for axis in ["x", "y", "z", "ax1", "ax2"]:
            if hasattr(sp, axis):
                # NumPy配列の複製
                setattr(self, axis, getattr(sp, axis).copy())
                # 解析履歴文字列の複製
                setattr(self, f"analysis_{axis}", getattr(sp, f"analysis_{axis}", ""))

        # 2. 取得パラメータ・条件パラメータのコピー
        param_keys = [
            "fs",
            "interval",
            "source_x",
            "source",
            "sensor1",
            "Num_sensor",
            "distance",
            "unit",
            "shot",
            "condition",
            "x_distance",
            "z_distance",
        ]
        for key in param_keys:
            if hasattr(sp, key):
                val = getattr(sp, key)
                # NumPy配列なら .copy()、それ以外（数値や文字列など）は deepcopy
                if isinstance(val, np.ndarray):
                    setattr(self, key, val.copy())
                else:
                    setattr(self, key, copy.deepcopy(val))

    # =================================================================
    # 直接引数(kwargs)用メソッド
    # =================================================================
    def _input_kwargs(self, **kwargs):
        """配列やパラメータを直接受け取るための内部メソッド"""
        self.name = kwargs.get("name", "Raw_Data")

        for axis in ["x", "y", "z"]:
            if axis in kwargs:
                setattr(self, axis, kwargs[axis])
                setattr(self, f"analysis_{axis}", kwargs.get(f"analysis_{axis}", ""))

        self.fs = kwargs.get("fs", 1.0)
        self.interval = kwargs.get("interval", 1.0)
        # source (測線に沿った震源位置) / source_x / sensor1 は、未指定時に
        # None を代入すると npz へ array(None) として保存されてしまうため、
        # x_distance / z_distance と同じく指定された場合のみ設定する
        # (00_vocabulary.md §2 規則 5)。``sensor1_x`` は ``sensor1`` へ
        # 改名されたが、旧キー名での呼び出しも受け付ける。
        for key in ("source", "source_x"):
            if kwargs.get(key) is not None:
                setattr(self, key, kwargs[key])
        for key in ("sensor1", "sensor1_x"):
            if kwargs.get(key) is not None:
                self.sensor1 = kwargs[key]
                break
        self.Num_sensor = kwargs.get("Num_sensor", 0)
        self.distance = kwargs.get("distance", None)
        self.unit = kwargs.get("unit", "v")
        self.shot = kwargs.get("shot", "")
        self.condition = kwargs.get("condition", "")

        if "x_distance" in kwargs:
            self.x_distance = kwargs["x_distance"]
        if "z_distance" in kwargs:
            self.z_distance = kwargs["z_distance"]

    def cat_information(self):
        """データの基本情報をまとめて表示"""
        info = {
            "名前": self.name,
            "サンプリング周波数 (Hz)": self.fs,
            "センサー数": self.Num_sensor,
            "センサー間隔 (m)": self.interval,
            "震源位置 (測線沿い) (m)": self.source,
            "震源位置 (水平 x) (m)": resolve_source_x(self),
            "第1センサー位置 (測線沿い) (m)": self.sensor1,
            "データ形状": self.y.shape,  # (96, 8192)
            "記録時間 (s)": self.y.shape[1] / self.fs,
            "震源最近傍のch": self.get_source_ch(),
        }
        for key, value in info.items():
            print(f"{key}: {value}")
