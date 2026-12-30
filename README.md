# SeisBricks — Wave analysis tools for seismic data processing

この波形処理プログラムは、原佑太郎の博士課程での研究成果をもとに、その波形の解析のためのコードを一般ユーザーに使ってもらえるよう改変したものです。探査側線は直線を基本としますが、起伏のある側線にも対応しています。

GUI（**SeisBricks**）に解析ブロックを並べて、次のことができます

- **データの読込み**：SEG-2 と `.npz`（必要なキーは「[入力データ（.npz）の仕様](#入力データnpzの仕様)」）
- **トレースの編集**：チャンネルの除去、初動のピック、初動前／初動後のミュート、近傍オフセットのミュート、距離順の並べ替え
- **フィルタとゲイン**：highpass、lowpass、bandpass、f-k フィルタ、AGC、トレース振幅の正規化
- **表示**：波形（seismogram）、スペクトル、FFT と伝達関数、f-k、分散曲線、Vs 断面
- **グループ解析**：CMP 相互相関ギャザー、表面波の逆解析（Rayleigh 波・Love 波の分散曲線 → Vs 断面。分散曲線は手動でピックできる）

状態：pre-release（0.4.0）。実行ファイル形式の配布版はまだ公開していません。下の「インストール」の手順で、ソースから起動してください。

> この tree は、開発元のリポジトリから編集するものです。**直接編集しないでください。** 変更は開発元のリポジトリで手作業で取り込み、tree を再生成します。不具合の報告や修正の提案は issue / pull request で歓迎します（取り込みは手作業です）。

## 画面と解析結果のイメージ

![SeisBricks の主窓。左に処理と解析の一覧、右のグリッドに 8 本の記録をまとめたグループと解析のブロック、その下に Vs 断面の縮小図、いちばん下に実行ログ](docs/figures/free/readme_main_result.png)

**主窓**：左の一覧から処理や解析のブロックを選び、右のグリッドに置きます。結果は、ブロックの下に縮小図で出ます。

### 波形の処理

| 処理前 | バンドパスフィルタの後 |
|---|---|
| ![処理前の波形の窓](docs/figures/free/readme_waveform_raw.png) | ![バンドパスフィルタをかけた後の波形の窓](docs/figures/free/readme_waveform_filtered.png) |

同梱のサンプル `776.npz` です。右側のボタンで、周波数スペクトルと f-k スペクトルに切り替えられます。

### 表面波の解析（分散曲線 → Vs 断面）

| 分散曲線とピック | Vs 断面（S 波速度の断面） |
|---|---|
| ![分散曲線の窓。色の図の上に、ピックした点と理論分散曲線が重なっている](docs/figures/free/readme_dispersion.png) | ![Vs 断面の窓。横軸は測線上の位置、縦軸は深さ、色は S 波速度](docs/figures/free/readme_vs_section.png) |

計算で作った 8 本のショット記録の例です（同梱していません）。測線は 94 m（受振器 48 個、2 m 間隔）、地盤は 5 m と 12 m に境目のある 3 層です。解析の層数は 20 にしました（既定は 10）。値の出る深さは、測線の長さ・震源の周波数・地盤で変わります。ピックは自動で付き、手で直すこともできます。Vs 断面は、画像とデータの両方で保存できます。

操作の手順は、画像つきの[ユーザーガイド](docs/user-guide-free.md)にあります。

## License

Apache License, Version 2.0 です。本文は [LICENSE](LICENSE)、License が引き継ぎを求めている帰属の表示は [NOTICE](NOTICE) にあります。

著作権表示・License 本文・`NOTICE` の内容を残し、変更した file については変更したことを示すかぎり、商用を含めて、使用・改変・再配布ができます。このソフトウェアは無保証です。

配布版には、それぞれ独自の license を持つ第三者のコンポーネントが同梱されます。一覧は実行ファイルの隣、 `THIRD_PARTY_NOTICES.txt` にあります。Qt / Qt for Python（PySide6）は LGPL-3.0 で使用しておりその全文は `licenses/` にあります。

## 引用のお願い（License の条件ではありません）

SeisBricks を使って得た結果を公表するとき（論文・報告書・発表）、[CITATION.cff](CITATION.cff) の情報で触れていただけると助かります。GitHub のリポジトリのページにある "Cite this repository" から、BibTeX や APA の形に変換できます。

License が求めているのは、再配布のときに `LICENSE` と `NOTICE` を残し、変更した点を示すことだけで、引用は条件ではありません。うまくいったこと・いかなかったことの報告も歓迎します。

## Installation

**Python を先に入れる必要はありません。** Python 本体と依存ライブラリは、パッケージ管理ツール [uv](https://docs.astral.sh/uv/) が自動で用意します。

### クイックスタート

1. **uv を入れる**（入れたらターミナルを開き直す）
   - Windows（PowerShell）
     ```powershell
     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
     ```
   - macOS / Linux
     ```bash
     curl -LsSf https://astral.sh/uv/install.sh | sh
     ```
2. **このリポジトリを取得する**
   ```bash
   git clone https://github.com/HaraandYutaro/SeisBricks.git
   cd SeisBricks
   ```
3. **依存ライブラリを入れる**（初回は数百 MB をダウンロードするので数分かかる）
   ```bash
   uv sync --python 3.11
   ```
4. **UI（SeisBricks）を起動する**
   ```bash
   uv run python -m src.seisbricks
   ```

「SeisBricks」という窓が開けば完了です。試しに、左側の「Open/input data」から `sample_data/npz/realdata/776.npz` を開いてみてください。

画面の使い方は、画像つきの[ユーザーガイド](docs/user-guide-free.md)にあります。

> **AI に任せる場合**は、「README.md の『インストール』節に従って SeisBricks をインストールし、起動まで確認して」と頼んでください。AI は下の「[詳細手順（AI エージェント向け）](#詳細手順ai-エージェント向け)」に沿って進めます。

### 更新とアンインストール

- 更新：`git pull` を実行したあと、`uv sync --python 3.11` を実行する。
- アンインストール：リポジトリのディレクトリを丸ごと削除する（`.venv` もその中にある）。uv のダウンロードキャッシュも消す場合は、`uv cache clean` を実行する。

## 動作環境

| OS | 条件 |
|---|---|
| Windows | Windows 11 x64（Windows 10 は未検証） |
| macOS | macOS 13 以降の Apple Silicon（M1 以降）。**Intel Mac は非対応** |
| Linux | x64、glibc 2.34 以降（Ubuntu 22.04 以降など）。GUI を表示できるデスクトップ環境（X11 または Wayland） |
| WSL2 | Windows 11 の WSLg で GUI を表示できる環境 |

どの OS でも、Git、空きディスク約 3 GB（依存ライブラリと uv のキャッシュ込み）、初回のインターネット接続が必要です。

## 詳細手順（AI エージェント向け）

この節は、AI エージェントがそのまま実行できるように、実行条件と成功の判定基準を明記しています。

**守ること**

1. コマンドはすべて、リポジトリのルート（`pyproject.toml` があるディレクトリ）で実行する。
2. Python と依存ライブラリは uv だけで入れる。システムの Python と `pip install` は使わない。
3. Python の版は 3.11 に固定する（`--python 3.11`）。指定しないと、uv は手元でいちばん新しい Python を選ぶことがある。
4. このリポジトリには lock file（`uv.lock`）が入っていない。初回の `uv sync` が作るので、`--frozen` は付けない。作られた `uv.lock` は、同じ環境を再現したいときにそのまま使える。
5. `sudo` を伴うコマンド（手順 2）は、実行する前に利用者の許可を得る。

**手順 1：uv を用意する**

- `uv --version` を実行する。`uv 0.11.3` のように版が表示されたら、手順 2 へ進む。
- 表示されなければ、OS に応じて次を実行する。
  - Windows（PowerShell）：`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
  - macOS / Linux：`curl -LsSf https://astral.sh/uv/install.sh | sh`
- 実行後も `uv --version` が失敗する場合は、PATH がまだ反映されていない。
  - macOS / Linux：`source "$HOME/.local/bin/env"` を実行してから、もう一度試す。
  - Windows：新しい PowerShell を開いて、もう一度試す。

**手順 2：OS ごとの前提を満たす（Linux だけ）**

- Windows と macOS では、何もしない。
- Debian / Ubuntu 系（WSL2 を含む）では、次を実行する。Qt の窓を表示するための system library と、日本語フォントが入る。
  ```bash
  sudo apt-get update
  sudo apt-get install -y libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-keysyms1 libxcb-shape0 libxcb-xinerama0 libegl1 libgl1 fonts-noto-cjk
  ```
- それ以外の distribution では、同等のパッケージを入れる。必要なのは、Qt 6 の xcb platform plugin が依存する library と、日本語フォント（Noto Sans CJK JP など）である。

**手順 3：リポジトリを用意する**

- カレントディレクトリに `pyproject.toml` と `src/seisbricks/` の両方があれば、すでにリポジトリのルートにいる。手順 4 へ進む。
- そうでなければ、次を実行する。
  ```bash
  git clone https://github.com/HaraandYutaro/SeisBricks.git
  cd SeisBricks
  ```

**手順 4：依存ライブラリを入れる**

```bash
uv sync --python 3.11
```

- 成功の判定：終了コードが 0 で、リポジトリのルートに `.venv` ディレクトリができている。
- 初回は数百 MB をダウンロードする。数分かかっても中断しない。

**手順 5：GUI を開かずに動作を確かめる**

```bash
uv run python -m src.seisbricks --version
uv run python packaging/launch_studio.py --smoke
```

- 1 つ目の成功の判定：`SeisBricks <版>`（例：`SeisBricks 0.4.0`）の 1 行が表示され、終了コードが 0。
- 2 つ目の成功の判定：表示される JSON の `"passed"` が `true` で、終了コードが 0。
  - 所要時間は 10〜60 秒。
  - 画面の無い環境（SSH の接続先など）でも実行できる。
- 失敗した場合：`--smoke` の JSON で `"ok": false` になっている項目の `"error"` に原因が書かれている。「トラブルシューティング」の表と照らし合わせる。

**手順 6：UI を起動する**

```bash
uv run python -m src.seisbricks
```

- 成功の判定：タイトルが「SeisBricks」の窓が開く。ターミナルには `[font] 採用: ...` の 1 行が出る。
- このコマンドは、窓を閉じるまで終了しない。AI エージェントが実行する場合は、バックグラウンドで起動するか、利用者に実行を頼む。

## トラブルシューティング

| 症状 | 原因 | 対処 |
|---|---|---|
| `uv: command not found`、または「'uv' は認識されません」 | uv の PATH がまだ反映されていない | 手順 1 の最後の項目 |
| `ModuleNotFoundError: No module named 'src'` | リポジトリのルート以外で実行した | `pyproject.toml` のあるディレクトリへ `cd` してから実行する |
| `Could not load the Qt platform plugin "xcb"` | Linux の system library が足りない | 手順 2 |
| 日本語が □（豆腐）になる | 日本語フォントが無い（主に Linux） | 手順 2（`fonts-noto-cjk`） |
| macOS で `numba` や `llvmlite` の解決・ビルドに失敗する | Intel Mac（x86_64）向けの配布パッケージが無い | 非対応。Apple Silicon の Mac を使う |
| `Cannot load backend 'qtagg' ... as 'headless' is currently running` | 画面に接続できない環境で起動した（SSH の接続先、`DISPLAY` が未設定または無効など） | デスクトップ画面のある環境で起動する。動作確認だけなら手順 5 の `--smoke` を使う（画面は不要）。WSL2 の場合は次の行 |
| WSL2 で窓が出ない（`could not connect to display`、または上の `'headless' is currently running` など） | WSLg が使えない | Windows 側で `wsl --update` を実行し、WSL を再起動する |
| データを開いても波形が出ない | `.npz` に必要なキーが無い、または名前が違う | 「[入力データ（.npz）の仕様](#入力データnpzの仕様)」の必須キーを確認する |
| 起動後にエラーが出る、または窓が開かずに終わる | — | 下のログファイルを確認する |

ログファイルは起動のたびに追記され、エラーの traceback もここに残ります。

- Windows：`%LOCALAPPDATA%\SeisBricks\SeisBricks\logs\seisbricks.log`
- macOS：`~/Library/Application Support/SeisBricks/SeisBricks/logs/seisbricks.log`
- Linux / WSL2：`~/.local/share/SeisBricks/SeisBricks/logs/seisbricks.log`

不具合を報告するときは、このログの該当部分と、OS・版（`--version` の出力）を添えてください。

## 入力データ（.npz）の仕様

`.npz` ファイルに必要なキー。

1. x, y, z のどれかの波形データ。xyz 方向の指定は以下の通り。
   - `x`：探査側線に平行な水平方向
   - `y`：探査側線に垂直な水平方向
   - `z`：鉛直方向

   *弾性波動論的には、x, z 方向は P-SV 波、y 方向は SH 波と呼ばれる*

```
--- coordinate system ----------------
   y-axis
  /
 /  (sensor positions: o)
/___o__o__o__o__o__o__o____-> x-axis
|
|
|
v
z-axis(vertical)
--- coordinate system ----------------
```

2. サンプリング間隔
   - `fs`：サンプリング周波数（Hz）

3. 受信システムの位置関係
   - `distance`：受信機の探査軸を基準とした座標（m）
   - `interval`：受信機の間隔（m）
   - `source`：震源の探査軸を基準とした座標（m）
   - `Num_sensor`：受信機数

   `distance` の情報がない場合に必要な変数
   - `sensor1`：側線内の第一センサの座標（m）。`interval` と共に探査軸を作成する

   以前の版の `source_x`（震源）と `sensor1_x` で書いた `.npz` も、そのまま読めます。

   探査側線に起伏がある場合
   - `x_distance`：水平方向の座標（各センサの水平位置）
   - `z_distance`：鉛直方向の座標（各センサの標高）

4. その他、探査側線の情報
   - `unit`：センサーの次元（`"u"` → 変位、`"v"` → 速度、`"a"` → 加速度）
   - `name`：側線の名称
   - `shot`：震源条件についてのメモ
   - `condition`：探査側線条件についてのメモ
