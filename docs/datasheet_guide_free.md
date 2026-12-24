# データシート記入ガイド / Datasheet guide (プロトタイプ)

> 状態: **プロトタイプ (2026-10-18)**。ひな形は `sample_data/datasheet/datasheet.xlsx`、
> 読み取りは `src/converter/datasheet_parser.py`(`load_datasheet` / `get_record`)。
> 記入例は `No = 1021`(`sample_data/sg2/GEO_1021.DAT` に対応)。

データシートは、SEG-2 ファイル(`.sg2` / `.DAT`)に**測線の幾何(震源と受振器の位置)と
成分の割り当て**を与えるための表です。SeisBricks は SEG-2 を初めて開くときに、
データシートからサイドカー JSON(`GEO_1021.json` など)を作り、以後はそれを読みます。

---

## 1. 必須 / 任意のパラメータ

| パラメータ | 区分 | シート | 空欄のときの扱い |
|---|---|---|---|
| `No` | **必須** | 全シート | — (行を特定できない) |
| `source(m)` | **必須** | Parameters | — (読み込みを拒否) |
| `x_chs` / `y_chs` / `z_chs` | **少なくとも 1 つ必須** | Parameters | 空の成分は読まない。全部空なら拒否 |
| `interval` | 条件付き必須 ★ | Parameters | `distance` があれば中央値から求める |
| `sensor1` | 条件付き必須 ★ | Parameters | `distance` があれば最小値を使う |
| `distance` | 条件付き必須 ★ | distance | `sensor1 + interval × (受振器番号 − 1)` |
| `z_distance` | 任意 | z_distance | 平坦面とみなす |
| `source_x` | 任意 | source_x | 地表上の `source(m)` の位置から求める |
| `source_z` | 任意 | source_x | 地表面(`z_distance` から作る曲線)上とみなす |
| `x_reverse` / `y_reverse` / `z_reverse` | 任意 | Parameters | `0`(反転しない) |
| `shot` | 任意 | Parameters | 空文字 |
| `condition` | 任意 | Parameters | 空文字 |
| `unit` | 任意 | Parameters | `v` |

★ 「`interval` と `sensor1`」か「`distance`」の**どちらか**が必要です。両方あるときは
`distance` を正とします。

**書かなくてよいもの**

- 受振器数(`Num_sensor`): `x_chs` / `y_chs` / `z_chs` の範囲の長さから求めます
  (列を足して書いた場合は照合にだけ使い、範囲と合わなければ拒否します)。
- 受振器の水平位置(`x_distance`): `distance` と `z_distance` から計算します。
- サンプリング周波数(`fs`): SEG-2 のヘッダから読みます。

---

## 2. 取得軸 (x, y, z)

![取得軸](../sample_data/datasheet/acquisition_axes.png)

| 成分 | 向き | 列 |
|---|---|---|
| **x** | 測線に平行な水平方向 (parallel to the straight survey line and horizontal) | `x_chs` |
| **y** | 測線に直交する水平方向 (perpendicular to the straight survey line and horizontal) | `y_chs` |
| **z** | 鉛直方向 (vertical) | `z_chs` |

> 図の Z は**下向き**に描いてあります。これは**受振器の成分の向き**です。
> 受振器の**標高** `z_distance` は**上が正**なので、向きが逆であることに注意してください。

### 各成分が使える探査

| 探査 / 解析 | x 成分 | y 成分 | z 成分 | 備考 |
|---|---|---|---|---|
| SH 波動場 | | ✓ | | 測線に直交する水平震動(図の板たたきの震源) |
| P-SV 波動場 | ✓ | | ✓ | 測線を含む鉛直面内の震動 |
| レイリー波探査 | (✓) | | ✓ | 主に上下動 (z)。水平動 (x) にもレイリー波は現れる |
| ラブ波探査 | | ✓ | | |

(✓) は「使えるが主な成分ではない」もの。

---

## 3. ⚠ 位置の座標は 2 種類ある / Two kinds of position coordinates

位置を表す値には、意味の違う 2 つの座標があります。**混ぜて書かないでください。**

| 座標 | 意味 | 使う変数 |
|---|---|---|
| **測線沿いの座標**<br>on the curve along the survey line | 地表に沿って測った距離(巻尺を地面に沿わせて測った値)。起伏があると水平距離より長くなる | `source(m)`、`sensor1`、`interval`、`distance` |
| **水平 / 鉛直の座標**<br>horizontal / vertical coordinates | 真上から見た水平距離と、標高 | `source_x`(水平)、`source_z` / `z_distance`(標高) |

- 平坦な測線では 2 つは一致します。起伏のある測線では一致しません
  (例: sakuratani の 14.25 m の測線では、水平距離は約 0.56 m 短くなります)。
- SeisBricks は、`z_distance` があれば受振器と震源を**水平 / 鉛直の座標で**扱います。
  水平位置は測線沿いの座標と標高から自動で計算します
  (`src/io/params.py` の `resolve_line_geometry`)。
- `source_x` / `source_z` には**水平 / 鉛直の座標**を書きます。測線沿いの値を書かないでください。

---

## 4. 変数の説明

### Parameters シート

| 変数 | 型 | 単位 | 説明 |
|---|---|---|---|
| `No` | str | — | SEG-2 ファイル名の末尾の数字と一致するラベル(`GEO_1021.DAT` → `1021`) |
| `source(m)` | float | m | 震源の位置。**測線沿いの座標** |
| `x_chs` / `y_chs` / `z_chs` | str | — | その成分が SEG-2 の何 ch に入っているか。`1-24`、`25-48` のように書く。`1-24,30` のようにカンマでつなげてもよい |
| `interval` | float | m | 公称の受振器間隔(測線沿い) |
| `sensor1` | float | m | 測線沿いの座標が最も小さい受振器の位置 |
| `x_reverse` / `y_reverse` / `z_reverse` | 0 / 1 | — | 極性反転。`1` なら符号を反転して読む |
| `shot` | str | — | 起振方法のラベル |
| `condition` | str | — | 測線条件のラベル |
| `unit` | str | — | 振幅の単位(ジオフォンなら `v`) |

### distance シート

| 変数 | 型 | 単位 | 説明 |
|---|---|---|---|
| `ch1`, `ch2`, … | float | m | 各受振器の位置。**測線沿いの座標**。`ch1` は 1 番目の受振器 |

### z_distance シート

| 変数 | 型 | 単位 | 説明 |
|---|---|---|---|
| `ch1`, `ch2`, … | float | m | 各受振器の標高。基準は自由(海抜でも相対高度でもよい。形状と結果は変わらない)。**上が正** |

> **z_distance**
>
> 測線が平坦でない場合に入力してください。空欄の場合は、地表面を平坦とみなします。
> 受振器は地表に置かれているものとし、地表面は受振器の座標をもとに線形補間します。
>
> Please enter this value if the profile line is not flat. If left blank, the surface is
> assumed to be flat.
> It is assumed that the receiver is placed on the ground surface, and the ground surface is
> linearly interpolated based on the receiver coordinates.


### source_x シート

| 変数 | 型 | 単位 | 説明 |
|---|---|---|---|
| `source_z` | float | m | 震源の標高(`z_distance` と同じ基準) |
| `source_x` | float | m | 震源の水平位置 |

空欄なら、震源は `source(m)` の位置の地表面上にあるとみなします(地表面は `z_distance` から
作る曲線)。**地下の震源を想定する場合は `source_x` と `source_z` の両方を書いてください。**

---

## 5. データシートの構成

ファイル: `.xlsx`(シート名で読み分けます)。

| シート | 内容 | 必須 |
|---|---|---|
| `Parameters` | 1 ショット 1 行の基本パラメータ | **必須** |
| `distance` | 受振器ごとの位置(測線沿い) | 任意 ★ |
| `z_distance` | 受振器ごとの標高 | 任意 |
| `source_x` | 震源の水平位置と標高 | 任意 |

各シートの行の構成:

| 行 | 内容 |
|---|---|
| 1 行目 | 区分(必須 / 任意)の説明 |
| 2 行目 | 各列の説明 |
| 3 行目 | **列見出し**(先頭のセルが `No` の行を見出しとして読む) |
| 4 行目以降 | データ(1 ショット 1 行) |

- 列は**見出しの名前で**読みます。列の順番を入れ替えても構いません。
- 同じ `No` の行をシートをまたいで結び付けます。`distance` / `z_distance` / `source_x` に
  行が無い、または行が全部空なら、その値は「書かれていない」として扱います。
- 受振器ごとのシートの `chN` は**受振器番号**です。複数の成分を記録していても
  (例: `y_chs = 1-24`、`z_chs = 25-48`)、24 個の受振器の位置を `ch1`〜`ch24` に 1 回だけ書きます。
  受振器の数に合わせて `ch` の見出しを右に足してください(記入例は `ch96` まで)。

---

## 6. 記入の仕方

1. **Parameters** に 1 ショット 1 行で書く。
   - `No` を SEG-2 ファイル名の末尾の数字と同じにする。
   - `source(m)` に震源の位置を**測線沿いの座標**で書く。
   - 記録した成分の ch 範囲を `x_chs` / `y_chs` / `z_chs` に書く(使わない成分は空欄)。
     各成分の範囲の長さ(受振器の数)はそろえる。
   - 受振器が等間隔なら `interval` と `sensor1` を書く。等間隔でないなら次の `distance` シートに書く。
2. 受振器の位置が等間隔でない場合は **distance** に、受振器ごとの位置を書く。
3. 起伏がある場合は **z_distance** に、受振器ごとの標高を書く。
4. 震源が地表にない、または水平位置を実測した場合だけ **source_x** に書く。
5. 極性を反転して記録した成分があれば、その成分の `*_reverse` に `1` を書く。

### 記入例 (No = 1021)

| 項目 | 値 |
|---|---|
| `source(m)` | 8.925 |
| `y_chs` | `1-96`(y 成分のみ。96 受振器) |
| `interval` / `sensor1` | 0.15 / 0.0 |
| `shot` / `condition` | `SHリッカー50Hz` / `ST2-2-60` |
| `distance` | `ch1` = 0.3, `ch2` = 0.9, `ch3` = 1.5, …(小数第 2 位まで) |
| `z_distance` | 各受振器の標高(25.2〜27.0 m) |
| `source_x` / `source_z` | 空欄(震源は地表上) |

### 注意: 受振器の並び順をそろえる

`distance` と `z_distance` は、**どちらも SEG-2 の ch の並び(受振器番号の順)**で書いてください。
記入例の 1021 番は、ch の並びと位置の並びが違うデータ(ch1 が 0.3 m、ch2 が 0.9 m、…)です。