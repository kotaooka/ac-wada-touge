# 開発の手順

コースは `src/wadatouge` のプログラムが、手元に置いた元データ（`cache/`）と `data/` の一覧から書き出します。
元データと書き出した mod はリポジトリに入れていません。

## 用意するもの

- Windows、Python 3.11 以上、[uv](https://docs.astral.sh/uv/)
- Blender（葉と草の絵 `cache/branches/*.png` を作り直すときだけ。`tools/blender/`）
- Assetto Corsa と Custom Shaders Patch（確かめるとき）

```powershell
uv sync
```

## 作る

```powershell
uv run python tools/make.py all
```

| 段 | 何をするか | 読むもの | 書くもの |
|---|---|---|---|
| `road` | 標高から路面の中心・両端・高さを求め、形を整える（待避所、路面を平らにする所、ヘアピンの内側など） | `cache/dem.npz`、`cache/osm.json`、`data/landmarks.csv` | `cache/road.pkl` |
| `terrain` | 地形のメッシュを作る | `cache/road.pkl`、`cache/dem_filled.npz`、`data/landmarks.csv` | `cache/terrain.pkl` |
| `track` | コースを書き出し、影の焼き込み（VAO）を作る | 上の 2 つ、`cache/dem_filled.npz`、`data/*.csv`、`cache/cc0`、`cache/branches`、`cache/fonts`、`cache/trees.npy`、`cache/dem.npz` | `build/ko_wada_pass` |

- `data/landmarks.csv` を変えたら、変えた行の種類に合わせて次の段から後ろを全部作り直します。前の段を飛ばすと、壁と地面がずれることがあります

| 変えた行 | 実行するもの |
|---|---|
| `edge`・`level`・`pulloff`・`junction` | `road terrain track`（`all` と同じ） |
| `wall`・`height`・`toe`・`bench`・`taper` | `terrain track` |
| それ以外、`data/sideroads.csv` | `track` |

- `edge` 行の種類が空欄なら、その区間の道の端を前後となめらかにつなぎ、`straight` なら直線でつなぎます（広場や脇道を道幅に含めない所）。`smooth` は端のうねりをならし、`inset` は端を内側へ寄せます
- `level` 行の `flat` は、路面の片側の盛り上がり（落ち葉や土を拾ったもの）を反対側の傾きでならします。`bench` 行は法面の足元を奥へ下げます
- `track` は数分かかります。テクスチャは `cache/built` に覚えていて、絵を作る部分のコードが変わったときだけ作り直します
- ゲームに入れるときは、環境変数 `AC_GAME` に Assetto Corsa のフォルダを入れて `--install` を付けます。同じ名前のコースを置き換えます。ゲームが動いている間は止まります

```powershell
$env:AC_GAME = "C:\Program Files (x86)\Steam\steamapps\common\assettocorsa"
```

```powershell
uv run python tools/make.py track --install
```

配る zip は次で作ります（`dist/` に、コースの zip と距離表示アプリの zip が別々に出ます）。

```powershell
uv run python tools/pack.py
```

README の図（標高データと道の端、断面）は次で作り直します（`docs/images/` に出ます）。

```powershell
uv run --with matplotlib python tools/figures.py
```

## 元データ（`cache/`）について

`tools/make.py` は、次のファイルが `cache/` にあることを前提にしています。**これらを生の配布データから作る部分は、まだ 1 つのコマンドにまとまっていません。** 使う関数は次のとおりです。

| ファイル | 中身 | 作る関数 |
|---|---|---|
| `dem.npz`、`dem_filled.npz` | 東京都の 0.25 m 標高（27 図郭）をつないだものと、木の下などの穴を埋めたもの | `grid.py`、`fill.fill_gaps` |
| `trees.npy` | 点群から拾った木の位置と高さ | `points.crop_sheet` で切り出した点群から |
| `cc0/ph` | Poly Haven のテクスチャとモデル | `assets.py`（一覧 `TEXTURES`・`MODELS`） |
| `fonts` | Google Fonts の書体（OFL） | `assets.py`（一覧 `FONTS`） |
| `branches/*.png` | 葉・草の絵 | `tools/blender/sprays.py`（杉）、`branches.py`（広葉樹）、`weeds.py` |
| `osm.json` | Overpass API で取った道と橋 | `source.load_ways` |

看板の文字は `lettering.PENS` の順に書体を探します。HG 系の書体（Office に付くもの）や Noto Sans JP、Bahnschrift が PC に入っていればそれを使い、無ければ `cache/fonts` の OFL の書体で代わりに描きます。入っている書体によって看板の見た目が少し変わります。

東京都の点群データの取得には、配布元の規約への同意が要ります。

## 確かめる

```powershell
uv run pytest -q
```

```powershell
uvx ruff check src tests tools
```

- `tools/colliders.py build/ko_wada_pass`：当たり判定の点検（道の外へ出られる所、段、判定の無い物）
- `tools/vao.py build/ko_wada_pass --check`：VAO のファイルの点検
- `tools/check_road.py`：路面の高さを東京都の標高と照らす（95 % の点で 0.07 m 以内なら合格。補間区間・橋・`level` の行でならした所は除く）
- `tools/evidence.py`：README に載せる数字（長さ、勾配、道幅、標高との差、道ばたの物の件数）を出し、国土地理院の標高と照らす（95 % の点で 0.5 m 以内なら合格）
- `uv run --with matplotlib python tools/figures.py`：README の図を作り直す
- `tools/ac_run.py`：ゲームを起動して決めた位置のスクリーンショットを撮る（`tools/ac_app` の Lua アプリを使う）

## コードの地図

- 距離 `s` は頂上から下り方向の m。`data/landmarks.csv` の `left`／`right` も下り方向で見た側
- 座標：東 = +X、上 = +Y、北 = -Z
- `road`・`mesh`・`surface`・`paint`・`kn5`・`texture`・`track`：路面、地形、書き出し、設定ファイル
- `landmarks`・`roadside`・`slopes`・`signs`・`trailside`・`walls`・`bridges`：`data/landmarks.csv` の行から道ばたの物を置く
  - `height` の行は法面の上端の高さ（路面からの m）。`3.0;4.5` のように 2 つ書くと、始まりから終わりまで直線で変わる
  - `toe` の行は石垣の足元の、道の縁からの距離（m）。`0.4;4` は始まりと終わりの値で、間は直線で変わる
  - `pulloff` の size は奥行き。`2.5;1606;0.8;1613.5;4` のように続けて書くと、2 つ目からは「地点;奥行き」の組になり、その間を直線で結ぶ
  - 大きさを書いた `wall` を同じ区間に 2 行置き、奥の壁の「前の距離」を大きくすると 2 段の壁になる
- `summit`・`pass_signs`・`passart`・`passhouse`：頂上
- `oldsheds`：3300 m の 2 棟の古い小屋
- `village`・`street`・`facades`・`shopfronts`・`corner`・`roadend`・`towndetail`・`townwalls`：ふもとの集落
- `scenery`・`thicket`・`verge`：木、草、路肩
- `hit`：当たり判定用の見えない箱と外周の壁
- `lights`・`fx`：CSP の設定（街灯、雨、草、水、霧）
- `ailine`・`aispline`・`cameras`：AI の走行ライン、リプレイカメラ。舗装のすぐ外の物に AI が当たる所は、`ailine.AWAY` に側・区間・余分に離す量（m）を足す。曲がりで外へふくらむ所は、`track.LAYOUTS` の `slow` に区間と上限（km/h）を足す。上限だけでは AI はほとんど遅くならず、同じ区間と手前 50 m のグリップとブレーキの見込み（`HINT`・`BRAKEHINT`）を下げるのが効く（ゴールの先では上限は効かない）
- `tools/vao.py`：VAO（頂点ごとの影）を作る
- `tools/split.py`：ゲームを軽くする。長く続くガードレールなどを区切り、遠くの森と一部の葉の影を省く（`make.py track` が VAO の後に呼ぶ）

## 決まり

- 路面のメッシュの名前は `1ROAD_…` のように「数字 + `surfaces.ini` の KEY」で始める。数字で始まらない名前には当たり判定が付かない
- 壁のメッシュは `1WALL_…` と名付けるが、`WALL` は `surfaces.ini` に登録しない。登録すると壁が走れる路面として扱われ、速く当たった車が上へ押し上げられて乗り越えると見ている。同じ車を時速 25〜110 km で 60 回ずつ当てた比較では、登録していたこのコースで 40 回越え、登録の無い公式の Magione では 0 回だった
- 車が乗る床は壁の名前にしない。平らな `v_slab` と `v_gravel` は `build.FLOORS` で路面の名前になる
- CSP の `TRACK_OCCLUDER_BOX` は入れない（建物や看板がちらつく原因になった）
- 入れてよい素材は、東京都の点群（CC BY 4.0）、OpenStreetMap（ODbL）、CC0 の素材、OFL の書体だけ。写真・ストリートビュー・動画は見て確かめるだけで、画像を mod に入れない。他の mod の形や絵は使わない
- 電話番号、会社のロゴや商品名、人の名前や顔は入れない
