# Wada Pass for Assetto Corsa

[English](README.md) | 日本語

**東京都が公開している点群データから作った、和田峠（東京側）の Assetto Corsa 用コースです。**

道の形、勾配、道幅、まわりの地形は、東京都の 0.25 m 標高データから起こしました。八王子市の和田峠の頂上（標高 約 690 m）から、陣馬高原下バス停までを走れます。

実際の場所：[Google マップで見る](https://maps.app.goo.gl/gzvGzTCtqSuqiVud8)

![霧のかかった杉林の中の、ガードレールとカーブミラーのあるカーブ](docs/images/forest.jpg)

- コース名：Wada Pass（フォルダ名 `ko_wada_pass`）
- 長さ：全長 約 3.6 km、計測区間 約 3.2 km
- レイアウト：下り（Downhill）と上り（Uphill）。どちらも区間タイムを計測します
- 季節は夏。道幅はほとんどの区間で 3.5〜5 m で、すれ違いは難しい道です

## 入れ方

1. [リリース](https://github.com/kotaooka/ac-wada-touge/releases/latest)から `ko_wada_pass-（版番号）.zip` をダウンロードする
2. Content Manager に zip をドラッグし、「Install」を押す
   - 手で入れるときは、zip の中の `content` フォルダを Assetto Corsa のフォルダに上書きする
3. コースの一覧で「Wada Pass」を選ぶ

[OVERTAKE](https://www.overtake.gg/downloads/wada-pass-tokyo-side.90060/) でも公開しています。

`content/tracks/ko_wada_pass` がすでにある場合は置き換わります。

## 必要なもの

- Assetto Corsa 1.16.4
- Custom Shaders Patch 0.3.2-preview2 以降
- Sol か Pure（夜と天候を使う場合）

## データと精度

コースに入っている地図データは、東京都の点群データと OpenStreetMap の 2 つです。国土地理院の標高は、仕上がりの確認にだけ使いました。

| データ | 使い方 |
|---|---|
| 東京都デジタルツイン実現プロジェクト 多摩地域点群データ（0.25 m 標高 27 図郭、点群と航空写真 各 13 図郭。2022 年 7 月〜2023 年 1 月計測） | 路面の高さ、道の端、地形、木の位置と高さ、建物の位置 |
| OpenStreetMap | 道を探し始める線と、橋の位置 |
| 国土地理院 標高タイル（1 m メッシュ） | 路面の高さの照合。コースには入れていません |

道の端は手で描かず、標高データから求めました。水色の線が求めた道の端、橙の点線が OpenStreetMap の線です。

![標高データの陰影図に、求めた道の端と OpenStreetMap の線を重ねた図](docs/images/elevation-and-road.jpg)

道幅は広げていません。下の図は、標高データの断面にコースの路面を重ねたものです。

![206 m、1068 m、2400 m 地点の断面](docs/images/cross-sections.png)

峠からふもとまでの高さと勾配です。下の段は、別の測量である国土地理院の標高（1 m メッシュ）との差で、95 % の地点で 0.12 m 以内です。

![峠からふもとまでの標高、20 m ごとの勾配、国土地理院の標高との差](docs/images/elevation-profile.png)

同じ東京都のデータに入っている航空写真に、コースの道の端を重ねた図です。数字は峠からの距離（m）です。

![ふもとの航空写真に、コースの道の端と距離を重ねた図](docs/images/aerial-and-road.jpg)

建物や駐車場の位置と大きさは、レーザーの点群から決めました。下の図は峠の点群を上から見たもので、色は地面からの高さです。緑から黄の四角が峠の茶店の屋根、その手前の青がベンチです。

![峠の点群を上から見た図に、コースの道の端を重ねた図](docs/images/point-cloud.jpg)

| 項目 | 値 |
|---|---|
| 道の長さ | 3,648 m |
| 標高 | 687 m → 326 m（差 361 m） |
| 勾配（20 m ごと） | 平均 9.9 %、最大 17.7 % |
| 道幅 | 中央値 4.1 m、最も狭い所 2.5 m |
| 路面と東京都の 0.25 m 標高の差 | 95 % の点で 0.06 m 以内。道の中ほどでは、路面をなだらかに整えた数か所で最大 0.38 m。道の端の近くでは、標高データに道の外の段や斜面がかかる所で最大 2.1 m |
| 路面と国土地理院の 1 m 標高の差 | 中央値 −0.04 m、95 % の点で 0.12 m 以内 |
| 道ばたの物（ガードレール、擁壁、ミラー、標識など） | 357 件。うち 300 件は写真で確認、55 件は位置を推定。残りの 2 件は実物に無い物（コースの終わりの通行止めの看板） |

道ばたの物は 1 件ごとに、種類・位置・根拠を [`data/landmarks.csv`](data/landmarks.csv) に記録しています。このファイルには道や法面の形を決める行もあり、上の件数には入れていません。数字は `tools/evidence.py` と `tools/check_road.py` で出せます。

## 入っているもの

- 路面：0.25 m 標高から求めた高さ。細かい凸凹は、走りやすいように少しならしています
- 当たり判定：ガードレール、擁壁、法面、建物、看板など。ガードレールの無い所では道の外へ落ちます
- 路面の種類：舗装（補修跡は見た目だけ）、縁石、グレーチング（滑りやすく、踏むと音と振動が出ます）、落ち葉、砂利、路肩の草
- 景色：杉と広葉樹、路肩の草、石積み・吹付・落石ネットの法面、ガードレール、カーブミラー、標識と看板、橋、頂上の茶店・石碑・ゲート、ふもとの集落
- AI：走行ラインとアイデアルライン（下り・上り）
- 台数：4 台まで（道が狭く、追い越しはできません）
- リプレイカメラ：2 組（TV 1 は遠め、TV 2 は低く近め）
- CSP：夜に点く街灯、RainFX、GrassFX、水面、霧、VAO

<table>
<tr>
<td width="50%"><img src="docs/images/village.jpg" alt="ふもとの集落" width="100%"><br>ふもとの集落</td>
<td width="50%"><img src="docs/images/night.jpg" alt="夜の集落の街灯" width="100%"><br>夜の集落の街灯</td>
</tr>
<tr>
<td width="50%"><img src="docs/images/hairpin.jpg" alt="霧の中のヘアピン" width="100%"><br>霧の中のヘアピン</td>
<td width="50%"><img src="docs/images/rain.jpg" alt="雨" width="100%"><br>雨</td>
</tr>
<tr>
<td width="50%"><img src="docs/images/slope.jpg" alt="頂上付近のヘアピン" width="100%"><br>頂上付近のヘアピン</td>
<td width="50%"><img src="docs/images/summit.jpg" alt="峠の頂上" width="100%"><br>峠の頂上</td>
</tr>
</table>

### 距離表示アプリ（Wada Distance）

コースの開発用に作ったアプリです。頂上からの距離（m）と、道の中心からの左右のずれを表示します。気になる場所を「1074 m の左」のように伝えるときに使います。

コースとは別の zip（`wada_distance-（版番号）.zip`）で配っています。入れなくてもコースは走れます。入れ方はコースと同じで、Content Manager の「設定 → Assetto Corsa → Apps」で `wada_distance` を有効にします。

## 出典

| もの | 出典 | 条件 |
|---|---|---|
| 地形・路面・木の位置 | 東京都デジタルツイン実現プロジェクト 多摩地域点群データ（東京都）を加工して作成 | CC BY 4.0 |
| 道を探し始める線、橋の位置 | © OpenStreetMap contributors | ODbL 1.0 |
| 路面の高さの照合 | 国土地理院 標高タイル | コースには入れていません |
| 地面・壁・樹皮などのテクスチャ、草木のモデル | Poly Haven（一覧は `src/wadatouge/assets.py`） | CC0 |
| 看板の書体 | Zen Maru Gothic、Noto Sans JP、Yuji Syuku、Yuji Boku、Klee One、Potta One、Yusei Magic（Google Fonts） | SIL Open Font License 1.1 |
| 位置と形の確認 | Mapillary の写真（CC BY-SA。撮影者と日付は `data/landmarks.csv`） | 見て確かめただけで、画像はコースに入れていません |

- コースを再配布・改変するときは、東京都と OpenStreetMap の表示を残してください

## 現実の道路では

このコースはシミュレーターの中で走るためのものです。実際の和田峠は、住民・登山者・自転車も通る狭い公道です。現実の公道では交通法規を守り、安全運転を心がけてください。

## ライセンス

このリポジトリのプログラムは [MIT License](LICENSE) です。非公式のコースで、Kunos Simulazioni とは関係ありません。
