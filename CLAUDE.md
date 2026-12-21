# CLAUDE.md

東京都の点群データから和田峠（東京側）の Assetto Corsa トラックを作る Python の道具。仕様は SPEC.md、計画は docs/plans/。

## 作業ルール
- 進め方・確かめ方・Issue・コミットの規則は app-dev-workflow スキルに従う。ここにはこのリポジトリ固有のことだけを書く。
- 確かめ方：`uv run pytest -q`、`uvx ruff check .`、AC での読み込みと走行。
- README は使う人向け、開発の手順は `docs/development.md`。

## コミット
- 作者・コミッタは `kotaooka <115392256+kotaooka@users.noreply.github.com>`。

## 分かっている事実
- 座標：東 = +X、上 = +Y、北 = -Z。スタートやピットのノードは行列の 3 行目（+Z）が進行方向。行列は行ベクトル形式で、位置は 4 行目。
- 面は表から見て反時計回り。kn5 は版 6、1 メッシュ 65,535 頂点まで。
- 路面の名前は `1ROAD_…` のように数字 + surfaces.ini の KEY で始める。それ以外の名前のメッシュには当たり判定が無い。
- 区間タイムは `AC_AB_START_L/R` と `AC_AB_FINISH_L/R`。
- OSM の中心線は実際の路面から最大 9 m ほどずれている。路面は標高データから求め直す。
- 東京都の標高データは橋の上も地面として入っており、路面は途切れない。峠の西端（神奈川県側）はデータが無い。
