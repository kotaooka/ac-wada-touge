import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from test_road import synthetic

from wadatouge.kn5 import read_kn5
from wadatouge.landmarks import load
from wadatouge.road import extract_road
from wadatouge.track import LAYOUTS, TRACK_ID, install, layout_nodes, write_track


@pytest.fixture(scope="module")
def road():
    dem, line, *_ = synthetic(4.0, 0.0)
    return extract_road(dem, line)


SHORT = {
    "downhill": dict(LAYOUTS["downhill"], start=40, finish=230, pit=30, spacing=6, spawn="road"),
    "uphill": dict(LAYOUTS["uphill"], start=240, finish=40, pit=252, spacing=6, spawn="road"),
}


@pytest.mark.parametrize("name,sign", [("downhill", 1), ("uphill", -1)])
def test_cars_spawn_above_the_road_facing_the_finish(road, name, sign):
    nodes = {n.name: n.matrix for n in layout_nodes(road, SHORT[name], (0.0, 0.0))}
    for key in ("AC_START_0", "AC_PIT_0", "AC_HOTLAP_START_0"):
        m = nodes[key]
        assert np.sign(m[2, 0]) == sign
        assert np.linalg.det(m[:3, :3]) == pytest.approx(1, abs=1e-4)
        i = np.argmin(np.hypot(road.centre[:, 0] - m[3, 0], road.centre[:, 1] + m[3, 2]))
        assert 0.1 < m[3, 1] - road.heights[i].mean() < 1.5
    finish = (nodes["AC_AB_FINISH_L"][3, 0] + nodes["AC_AB_FINISH_R"][3, 0]) / 2
    assert sign * (finish - nodes["AC_START_0"][3, 0]) > 100


def test_output_lists_credits_and_every_model_exists(road, tmp_path):
    out = write_track(tmp_path, road, [], [], {}, layouts=SHORT, origin=(0.0, 0.0))
    for name in SHORT:
        ui = json.loads((out / "ui" / name / "ui_track.json").read_text(encoding="utf-8"))
        assert "東京都" in ui["description"] and "OpenStreetMap" in ui["description"]
        assert "Tokyo Metropolitan Government" in ui["description"] and "CC BY 4.0" in ui["description"]
        assert ui["description"].index("Wada Pass") < ui["description"].index("和田峠") and ui["year"] == 2026
        text = (out / f"models_{name}.ini").read_text()
        for row in text.splitlines():
            if row.startswith("FILE="):
                read_kn5(out / row[5:])
        assert (out / name / "data" / "surfaces.ini").exists()
        assert (out / name / "map.png").exists()


def test_install_changes_nothing_while_the_game_runs(tmp_path, monkeypatch):
    monkeypatch.setattr("wadatouge.track.game_running", lambda: True)
    src = tmp_path / "build" / TRACK_ID
    src.mkdir(parents=True)
    old = tmp_path / "game" / "content" / "tracks" / TRACK_ID
    old.mkdir(parents=True)
    (old / "old.txt").write_text("old")
    with pytest.raises(RuntimeError, match="running"):
        install(src, tmp_path / "game", replace=True)
    assert (old / "old.txt").read_text() == "old"


def test_install_refuses_to_overwrite_unless_asked(tmp_path, monkeypatch):
    monkeypatch.setattr("wadatouge.track.game_running", lambda: False)
    src = tmp_path / "build" / TRACK_ID
    src.mkdir(parents=True)
    (src / "new.txt").write_text("new")
    game = tmp_path / "game"
    old = game / "content" / "tracks" / TRACK_ID
    old.mkdir(parents=True)
    (old / "old.txt").write_text("old")
    with pytest.raises(FileExistsError):
        install(src, game)
    assert (old / "old.txt").exists()
    install(src, game, replace=True)
    assert (old / "new.txt").exists() and not (old / "old.txt").exists()


def test_timed_section_starts_and_ends_at_the_gate():
    gate = next(r for r in load("data/landmarks.csv") if r["kind"] == "gate")
    up, down = LAYOUTS["uphill"], LAYOUTS["downhill"]
    assert up["start"] == down["finish"] == gate["start"]
    assert up["finish"] == down["start"]
    assert up["spawn"] == "plaza" and down["spawn"] == "lot"


def test_the_card_in_the_track_list_shows_a_picture_of_the_course(road, tmp_path):
    from PIL import Image

    from wadatouge.track import PREVIEWS

    out = write_track(tmp_path, road, [], [], {}, layouts=SHORT, origin=(0.0, 0.0))
    for name in ("downhill", "uphill"):
        assert (PREVIEWS / f"preview_{name}.png").exists()
    for name in SHORT:
        card = Image.open(out / "ui" / name / "preview.png")
        assert card.size == (355, 200)
        if (PREVIEWS / f"preview_{name}.png").exists():
            assert len(card.convert("RGB").getcolors(100000) or range(999)) > 500


@pytest.mark.parametrize("name,sign", [("downhill", 1), ("uphill", -1)])
def test_a_race_starts_in_single_file_on_the_road_before_the_start_line(road, name, sign):
    layout = dict(SHORT[name], grid=SHORT[name]["start"] - sign * 12)
    nodes = {n.name: n.matrix for n in layout_nodes(road, layout, (0.0, 0.0))}
    along = []
    for i in range(4):
        m = nodes[f"AC_START_{i}"]
        k = np.argmin(np.hypot(road.centre[:, 0] - m[3, 0], road.centre[:, 1] + m[3, 2]))
        assert np.hypot(road.centre[k, 0] - m[3, 0], road.centre[k, 1] + m[3, 2]) < 0.3
        assert np.sign(m[2, 0]) == sign
        along.append(road.s[k])
    assert sign * (layout["start"] - along[0]) > 8
    assert np.allclose(sign * -np.diff(along), layout.get("gap", 7.0), atol=0.6)
    assert not np.allclose(nodes["AC_PIT_0"][3], nodes["AC_START_0"][3]) or layout["spawn"] == "road"


def test_the_downhill_race_grid_stands_on_the_flat_at_the_pass():
    path = Path(__file__).resolve().parents[1] / "cache" / "road.pkl"
    if not path.exists():
        pytest.skip("実測の路面が無い")
    with open(path, "rb") as file:
        real = pickle.load(file)
    middle = real.surface(np.array([0.5]))[:, 0]
    for i in range(4):
        s = LAYOUTS["downhill"]["grid"] - i * LAYOUTS["downhill"]["gap"]
        fall = np.interp(s - 2.5, real.s, middle) - np.interp(s + 2.5, real.s, middle)
        assert abs(fall) / 5.0 < 0.04
    assert LAYOUTS["downhill"]["grid"] - 3 * LAYOUTS["downhill"]["gap"] >= -15.0
