import configparser
import re
import struct
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
import pytest

from wadatouge import build, fx

SOURCES = Path(fx.__file__).parent
BUILT = Path(__file__).parents[1] / "build" / "ko_wada_pass"


def parsed(text):
    ini = configparser.ConfigParser(strict=True, interpolation=None)
    ini.optionxform = str
    ini.read_string(text)
    return ini


def listed(ini):
    found = {}
    for section in ini.sections():
        for key, value in ini[section].items():
            if key.upper() == "MATERIALS" or key.endswith("_MATERIALS"):
                found[section, key] = [name.strip() for name in value.split(",") if name.strip()]
    return found


def materials_of(path):
    with open(path, "rb") as file:
        def number():
            return struct.unpack("<i", file.read(4))[0]

        def text():
            return file.read(number()).decode("utf-8", "replace")

        assert file.read(6) == b"sc6969"
        if number() > 5:
            number()
        for _ in range(number()):
            number()
            text()
            file.seek(number(), 1)
        names = []
        for _ in range(number()):
            names.append(text())
            text()
            file.seek(6, 1)
            for _ in range(number()):
                text()
                file.seek(40, 1)
            for _ in range(number()):
                text()
                number()
                text()
        return names


def roof():
    turn = np.radians(33.0)
    along, back = np.array([np.cos(turn), 0.0, np.sin(turn)]), np.array([-np.sin(turn), 0.0, np.cos(turn)])
    corners = [(0, 0, 2.4), (10.2, 0, 2.4), (10.2, 5.5, 2.95), (0, 5.5, 2.95)]
    return np.array([[40.0, 300.0, -70.0] + along * x + back * y + [0, z, 0] for x, y, z in corners])


def test_the_config_parses_without_repeated_sections_or_keys():
    ini = parsed(build.EXTENSION)
    for section in ("RAIN_FX", "GRASS_FX", "Material_Water", "INCLUDE: common/materials_track.ini", "LIGHT_SERIES_0"):
        assert section in ini
    assert ini["Material_Water"]["Materials"] == "streamwater"
    assert ini["GRASS_FX"]["ORIGINAL_GRASS_MATERIALS"] == ""


def test_the_site_config_adds_covers_drips_and_mist():
    tops = [("teahouse canopy", roof()), ("shelter", roof() + [100.0, 0.0, 0.0])]
    spots = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]), np.array([7.0, 8.0, 9.0])]
    ini = parsed(fx.config(tops, spots))
    assert not [s for s in ini.sections() if s.startswith("TRACK_OCCLUDER")]
    assert [s for s in ini.sections() if s.startswith("SMOKE_")] == ["SMOKE_0", "SMOKE_1", "SMOKE_2"]
    assert [k for k in ini["RAIN_FX"] if k.startswith("STREAM_EDGE_")] == ["STREAM_EDGE_0", "STREAM_EDGE_1"]
    for i in range(2):
        assert len(ini["RAIN_FX"][f"STREAM_EDGE_{i}"].split(",")) == 6
    assert ini["SMOKE_1"]["POSITION"] == "4.00, 5.00, 6.00"
    conditions = {ini[s]["NAME"] for s in ini.sections() if s.startswith("CONDITION_")}
    assert set(re.findall(r"[A-Z_]{4,}", ini["SMOKE_0"]["INTENSITY"])) <= conditions


def test_a_cover_follows_the_roof_it_is_made_from():
    corners = roof()
    grid = np.array([corners[0] + (corners[1] - corners[0]) * f + (corners[3] - corners[0]) * g for f in np.linspace(0, 1, 5) for g in np.linspace(0, 1, 4)])
    top = fx.lid(grid)
    assert top.shape == (4, 3)
    for corner in corners:
        assert np.linalg.norm(top - corner, axis=1).min() < 1e-6
    a, b = fx.eave(top)
    assert a[1] == pytest.approx(300.0 + 2.4) and b[1] == pytest.approx(300.0 + 2.4)
    assert np.linalg.norm(a - b) == pytest.approx(10.2)


def test_only_open_roofs_and_garages_are_covers():
    assert fx.sheltering({"walls": None, "deep": 4.9})
    assert not fx.sheltering({"walls": None, "deep": 0.8})
    assert not fx.sheltering({"walls": "v_stucco", "deep": 6.0})
    assert fx.sheltering({"walls": "v_cream", "deep": 5.0, "holes": (("front", 0.5, 3.0, 0.0, 2.4, fx.village.BAY),)})
    chosen = [name for name, house in fx.village.HOUSES.items() if fx.sheltering(house)]
    assert {"shelter", "canopy", "garage"} <= set(chosen)


def test_grass_stays_off_the_road_and_puddles_stay_on_it():
    ini = parsed(build.EXTENSION)
    grass = set(listed(ini)["GRASS_FX", "GRASS_MATERIALS"])
    blocked = set(listed(ini)["GRASS_FX", "OCCLUDING_MATERIALS"])
    rain = {key: set(names) for (section, key), names in listed(ini).items() if section == "RAIN_FX"}
    assert not grass & blocked
    assert {"road_?", "lot", "gravel", "v_gravel", "concrete", "kerb", "streamwater"} <= blocked
    assert rain["PUDDLES_MATERIALS"] <= rain["SOAKING_MATERIALS"]
    assert grass <= rain["ROUGH_MATERIALS"]
    assert not rain["ROUGH_MATERIALS"] & (rain["SMOOTH_MATERIALS"] | rain["SOAKING_MATERIALS"])
    assert not rain["SMOOTH_MATERIALS"] & rain["SOAKING_MATERIALS"]
    assert rain["LINES_MATERIALS"] == {"mark_line", "mark_stop", "mark_tomare"}


def test_every_material_in_the_config_is_named_in_the_code():
    code = "\n".join(p.read_text(encoding="utf-8") for p in sorted(SOURCES.glob("*.py")) if p.name != "fx.py")
    missing = []
    for (section, key), names in listed(parsed(build.EXTENSION)).items():
        for name in names:
            stem = name.split("?")[0]
            if not re.search(rf"""["'{{]{re.escape(stem)}""" if "?" in name else rf"""["']{re.escape(stem)}["']""", code):
                missing.append((section, key, name))
    assert not missing


def test_every_material_in_the_config_is_in_the_built_track():
    files = sorted(BUILT.glob("*.kn5"))
    if not files:
        pytest.skip("no built track")
    built = {name for path in files for name in materials_of(path)}
    assert {"streamwater", "tea_sheet", "mark_line"} <= built
    missing = []
    for (section, key), names in listed(parsed(build.EXTENSION)).items():
        for name in names:
            if not any(fnmatchcase(have, name.replace("?", "*")) for have in built):
                missing.append((section, key, name))
    assert not missing
