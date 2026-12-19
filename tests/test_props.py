import numpy as np

from wadatouge import props


class Flat:
    def put(self, points, lift=0.0):
        p = np.asarray(points, float)
        return np.c_[p[:, 0], np.full(len(p), 5.0), -p[:, 1]]


def outward(part):
    points, _, normals, tris = part
    flat = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
    return (flat * normals[tris].mean(1)).sum(1)


def test_machine_has_real_size_and_a_lit_window():
    made = props.machine(Flat(), 0.0, 0.0, -90.0, "red")
    assert set(made) == {"v_vend_red", "v_machine_lit_red", "v_base"}
    body = made["v_vend_red"][0]
    assert abs(body[:, 1].max() - 5.0 - 1.83) < 1e-6
    assert abs(np.ptp(body[:, 0]) - 1.03) < 0.01
    assert sum(len(part[3]) for part in made.values()) <= 6000


def test_faces_turn_the_way_their_normals_point():
    ground = Flat()
    for made in (props.machine(ground, 0, 0, 30.0, "white", wide=1.16), props.recycle(ground, 0, 0, 30.0), props.bench(ground, 0, 0, 30.0, 1.7, "paint_white", board="v_bench_teal"), props.bench(ground, 0, 0, 30.0, 1.9, "steel")):
        for part in made.values():
            assert (outward(part) > -1e-9).all()
            assert part[1].min() >= 0 and part[1].max() <= 1 or part[1].shape[1] == 2


def test_small_props_stay_light():
    ground = Flat()
    assert sum(len(p[3]) for p in props.recycle(ground, 0, 0, 0.0).values()) <= 2000
    assert sum(len(p[3]) for p in props.bench(ground, 0, 0, 0.0, 1.9, "steel").values()) <= 2000


def test_pictures_are_square_powers_of_two():
    for image in props.pictures(None).values():
        assert image.size in ((1024, 1024), (512, 512))
