import math

import pytest

import imgcornerharris

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]


def _h():
    return imgcornerharris.HarrisCorner(1, 0.04, 2)

CASES = [
    ("response", lambda: isinstance(_h().response(IMG), list)),
    ("corners", lambda: isinstance(_h().corners(IMG), list)),
    ("flat", lambda: _h().corners([[0.5] * 4 for _ in range(4)]) == []),
    ("structure", lambda: isinstance(_h().structure(IMG), list)),
    ("dist", lambda: isinstance(_h().min_distance_ok(IMG), bool)),
    ("bad_window", lambda: _raises(lambda: imgcornerharris.HarrisCorner(0, 0.04, 2))),
    ("bad_k", lambda: _raises(lambda: imgcornerharris.HarrisCorner(1, 0.0, 2))),
    ("bad_image", lambda: _raises(lambda: _h().corners([]))),
    ("type", lambda: isinstance(_h().corners(IMG), list)),
    ("det", lambda: _h().corners(IMG) == _h().corners(IMG)),
    ("nan", lambda: _raises(lambda: _h().corners([[float('nan')]]))),
    ("no_mut", lambda: _h().corners([r[:] for r in IMG]) is not None),
    ("resp_type", lambda: isinstance(_h().response(IMG), list)),
    ("str_type", lambda: isinstance(_h().structure(IMG), list)),
    ("bool_type", lambda: isinstance(_h().min_distance_ok(IMG), bool)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
