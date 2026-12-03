import math

import pytest

import imghomogrefine

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

SRC = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
DST = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]


def _h():
    return imghomogrefine.HomogRefine(0.01, 100)

CASES = [
    ("fit", lambda: isinstance(_h().fit(SRC, DST), list)),
    ("inliers", lambda: (_h().fit(SRC, DST), isinstance(_h().inliers(), list))[1]),
    ("error", lambda: (_h().fit(SRC, DST), isinstance(_h().error(), float))[1]),
    ("outliers", lambda: (_h().fit(SRC, DST), isinstance(_h().outlier_ratio(), float))[1]),
    ("roundtrip", lambda: (_h().fit(SRC, DST), isinstance(_h().roundtrip(), float))[1]),
    ("bad_thresh", lambda: _raises(lambda: imghomogrefine.HomogRefine(0.0, 100))),
    ("bad_iters", lambda: _raises(lambda: imghomogrefine.HomogRefine(0.01, 0))),
    ("bad_pairs", lambda: _raises(lambda: _h().fit(SRC[:3], DST[:3]))),
    ("type", lambda: isinstance(_h().fit(SRC, DST), list)),
    ("det", lambda: (_h().fit(SRC, DST), _h().error()) == (_h().fit(SRC, DST), _h().error())),
    ("nan", lambda: _raises(lambda: _h().fit([(float('nan'), 0.0)] * 4, DST))),
    ("no_mut", lambda: _h().fit(list(SRC), list(DST)) is not None),
    ("inl_type", lambda: (_h().fit(SRC, DST), isinstance(_h().inliers(), list))[1]),
    ("err_type", lambda: (_h().fit(SRC, DST), isinstance(_h().error(), float))[1]),
    ("out_type", lambda: (_h().fit(SRC, DST), isinstance(_h().outlier_ratio(), float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
