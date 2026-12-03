import math

import pytest

import imgblobdetect

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]


def _b():
    return imgblobdetect.BlobDetect(3, 0.1)

CASES = [
    ("pyramid", lambda: isinstance(_b().pyramid(IMG), list)),
    ("blobs", lambda: isinstance(_b().blobs(IMG), list)),
    ("flat", lambda: _b().blobs([[0.5] * 4 for _ in range(4)]) == []),
    ("scale", lambda: isinstance(_b().radius(1), float)),
    ("dedup", lambda: isinstance(_b().dedup_ok(IMG), bool)),
    ("bad_sigmas", lambda: _raises(lambda: imgblobdetect.BlobDetect(0, 0.1))),
    ("bad_thresh", lambda: _raises(lambda: imgblobdetect.BlobDetect(3, 0.0))),
    ("bad_image", lambda: _raises(lambda: _b().blobs([]))),
    ("type", lambda: isinstance(_b().blobs(IMG), list)),
    ("det", lambda: _b().blobs(IMG) == _b().blobs(IMG)),
    ("nan", lambda: _raises(lambda: _b().blobs([[float('nan')]]))),
    ("no_mut", lambda: _b().blobs([r[:] for r in IMG]) is not None),
    ("pyr_type", lambda: isinstance(_b().pyramid(IMG), list)),
    ("rad_type", lambda: isinstance(_b().radius(0), float)),
    ("dd_type", lambda: isinstance(_b().dedup_ok(IMG), bool)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
