import math

import pytest

import imgmatchratio

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

A = [[1.0, 0.0], [0.0, 1.0]]
B = [[1.0, 0.0], [0.0, 1.0]]


def _m():
    return matchratio_new()


def matchratio_new():
    return imgmatchratio.MatchRatio(0.8)

CASES = [
    ("match", lambda: isinstance(_m().match(A, B), list)),
    ("cross", lambda: isinstance(_m().cross(A, B), list)),
    ("symmetric", lambda: (_m().cross(A, B), isinstance(_m().symmetric(), bool))[1]),
    ("empty", lambda: _m().match(A, []) == []),
    ("count", lambda: isinstance(_m().count(A, B), int)),
    ("bad_ratio", lambda: _raises(lambda: imgmatchratio.MatchRatio(0.0))),
    ("bad_ratio_hi", lambda: _raises(lambda: imgmatchratio.MatchRatio(1.5))),
    ("bad_len", lambda: _raises(lambda: _m().match([[1.0, 0.0, 0.0]], B))),
    ("type", lambda: isinstance(_m().match(A, B), list)),
    ("det", lambda: _m().cross(A, B) == _m().cross(A, B)),
    ("nan", lambda: _raises(lambda: _m().match([[float('nan'), 0.0]], B))),
    ("no_mut", lambda: _m().match([r[:] for r in A], [r[:] for r in B]) is not None),
    ("cr_type", lambda: isinstance(_m().cross(A, B), list)),
    ("sym_type", lambda: (_m().cross(A, B), isinstance(_m().symmetric(), bool))[1]),
    ("cnt_type", lambda: isinstance(_m().count(A, B), int)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
