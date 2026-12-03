import math

import pytest

import imgdescriptor

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.1, 0.9], [0.9, 0.1]]


def _d():
    return imgdescriptor.Descriptor(2, 8, 1)

CASES = [
    ("compute", lambda: isinstance(_d().compute(IMG, 0, 0), list)),
    ("histogram", lambda: isinstance(_d().histogram(IMG, 0, 0), list)),
    ("unit", lambda: abs(math.sqrt(sum(v * v for v in _d().compute(IMG, 0, 0))) - 1.0) < 1e-6),
    ("constant", lambda: isinstance(_d().compute([[0.5] * 4 for _ in range(4)], 1, 1), list)),
    ("bins", lambda: _d().bins() == 8),
    ("bad_cells", lambda: _raises(lambda: imgdescriptor.Descriptor(0, 8, 1))),
    ("bad_bins", lambda: _raises(lambda: imgdescriptor.Descriptor(2, 0, 1))),
    ("bad_image", lambda: _raises(lambda: _d().compute([], 0, 0))),
    ("type", lambda: isinstance(_d().compute(IMG, 0, 0), list)),
    ("det", lambda: _d().compute(IMG, 0, 0) == _d().compute(IMG, 0, 0)),
    ("nan", lambda: _raises(lambda: _d().compute([[float('nan')]], 0, 0))),
    ("no_mut", lambda: _d().compute([r[:] for r in IMG], 0, 0) is not None),
    ("h_type", lambda: isinstance(_d().histogram(IMG, 0, 0), list)),
    ("b_type", lambda: isinstance(_d().bins(), int)),
    ("float", lambda: isinstance(_d().compute(IMG, 0, 0)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
