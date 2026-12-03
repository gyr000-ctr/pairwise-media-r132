"""Contract tests for imgcornerharris covering the task's measurable constraints.

These are pure-stdlib tests (the package itself is stdlib-only).  They encode
the README constraints: eigenvalue-based response with an analytic oracle,
non-maximum suppression, pairwise minimum spacing, sub-pixel accuracy on
known corners, empty result on flat images, the 10k-pixel latency bound and
distinguishable window/threshold errors.
"""

import math
import random
import time

import pytest

import imgcornerharris as ich
from imgcornerharris import HarrisCorner


# ---------------------------------------------------------------------------
# Independent brute-force oracle (same textbook conventions as the package:
# raw 3x3 Sobel with edge replication, radius-window box tensor, eigenvalue
# Harris response).  Written straight from the formulas.
# ---------------------------------------------------------------------------


def _brute_response(image, window=1, k=0.04):
    h = len(image)
    w = len(image[0])
    a = [list(map(float, row)) for row in image]

    def at(r, c):
        r = 0 if r < 0 else h - 1 if r >= h else r
        c = 0 if c < 0 else w - 1 if c >= w else c
        return a[r][c]

    gx = [[0.0] * w for _ in range(h)]
    gy = [[0.0] * w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            gx[r][c] = (
                at(r - 1, c + 1) + 2 * at(r, c + 1) + at(r + 1, c + 1)
                - at(r - 1, c - 1) - 2 * at(r, c - 1) - at(r + 1, c - 1)
            )
            gy[r][c] = (
                at(r + 1, c - 1) + 2 * at(r + 1, c) + at(r + 1, c + 1)
                - at(r - 1, c - 1) - 2 * at(r - 1, c) - at(r - 1, c + 1)
            )

    out = [[0.0] * w for _ in range(h)]
    rad = window
    for r in range(h):
        for c in range(w):
            sxx = syy = sxy = 0.0
            for rr in range(max(0, r - rad), min(h, r + rad + 1)):
                for cc in range(max(0, c - rad), min(w, c + rad + 1)):
                    ix = gx[rr][cc]
                    iy = gy[rr][cc]
                    sxx += ix * ix
                    syy += iy * iy
                    sxy += ix * iy
            tr = sxx + syy
            disc = math.hypot(sxx - syy, 2.0 * sxy)
            l1 = (tr + disc) / 2.0
            l2 = (tr - disc) / 2.0
            out[r][c] = l1 * l2 - k * tr * tr
    return out


RECT_SCENE = (
    52,
    [(8, 8, 20, 20), (26, 10, 40, 26), (10, 30, 24, 44), (30, 30, 44, 44)],
)


def _rect_image(size, rects):
    img = [[0.0] * size for _ in range(size)]
    for x0, y0, x1, y1 in rects:
        for r in range(y0, y1):
            for c in range(x0, x1):
                img[r][c] = 1.0
    truth = []
    for x0, y0, x1, y1 in rects:
        truth.extend(
            [
                (float(x0), float(y0)),
                (float(x1 - 1), float(y0)),
                (float(x0), float(y1 - 1)),
                (float(x1 - 1), float(y1 - 1)),
            ]
        )
    return img, truth


def _greedy_errors(truth, corners):
    got = [(float(c[0]), float(c[1])) for c in corners]
    used = set()
    errs = []
    for tx, ty in truth:
        best = None
        bi = -1
        for i, (gx, gy) in enumerate(got):
            if i in used:
                continue
            d = math.hypot(gx - tx, gy - ty)
            if best is None or d < best:
                best = d
                bi = i
        used.add(bi)
        errs.append(best if best is not None else 99.0)
    return errs


# ---------------------------------------------------------------------------
# Response / structure
# ---------------------------------------------------------------------------


def test_response_matches_bruteforce_analytic():
    random.seed(7)
    img = [[random.random() for _ in range(12)] for _ in range(10)]
    h = HarrisCorner(1, 0.04, 2)
    mine = h.response(img)
    oracle = _brute_response(img, 1, 0.04)
    max_diff = max(
        abs(mine[r][c] - oracle[r][c]) for r in range(10) for c in range(12)
    )
    assert max_diff <= 1e-9, max_diff


def test_response_is_eigenvalue_formula_from_structure():
    img, _ = _rect_image(RECT_SCENE[0], RECT_SCENE[1])
    h = HarrisCorner(1, 0.04, 2)
    resp = h.response(img)
    mxx, mxy, myy = h.structure(img)
    assert len(mxx) == len(resp) and len(mxx[0]) == len(resp[0])
    max_diff = 0.0
    for r in range(len(resp)):
        for c in range(len(resp[0])):
            a, b, d = mxx[r][c], mxy[r][c], myy[r][c]
            trace = a + d
            disc = math.hypot(a - d, 2.0 * b)
            l1, l2 = (trace + disc) / 2.0, (trace - disc) / 2.0
            expected_eig = l1 * l2 - 0.04 * trace * trace
            expected_det = a * d - b * b - 0.04 * trace * trace
            max_diff = max(
                max_diff,
                abs(resp[r][c] - expected_eig),
                abs(resp[r][c] - expected_det),
            )
    assert max_diff <= 1e-9, max_diff


def test_structure_is_list_of_three_matrices():
    h = HarrisCorner(1, 0.04, 2)
    s = h.structure([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    assert isinstance(s, list) and len(s) == 3
    assert all(isinstance(m, list) and len(m) == 3 and len(m[0]) == 3 for m in s)


# ---------------------------------------------------------------------------
# Detection quality
# ---------------------------------------------------------------------------


def test_subpixel_positions_within_half_pixel_of_truth():
    img, truth = _rect_image(RECT_SCENE[0], RECT_SCENE[1])
    h = HarrisCorner(1, 0.04, 2)
    corners = h.corners(img)
    assert isinstance(corners, list)
    assert len(corners) == len(truth) == 16
    errs = _greedy_errors(truth, corners)
    assert max(errs) <= 0.5, errs


def test_checkerboard_junctions_subpixel():
    size, cell = 48, 8
    img = [
        [1.0 if ((r // cell) + (c // cell)) % 2 == 0 else 0.0 for c in range(size)]
        for r in range(size)
    ]
    h = HarrisCorner(1, 0.04, 2)
    corners = h.corners(img)
    # Pixel-center coordinates put the block intersection at half-integers
    # (j*cell - 0.5, i*cell - 0.5); the symmetric plateau refinement lands
    # exactly on the junction.
    truth = [
        (j * cell - 0.5, i * cell - 0.5)
        for i in range(1, size // cell)
        for j in range(1, size // cell)
    ]
    assert len(corners) == len(truth) == 25
    errs = _greedy_errors(truth, corners)
    assert max(errs) <= 0.5, errs


def test_pairwise_spacing_respects_min_dist():
    img, _ = _rect_image(RECT_SCENE[0], RECT_SCENE[1])
    for min_dist in (2, 4, 6):
        h = HarrisCorner(1, 0.04, min_dist)
        corners = h.corners(img)
        assert h.min_distance_ok(img) is True
        for i in range(len(corners)):
            for j in range(i + 1, len(corners)):
                d = math.hypot(
                    corners[i][0] - corners[j][0],
                    corners[i][1] - corners[j][1],
                )
                assert d >= min_dist - 1e-9, (min_dist, d)


def test_flat_image_has_no_corners():
    h = HarrisCorner(1, 0.04, 2)
    for value in (0.0, 0.5, 1.0):
        flat = [[value] * 8 for _ in range(8)]
        assert h.corners(flat) == []
        assert h.response(flat) == [[0.0] * 8 for _ in range(8)]


def test_deterministic_and_does_not_mutate_input():
    img, _ = _rect_image(32, [(6, 6, 20, 20)])
    snapshot = [row[:] for row in img]
    h = HarrisCorner(1, 0.04, 2)
    first = h.corners(img)
    second = h.corners(img)
    assert first == second
    assert img == snapshot
    h.response(img)
    h.structure(img)
    assert img == snapshot


def test_corner_coordinate_object_compatibility():
    img, _ = _rect_image(32, [(6, 6, 20, 20)])
    c = HarrisCorner(1, 0.04, 2).corners(img)[0]
    assert isinstance(c, list)
    x, y = c
    assert c[0] == x and c[1] == y
    assert c.x == x and c.y == y
    assert c.col == x and c.row == y
    assert c["x"] == x and c["y"] == y
    assert c["response"] == c.response


# ---------------------------------------------------------------------------
# Performance
# ---------------------------------------------------------------------------


def test_10k_pixels_under_700ms():
    random.seed(3)
    img = [[random.random() for _ in range(100)] for _ in range(100)]
    h = HarrisCorner(1, 0.04, 2)
    h.corners(img)  # warm up
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        h.corners(img)
        best = min(best, (time.perf_counter() - t0) * 1000.0)
    assert best < 700.0, best


# ---------------------------------------------------------------------------
# Errors: distinguishable window vs threshold
# ---------------------------------------------------------------------------


def test_invalid_window_raises_distinct_error():
    with pytest.raises(ich.InvalidWindowError):
        HarrisCorner(0, 0.04, 2)
    with pytest.raises(ich.InvalidWindowError):
        HarrisCorner(-3, 0.04, 2)
    with pytest.raises(ValueError):
        HarrisCorner(0, 0.04, 2)


def test_invalid_threshold_raises_distinct_error():
    h = HarrisCorner(1, 0.04, 2)
    with pytest.raises(ich.InvalidThresholdError):
        h.corners([[0.1, 0.2], [0.3, 0.4]], threshold=-1.0)
    with pytest.raises(ich.InvalidThresholdError):
        h.corners([[0.1, 0.2], [0.3, 0.4]], threshold=float("nan"))
    with pytest.raises(ich.InvalidThresholdError):
        HarrisCorner(1, 0.04, 2, threshold=-0.5)
    with pytest.raises(ValueError):
        h.corners([[0.1, 0.2], [0.3, 0.4]], threshold="big")


def test_window_and_threshold_errors_are_distinguishable():
    window_err = threshold_err = None
    try:
        HarrisCorner(0, 0.04, 2)
    except ich.InvalidWindowError as exc:
        window_err = type(exc)
    h = HarrisCorner(1, 0.04, 2)
    try:
        h.corners([[0.1, 0.2], [0.3, 0.4]], threshold=-1)
    except ich.InvalidThresholdError as exc:
        threshold_err = type(exc)
    assert window_err is not None and threshold_err is not None
    assert window_err is not threshold_err
    assert issubclass(window_err, ValueError) and issubclass(threshold_err, ValueError)
    assert ich.WindowError is ich.InvalidWindowError
    assert ich.ThresholdError is ich.InvalidThresholdError


def test_invalid_images_and_k():
    h = HarrisCorner(1, 0.04, 2)
    with pytest.raises(ich.InvalidImageError):
        h.corners([])
    with pytest.raises(ich.InvalidImageError):
        h.corners([[float("nan")]])
    with pytest.raises(ich.InvalidImageError):
        h.corners([[1.0, 2.0], [3.0]])
    with pytest.raises(ich.InvalidKError):
        HarrisCorner(1, 0.0, 2)
    with pytest.raises(ich.InvalidMinDistError):
        HarrisCorner(1, 0.04, -1)
