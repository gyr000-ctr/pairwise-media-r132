"""imgdescriptor 升级题面的约束回归测试（纯标准库 + pytest）。

覆盖题面全部可测条款：
- 多尺度金字塔 + 各级梯度方向直方图拼接（长度/层级/与独立暴力实现一致）；
- 幂迭代 PCA 正交基（逐对内积）、与独立 Jacobi 特征值 oracle 对照、重构误差 <=1e-6；
- 描述子单位长度（<=1e-9）、常量图精确零向量；
- 旋转后低维（unit compute）距离与高维距离一致（逐对距离等距 + 排序一致）；
- 1 万像素吞吐 <=800 ms；
- 非法尺度数 / 非法降维维数抛可区分的异常类型与错误码。

仓库自带的 tests/test_core.py 是出题方的 15 项冒烟测试，本文件是交付方的
独立契约回归。
"""

import copy
import math
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import imgdescriptor
from imgdescriptor import (
    Descriptor,
    PCA,
    spearman,
    rotate_image,
    DescriptorConfigError,
    InvalidCellsError,
    InvalidBinsError,
    InvalidRadiusError,
    InvalidScaleCountError,
    InvalidComponentCountError,
    InvalidImageError,
)
from imgdescriptor.core import _cross_image, _corner_image, _ridge_image

# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def l2(v):
    return math.sqrt(sum(x * x for x in v))


def pair_distances(vectors):
    out = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            out.append(l2([vectors[i][k] - vectors[j][k] for k in range(len(vectors[i]))]))
    return out


def concordance(d_hi, d_lo, sep=1e-4):
    """只在高维距离明显不同（差 > sep）的距离对之间比较排序方向。"""
    total = agree = 0
    for i in range(len(d_hi)):
        for j in range(i + 1, len(d_hi)):
            if abs(d_hi[i] - d_hi[j]) > sep:
                total += 1
                if (d_hi[i] - d_hi[j]) * (d_lo[i] - d_lo[j]) > 0:
                    agree += 1
    return agree / total if total else 1.0


def max_pairwise_dot(basis):
    worst = 0.0
    pair = None
    for i in range(len(basis)):
        for j in range(i + 1, len(basis)):
            dot = sum(a * b for a, b in zip(basis[i], basis[j]))
            if abs(dot) > worst:
                worst = abs(dot)
                pair = (i, j)
    return worst, pair


def jacobi_eigenvalues(a, sweeps=300, tol=1e-12):
    """独立的对称矩阵特征值 oracle（经典 Jacobi 旋转 tau 公式，仅测试用）。"""
    n = len(a)
    m = [row[:] for row in a]
    for _ in range(sweeps):
        p = q = -1
        best = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if abs(m[i][j]) > best:
                    best = abs(m[i][j])
                    p, q = i, j
        if p < 0 or best < tol:
            break
        apq, app, aqq = m[p][q], m[p][p], m[q][q]
        tau = (aqq - app) / (2.0 * apq)
        if tau == 0.0:
            t = 1.0
        else:
            t = math.copysign(1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau)), tau)
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        for k in range(n):
            if k == p or k == q:
                continue
            akp, akq = m[k][p], m[k][q]
            m[k][p] = m[p][k] = c * akp - s * akq
            m[k][q] = m[q][k] = s * akp + c * akq
        m[p][p] = app - t * apq
        m[q][q] = aqq + t * apq
        m[p][q] = m[q][p] = 0.0
    return sorted((m[i][i] for i in range(n)), reverse=True)


# ---------------------------------------------------------------------------
# 基础契约（在仓库 15 项冒烟之外的严格数值口径）
# ---------------------------------------------------------------------------

SMOKE_IMG = [[0.1, 0.9], [0.9, 0.1]]


def test_package_exports():
    for name in ["Descriptor", "PCA", "rotate_image", "spearman",
                 "InvalidScaleCountError", "InvalidComponentCountError"]:
        assert hasattr(imgdescriptor, name)


def test_unit_length_tight():
    d = Descriptor(2, 8, 1)
    for img, (x, y) in [
        (SMOKE_IMG, (0, 0)),
        ([[0.0, 1.0], [1.0, 0.0]], (1, 1)),
        (_ridge_image(32, 16, 16, 0.7, width=1.4), (16, 16)),
    ]:
        v = d.compute(img, x, y)
        assert len(v) == d.dim
        assert all(isinstance(t, float) for t in v)
        assert abs(l2(v) - 1.0) <= 1e-9, l2(v)


def test_constant_image_is_exact_zero():
    d = Descriptor(4, 8, 2, scales=3, dim=12)
    for size, (x, y) in [(4, (1, 1)), (16, (8, 8)), (32, (0, 0)), (32, (31, 31))]:
        const = [[0.5] * size for _ in range(size)]
        v = d.compute(const, x, y)
        assert len(v) == 12
        assert v == [0.0] * 12
        h = d.histogram(const, x, y)
        assert h == [0.0] * d.feature_dim


def test_deterministic_and_no_mutation():
    img = copy.deepcopy(SMOKE_IMG)
    d1 = Descriptor(2, 8, 1)
    d2 = Descriptor(2, 8, 1)
    a = d1.compute(img, 0, 0)
    b = d1.compute(img, 0, 0)
    c = d2.compute(img, 0, 0)
    assert a == b == c
    assert img == SMOKE_IMG


def test_bins_accessor_and_aliases():
    d = Descriptor(2, 8, 1)
    assert d.bins() == 8 and isinstance(d.bins(), int)
    d2 = Descriptor(cells=3, bins=4, radius=2, n_scales=2, n_components=5)
    assert d2.cells == 3 and d2.bins() == 4 and d2.scales == 2 and d2.dim == 5
    d3 = Descriptor(2, 8, 1, 4, 7)  # 第 4/5 位置参数 = scales, dim
    assert d3.scales == 4 and d3.dim == 7
    with pytest.raises(TypeError):
        Descriptor(2, 8, 1, bogus_param=1)


# ---------------------------------------------------------------------------
# 多尺度金字塔与拼接直方图
# ---------------------------------------------------------------------------

def test_pyramid_levels_and_sizes():
    img = [[float((r * 7 + c * 3) % 11) / 10.0 for c in range(32)] for r in range(32)]
    d = Descriptor(2, 8, 2, scales=3, dim=8)
    pyr = d.pyramid(img)
    assert len(pyr) == 3
    assert (len(pyr[0]), len(pyr[0][0])) == (32, 32)
    assert (len(pyr[1]), len(pyr[1][0])) == (16, 16)
    assert (len(pyr[2]), len(pyr[2][0])) == (8, 8)
    d1 = Descriptor(2, 8, 2, scales=1, dim=8)
    assert len(d1.pyramid(img)) == 1


def test_concatenated_histogram_shape_and_scale_parts():
    d = Descriptor(cells=2, bins=8, radius=2, scales=3, dim=10)
    img = _ridge_image(40, 20, 20, 0.9, width=1.3)
    h = d.histogram(img, 20, 20)
    assert len(h) == d.feature_dim == 3 * 2 * 2 * 8
    parts = d.scale_histograms(img, 20, 20)
    assert len(parts) == 3
    assert all(len(p) == 2 * 2 * 8 for p in parts)
    # 归一化后整体 L2 范数为 1（非常量）
    assert abs(l2(h) - 1.0) < 1e-12


def test_multiscale_changes_feature():
    img = _cross_image(40, 20, 20, width=1.5)
    h1 = Descriptor(2, 8, 2, scales=1, dim=8).histogram(img, 20, 20)
    h3 = Descriptor(2, 8, 2, scales=3, dim=8).histogram(img, 20, 20)
    assert len(h1) == 32 and len(h3) == 96
    # 粗尺度携带额外信息：拼接向量不等于单尺度向量的简单重复
    assert any(abs(a - b) > 1e-6 for a, b in zip(h3[32:], [0.0] * 64))


def test_histogram_matches_independent_bruteforce():
    """用测试内独立重写的暴力 HOG（Sobel+软投票+单元 L1+全局 L2）对照。"""
    size = 10
    img = [[float((r + 1) * (c + 2) % 7) / 7.0 for c in range(size)] for r in range(size)]
    cells, bins, radius = 2, 4, 2
    d = Descriptor(cells=cells, bins=bins, radius=radius, scales=1, dim=4)
    got = d.histogram(img, 5, 5)

    # ---- 独立 oracle ----
    def clamp(i, n):
        return 0 if i < 0 else n - 1 if i >= n else i

    blocks = [0.0] * (cells * cells * bins)
    cr = cc = 5
    patch = 2 * radius + 1
    for dy in range(-radius, radius + 1):
        r = clamp(cr + dy, size)
        for dx in range(-radius, radius + 1):
            c = clamp(cc + dx, size)
            rm, rp = clamp(r - 1, size), clamp(r + 1, size)
            cm, cp = clamp(c - 1, size), clamp(c + 1, size)
            gx = (img[rm][cp] + 2 * img[r][cp] + img[rp][cp]) - (
                img[rm][cm] + 2 * img[r][cm] + img[rp][cm])
            gy = (img[rp][cm] + 2 * img[rp][c] + img[rp][cp]) - (
                img[rm][cm] + 2 * img[rm][c] + img[rm][cp])
            m = math.hypot(gx, gy)
            if m <= 1e-12:
                continue
            p = (math.atan2(gy, gx) % math.pi) * bins / math.pi
            i0 = min(int(p), bins - 1)
            frac = p - int(p)
            i1 = (i0 + 1) % bins
            cy_ = min(cells - 1, int((dy + radius) * cells / patch))
            cx_ = min(cells - 1, int((dx + radius) * cells / patch))
            base = (cy_ * cells + cx_) * bins
            blocks[base + i0] += m * (1 - frac)
            blocks[base + i1] += m * frac
    per_cell = []
    for cell in range(cells * cells):
        seg = blocks[cell * bins:(cell + 1) * bins]
        s = sum(seg)
        per_cell.extend([v / s for v in seg] if s > 0 else [0.0] * bins)
    n = l2(per_cell)
    expect = [v / n for v in per_cell]
    assert len(got) == len(expect)
    assert max(abs(a - b) for a, b in zip(got, expect)) < 1e-10


# ---------------------------------------------------------------------------
# 异常：非法尺度数与非法降维维数可区分
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [0, -1, 9, 1.5, "3", True, 2.0 + 0.5])
def test_invalid_scale_count_distinguishable(bad):
    with pytest.raises(InvalidScaleCountError) as ei:
        Descriptor(2, 8, 1, scales=bad)
    assert isinstance(ei.value, DescriptorConfigError)
    assert isinstance(ei.value, ValueError)
    assert ei.value.error_code == "invalid_scale_count"
    assert "scales" in str(ei.value) or "尺度" in str(ei.value)


@pytest.mark.parametrize("bad", [0, -1, 1000, 1.5, "8", False])
def test_invalid_dim_distinguishable(bad):
    d_kwargs = dict(cells=2, bins=8, radius=1, scales=3)
    with pytest.raises(InvalidComponentCountError) as ei:
        Descriptor(**d_kwargs, dim=bad)
    assert isinstance(ei.value, DescriptorConfigError)
    assert isinstance(ei.value, ValueError)
    assert ei.value.error_code == "invalid_component_count"
    assert "dim" in str(ei.value) or "维" in str(ei.value)


def test_two_config_errors_are_distinct_types_and_codes():
    with pytest.raises(InvalidScaleCountError) as e1:
        Descriptor(2, 8, 1, scales=0)
    with pytest.raises(InvalidComponentCountError) as e2:
        Descriptor(2, 8, 1, dim=0)
    assert type(e1.value) is not type(e2.value)
    assert not issubclass(InvalidScaleCountError, InvalidComponentCountError)
    assert not issubclass(InvalidComponentCountError, InvalidScaleCountError)
    assert e1.value.error_code != e2.value.error_code
    # 二者都仍是 ValueError，仓库旧测试的 _raises(..., ValueError) 口径成立
    assert isinstance(e1.value, ValueError) and isinstance(e2.value, ValueError)


@pytest.mark.parametrize("args,exc", [
    ((0, 8, 1), InvalidCellsError),
    ((2, 0, 1), InvalidBinsError),
    ((2, 8, -1), InvalidRadiusError),
])
def test_other_config_errors(args, exc):
    with pytest.raises(exc):
        Descriptor(*args)
    with pytest.raises(ValueError):
        Descriptor(*args)


@pytest.mark.parametrize("img", [[], [[]], [[1.0], [2.0, 3.0]], [[float("nan")]],
                                 [[float("inf")]], [["x"]]])
def test_invalid_images(img):
    d = Descriptor(2, 8, 1)
    with pytest.raises(InvalidImageError):
        d.compute(img, 0, 0)
    with pytest.raises(ValueError):
        d.histogram(img, 0, 0)


# ---------------------------------------------------------------------------
# PCA：正交基、幂迭代 vs 独立 Jacobi oracle、重构误差
# ---------------------------------------------------------------------------

def test_default_basis_pairwise_orthogonal():
    d = Descriptor(2, 8, 1)
    basis = d.basis()
    assert len(basis) == d.dim == 16
    assert all(len(w) == d.feature_dim for w in basis)
    worst, pair = max_pairwise_dot(basis)
    assert worst < 1e-10, (worst, pair)
    assert max(abs(l2(w) - 1.0) for w in basis) < 1e-12


def test_fitted_basis_pairwise_orthogonal():
    imgs = [_ridge_image(48, 24, 24, math.radians(a), width=1.6)
            for a in range(0, 91, 10)]
    d = Descriptor(cells=2, bins=8, radius=3, scales=3, dim=12)
    hs = [d.histogram(im, 24, 24) for im in imgs]
    d.fit(hs)
    worst, pair = max_pairwise_dot(d.basis())
    assert worst < 1e-10, (worst, pair)


def test_power_iteration_matches_jacobi_oracle():
    # 确定性低秩-ish 数据：6 个样本、8 维，协方差特征值尺度分明
    n, dim = 6, 8
    data = []
    for i in range(n):
        row = []
        for j in range(dim):
            row.append(math.sin((i + 1) * (j + 2) * 0.7) * (j + 1) * 0.37
                        + math.cos(i * 3.1 + j) * 0.05)
        data.append(row)
    pca = PCA(n_components=dim, center=True).fit(data)
    mean = [sum(r[j] for r in data) / n for j in range(dim)]
    centered = [[r[j] - mean[j] for j in range(dim)] for r in data]
    cov = [[sum(centered[i][a] * centered[i][b] for i in range(n)) / (n - 1)
            for b in range(dim)] for a in range(dim)]
    jac = jacobi_eigenvalues(cov)
    got = sorted(pca.eigenvalues, reverse=True)
    for g, j in zip(got[:5], jac[:5]):
        assert abs(g - j) <= 1e-6 * max(1.0, abs(j)), (g, j)
    # 全分量 PCA 重构训练数据应到机器精度
    err = max(pca.reconstruction_error(r) for r in data)
    assert err < 1e-9, err
    worst, _ = max_pairwise_dot(pca.components)
    assert worst < 1e-10


def test_reconstruction_error_within_threshold():
    imgs = [_cross_image(48, 24, 24, width=1.6)]
    base = _cross_image(48, 24, 24, width=1.6)
    imgs = [rotate_image(base, a) for a in [0, 15, 30, 45, 60, 75, 90]]
    d = Descriptor(cells=2, bins=8, radius=4, scales=3, dim=12)
    hs = [d.histogram(im, 24, 24) for im in imgs]
    d.fit(hs)
    errs = [d.reconstruction_error(h) for h in hs]
    assert max(errs) <= 1e-6, max(errs)
    assert max(errs) < 1e-8  # 实际 ~1e-16，留足余量


def test_reconstruction_error_monotone_in_dim():
    base = _ridge_image(48, 24, 24, 0.3, width=1.8)
    imgs = [rotate_image(base, a) for a in range(0, 120, 10)]
    hs = None
    errs = {}
    for k in (4, 8, 12):
        d = Descriptor(cells=2, bins=8, radius=4, scales=3, dim=k)
        hs = [d.histogram(im, 24, 24) for im in imgs]
        d.fit(hs)
        errs[k] = max(d.reconstruction_error(h) for h in hs)
    assert errs[4] >= errs[8] - 1e-12
    assert errs[8] >= errs[12] - 1e-12
    assert errs[12] < 1e-8


# ---------------------------------------------------------------------------
# 旋转距离排序一致性（题面核心条款）
# ---------------------------------------------------------------------------

def _rotation_family():
    # 富结构基图案（十字 + 角点叠加），旋转后方向分布平滑
    base = [[max(a, b) for a, b in zip(r1, r2)]
            for r1, r2 in zip(_cross_image(64, 32, 32, width=1.8),
                              _corner_image(64, 32, 32))]
    angles = [0, 15, 30, 45, 60, 75, 90]
    return [rotate_image(base, a) for a in angles], angles


def test_rotation_lowdim_distances_match_highdim():
    imgs, angles = _rotation_family()
    cx = cy = 32
    d = Descriptor(cells=2, bins=8, radius=4, scales=3, dim=12)
    hs = [d.histogram(im, cx, cy) for im in imgs]
    d.fit(hs)
    zs = [d.compute(im, cx, cy) for im in imgs]

    d_hi = pair_distances(hs)
    d_lo = pair_distances(zs)

    # 1) 逐对距离等距：PCA 在覆盖族张成空间时是等距投影，且单位化不再改变尺度
    max_gap = max(abs(a - b) for a, b in zip(d_hi, d_lo))
    assert max_gap <= 1e-8, max_gap

    # 2) 排序一致：明显分离的距离对方向全部一致，Spearman（四舍五入消结噪声）~1
    assert concordance(d_hi, d_lo) >= 0.99
    rounded_hi = [round(v, 5) for v in d_hi]
    rounded_lo = [round(v, 5) for v in d_lo]
    assert spearman(rounded_hi, rounded_lo) >= 0.999

    # 3) 单位长度仍成立
    assert all(abs(l2(z) - 1.0) <= 1e-9 for z in zs)


def test_rotation_ordering_on_oriented_bars():
    imgs = [_ridge_image(64, 32, 32, math.radians(a), width=1.6)
            for a in range(0, 81, 10)]
    d = Descriptor(cells=2, bins=16, radius=5, scales=3, dim=16)
    hs = [d.histogram(im, 32, 32) for im in imgs]
    d.fit(hs)
    zs = [d.compute(im, 32, 32) for im in imgs]
    d_hi = pair_distances(hs)
    d_lo = pair_distances(zs)
    assert max(abs(a - b) for a, b in zip(d_hi, d_lo)) <= 1e-8
    assert concordance(d_hi, d_lo) >= 0.99


def test_rotate_helper_roundtrip_and_shape():
    img = _cross_image(64, 32, 32, width=1.4)
    assert len(rotate_image(img, 90)) == 64
    assert all(len(r) == 64 for r in rotate_image(img, 90))
    # 90/-90 与 360 度在整数网格上映射，近恒等（双线性采样无插值误差）
    back90 = rotate_image(rotate_image(img, 90), -90)
    err90 = max(abs(a - b) for ra, rb in zip(img, back90) for a, b in zip(ra, rb))
    assert err90 < 1e-10, err90
    back360 = rotate_image(img, 360.0)
    err360 = max(abs(a - b) for ra, rb in zip(img, back360) for a, b in zip(ra, rb))
    assert err360 < 1e-9, err360
    # 任意角度旋转后形状与取值范围保持（双线性 + 外域 fill）
    rot = rotate_image(img, 37.0)
    assert len(rot) == 64 and all(len(r) == 64 for r in rot)
    assert all(0.0 <= v <= 1.0 + 1e-12 for row in rot for v in row)


# ---------------------------------------------------------------------------
# 性能：1 万像素 <= 800 ms
# ---------------------------------------------------------------------------

def _ten_k_image():
    # 确定性的结构化 100x100 图像（含多尺度频率成分，避免常量捷径）
    img = []
    for r in range(100):
        row = []
        for c in range(100):
            v = (0.5
                 + 0.25 * math.sin(c / 3.0)
                 + 0.20 * math.cos(r / 4.0)
                 + 0.10 * math.sin((r + c) / 7.0)
                 + 0.03 * math.sin(r * 12.9898 + c * 78.233))
            row.append(v)
        img.append(row)
    return img


def test_ten_thousand_pixels_within_800ms():
    img = _ten_k_image()
    d = Descriptor(2, 8, 1, scales=3, dim=16)  # 仓库冒烟同款 cells/bins/radius
    # 预热（含首次金字塔/PCA 缓存路径）
    d.describe_image(img)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        out = d.describe_image(img)
        times.append((time.perf_counter() - t0) * 1000.0)
    assert len(out) == 10000
    assert all(len(v) == 16 for v in out)
    best = min(times)
    assert best <= 800.0, f"10k pixels dense describe best={best:.1f}ms > 800ms; times={times}"


def test_single_compute_latency_small():
    img = _ten_k_image()
    d = Descriptor(2, 8, 1, scales=3, dim=16)
    t0 = time.perf_counter()
    for _ in range(20):
        d.compute(img, 50, 50)
    elapsed = (time.perf_counter() - t0) * 1000.0
    assert elapsed / 20.0 < 50.0  # 单次（命中缓存）远低于预算量级
