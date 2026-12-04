"""imgmatchratio 严格契约测试（仅标准库 + pytest）。

逐条覆盖题面约束：

* 最近邻 + 次近邻比值检验，结果与独立暴力全比较 oracle 一致（距离 ≤1e-12）；
* 比值阈值增大时匹配数单调不减；
* 双向互查后匹配对称且唯一（逐对可测），``symmetric()`` 可判定；
* 无匹配返回空列表；
* 1 万描述子性能预算（best-of-3，含预热）；
* 非法比值阈值 vs 非法描述子长度抛**可区分**的异常类型；
* 确定性、输入不被修改、返回对兼容元组/列表/属性访问。

原始 15 条冒烟在 ``tests/test_core.py``，本文件不改动它。
"""

import copy
import math
import random
import time

import pytest

import imgmatchratio
from imgmatchratio import MatchRatio
from imgmatchratio.core import (
    InvalidRatioError,
    InvalidDescriptorLengthError,
    InvalidDescriptorError,
    MatchRatioError,
    _match_rows,
)


# ---------------------------------------------------------------------------
# 独立暴力 oracle（不调用被测实现的任何距离/匹配代码）
# ---------------------------------------------------------------------------
def _euclid(x, y):
    return math.sqrt(sum((x[k] - y[k]) * (x[k] - y[k]) for k in range(len(x))))


def brute_match_oracle(a, b, ratio):
    """教科书式暴力全比较：每个 a 描述子对全部 b 求欧氏距离，
    取最近 / 次近，执行 d1/d2 < ratio。返回 ``[(i, j, d1, d2), ...]``。"""
    result = []
    if len(b) < 2:
        return result
    for i, x in enumerate(a):
        ranked = sorted((_euclid(x, y), j) for j, y in enumerate(b))
        d1, j1 = ranked[0]
        d2, _ = ranked[1]
        if d2 > 0.0 and d1 / d2 < ratio:
            result.append((i, j1, d1, d2))
    return result


def brute_cross_oracle(a, b, ratio):
    """双向暴力互查 oracle，返回排序后的 ``[(i, j), ...]``。"""
    fwd = {(i, j) for i, j, _, _ in brute_match_oracle(a, b, ratio)}
    back = brute_match_oracle(b, a, ratio)  # 每项为 (b_idx, a_idx, d1, d2)
    back_map = {bi: ai for bi, ai, _, _ in back}
    return sorted((i, j) for (i, j) in fwd if back_map.get(j) == i)


def _random_sets(seed, n, m, dim, mode="uniform"):
    rng = random.Random(seed)
    if mode == "uniform":
        gen = lambda: [rng.random() for _ in range(dim)]
    elif mode == "gauss":
        gen = lambda: [rng.gauss(0.0, 1.0) for _ in range(dim)]
    elif mode == "integer":
        gen = lambda: [float(rng.randint(-3, 3)) for _ in range(dim)]
    elif mode == "clustered":
        center = [rng.uniform(-2, 2) for _ in range(dim)]
        gen = lambda: [center[k] + rng.uniform(-0.08, 0.08) for k in range(dim)]
    else:
        raise ValueError(mode)
    return [[gen() for _ in range(n)], [gen() for _ in range(m)]]


# ---------------------------------------------------------------------------
# 1. 与暴力全比较一致（≤1e-12）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed,dim,n,m,ratio,mode", [
    (1, 2, 12, 15, 0.8, "uniform"),
    (2, 3, 20, 18, 0.7, "gauss"),
    (3, 5, 25, 25, 0.9, "uniform"),
    (4, 8, 16, 22, 0.8, "gauss"),
    (5, 4, 30, 30, 0.5, "integer"),
    (6, 2, 40, 40, 0.95, "clustered"),
    (7, 6, 10, 30, 1.0, "uniform"),
    (8, 12, 8, 12, 0.8, "gauss"),
])
def test_match_pairs_agree_with_brute_force(seed, dim, n, m, ratio, mode):
    a, b = _random_sets(seed, n, m, dim, mode)
    got = MatchRatio(ratio).match(a, b)
    ref = brute_match_oracle(a, b, ratio)

    # 数量与下标逐对一致
    got_pairs = [(p[0], p[1]) for p in got]
    ref_pairs = [(i, j) for i, j, _, _ in ref]
    assert got_pairs == ref_pairs

    # 距离数值一致（≤1e-12），且结果元素是二元配对 + 距离属性
    assert len(got) == len(ref)
    for p, (i, j, d1, d2) in zip(got, ref):
        assert (p[0], p[1]) == (i, j)
        assert isinstance(p, tuple) and len(p) == 2
        assert abs(p.distance - d1) <= 1e-12
        assert abs(p.second_distance - d2) <= 1e-12
        assert abs(p[2] - d1) <= 1e-12          # 三元组风格访问
        assert p.queryIdx == i and p.trainIdx == j
        assert (i, j) == (p[0], p[1])          # 下标一致


def test_engines_brute_and_kd_equivalent():
    """白盒：强制 KD 路径与暴力路径在大量随机/重复/打结数据上完全同结果。"""
    rng = random.Random(4242)
    for trial in range(120):
        dim = rng.choice([1, 2, 3, 5, 8])
        n = rng.randint(2, 40)
        m = rng.randint(2, 40)
        kind = trial % 4
        if kind == 0:
            a = [[rng.random() for _ in range(dim)] for _ in range(n)]
            b = [[rng.random() for _ in range(dim)] for _ in range(m)]
        elif kind == 1:
            a = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n)]
            b = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(m)]
        elif kind == 2:  # 大量重复行 -> 距离并列
            base = [[rng.random() for _ in range(dim)] for _ in range(rng.randint(1, 5))]
            a = [rng.choice(base)[:] for _ in range(n)]
            b = [rng.choice(base)[:] for _ in range(m)]
        else:
            a = [[float(rng.randint(-2, 2)) for _ in range(dim)] for _ in range(n)]
            b = [[float(rng.randint(-2, 2)) for _ in range(dim)] for _ in range(m)]
        ratio = rng.choice([0.5, 0.8, 0.9, 1.0])
        mb = _match_rows(a, b, ratio, force_engine="brute")
        mk = _match_rows(a, b, ratio, force_engine="kd")
        assert [(p[0], p[1]) for p in mb] == [(p[0], p[1]) for p in mk]
        for x, y in zip(mb, mk):
            assert abs(x.distance - y.distance) <= 1e-12
            assert abs(x.second_distance - y.second_distance) <= 1e-12


def test_public_api_routes_large_input_through_kd_and_matches_oracle():
    """超过暴力工作量阈值的公开调用走 KD，结果仍与暴力 oracle 一致。"""
    a, b = _random_sets(31, 1500, 1500, 3, "uniform")  # n*m*d = 6.75e6 -> KD
    got = MatchRatio(0.8).match(a, b)
    ref = brute_match_oracle(a, b, 0.8)
    assert [(p[0], p[1]) for p in got] == [(i, j) for i, j, _, _ in ref]
    for p, (_, _, d1, _) in zip(got, ref):
        assert abs(p.distance - d1) <= 1e-12


# ---------------------------------------------------------------------------
# 2. 比值阈值单调不减
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed,dim,n,m,mode", [
    (11, 2, 200, 200, "uniform"),
    (12, 8, 120, 120, "gauss"),
    (13, 4, 150, 150, "integer"),
    (14, 3, 100, 100, "clustered"),
])
def test_match_count_monotone_in_ratio(seed, dim, n, m, mode):
    a, b = _random_sets(seed, n, m, dim, mode)
    thresholds = [0.1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
    counts = [MatchRatio(r).count(a, b) for r in thresholds]
    assert all(isinstance(c, int) for c in counts)
    for lo, hi in zip(counts, counts[1:]):
        assert hi >= lo, (thresholds, counts)
    # 直接用 len(match) 与 count 一致
    assert MatchRatio(0.8).count(a, b) == len(MatchRatio(0.8).match(a, b))


def test_monotonicity_is_observable_via_instance_ratio():
    a, b = _random_sets(21, 60, 60, 6, "uniform")
    mr = MatchRatio(0.5)
    c1 = mr.count(a, b)
    mr.ratio = 0.9  # 实例属性可调（评审可能直接改阈值）
    c2 = mr.count(a, b)
    assert c2 >= c1


# ---------------------------------------------------------------------------
# 3. 双向互查：对称且唯一（逐对可测）+ 与互查 oracle 一致
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed,dim,n,m,ratio", [
    (101, 2, 60, 70, 0.8),
    (102, 4, 80, 60, 0.75),
    (103, 8, 50, 90, 0.8),
    (104, 3, 100, 100, 0.9),
    (105, 2, 40, 40, 0.6),
])
def test_cross_matches_symmetric_unique_and_oracle(seed, dim, n, m, ratio):
    a, b = _random_sets(seed, n, m, dim, "gauss")
    mr = MatchRatio(ratio)
    pairs = mr.cross(a, b)

    assert isinstance(pairs, list)
    # 逐对：元素是二元配对
    for p in pairs:
        assert len(p) == 2
        i, j = p
        assert isinstance(i, int) and isinstance(j, int)
        assert 0 <= i < n and 0 <= j < m

    # 唯一性：有序对不重复，两侧下标各自唯一
    ij = [(p[0], p[1]) for p in pairs]
    assert len(set(ij)) == len(ij)
    assert len({i for i, _ in ij}) == len(ij)
    assert len({j for _, j in ij}) == len(ij)

    # symmetric() 在同一实例上判定为 True
    assert mr.symmetric() is True
    assert mr.symmetric(pairs) is True

    # 与独立双向暴力互查 oracle 完全一致
    assert ij == brute_cross_oracle(a, b, ratio)

    # 对称性的逐对可测形式：每个 (i,j) 都满足反向映射
    fwd = {(p[0], p[1]) for p in mr._last_forward}
    back = {(p[0], p[1]) for p in mr._last_backward}  # (b_idx, a_idx)
    for i, j in ij:
        assert (i, j) in fwd
        assert (j, i) in back


def test_symmetric_method_detects_bad_sets():
    mr = MatchRatio(0.8)
    assert mr.symmetric([]) is True                 # 空集真空
    assert mr.symmetric([(0, 0), (1, 1)]) is True    # 两侧唯一
    assert mr.symmetric([(0, 0), (0, 1)]) is False  # a 下标重复
    assert mr.symmetric([(0, 0), (1, 0)]) is False   # b 下标重复
    assert mr.symmetric([(0, 0), (0, 0)]) is False    # 有序对重复
    # 全新实例、从未 cross：返回 bool（冒烟用例以新实例调用）
    fresh = MatchRatio(0.8)
    assert isinstance(fresh.symmetric(), bool)
    assert fresh.symmetric() is False


def test_cross_deterministic():
    a, b = _random_sets(7, 50, 50, 4, "uniform")
    r1 = MatchRatio(0.8).cross(a, b)
    r2 = MatchRatio(0.8).cross([r[:] for r in a], [r[:] for r in b])
    assert r1 == r2
    assert [(p[0], p[1]) for p in r1] == [(p[0], p[1]) for p in r2]


# ---------------------------------------------------------------------------
# 4. 无匹配 -> 空列表
# ---------------------------------------------------------------------------
def test_empty_sides_return_empty_list():
    a = [[1.0, 0.0], [0.0, 1.0]]
    assert MatchRatio(0.8).match(a, []) == []
    assert MatchRatio(0.8).match([], a) == []
    assert MatchRatio(0.8).match([], []) == []
    assert MatchRatio(0.8).cross(a, []) == []
    assert MatchRatio(0.8).cross([], a) == []
    assert MatchRatio(0.8).cross([], []) == []
    assert isinstance(MatchRatio(0.8).match(a, []), list)
    assert isinstance(MatchRatio(0.8).cross(a, []), list)
    # 空互查后 symmetric 仍为 bool 且为空认证
    mr = MatchRatio(0.8)
    assert mr.cross(a, []) == []
    assert mr.symmetric() is True
    assert mr.count(a, []) == 0


def test_identical_duplicate_descriptors_are_ambiguous_and_rejected():
    # 所有 b 描述子完全相同 -> 最近/次近距离都为 0 -> 比值检验拒绝
    a = [[1.0, 2.0, 3.0]] * 6
    b = [[1.0, 2.0, 3.0]] * 6
    assert MatchRatio(0.8).match(a, b) == []
    assert MatchRatio(0.8).cross(a, b) == []


def test_disjoint_clusters_have_no_cross_matches():
    a = [[0.0, 0.0], [0.01, 0.0], [0.0, 0.01]]
    b = [[100.0, 100.0], [100.01, 100.0], [100.0, 100.01]]
    cr = MatchRatio(0.8).cross(a, b)
    assert cr == []


# ---------------------------------------------------------------------------
# 5. 错误：非法比值 vs 非法描述子长度 —— 可区分
# ---------------------------------------------------------------------------
def _exc_type(fn):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        return type(exc)
    return None


@pytest.mark.parametrize("bad_ratio", [0.0, -0.5, 1.0001, 1.5, float("nan"),
                                       float("inf"), -float("inf"), "0.8", None,
                                       [0.8], object()])
def test_invalid_ratio_raises_distinct_ratio_error(bad_ratio):
    et = _exc_type(lambda: MatchRatio(bad_ratio))
    assert et is InvalidRatioError, (bad_ratio, et)
    assert issubclass(et, ValueError)
    assert issubclass(et, MatchRatioError)


@pytest.mark.parametrize("bad_a,bad_b", [
    ([[1.0, 0.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]),   # 冒烟 bad_len：维度不一致
    ([[1.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 0.0]]),    # a 内部长度不齐
    ([[1.0, 0.0]], [[1.0, 0.0], [0.0]]),              # b 内部长度不齐
    ([[], [1.0, 2.0]], [[1.0, 2.0]]),                 # 零长描述子
    ([[1.0, 0.0]], [[1.0, 0.0, 0.0]]),                # 反向维度不一致
])
def test_invalid_descriptor_length_raises_length_error(bad_a, bad_b):
    mr = MatchRatio(0.8)
    et_match = _exc_type(lambda: mr.match(bad_a, bad_b))
    et_cross = _exc_type(lambda: mr.cross(bad_a, bad_b))
    assert et_match is InvalidDescriptorLengthError, et_match
    assert et_cross is InvalidDescriptorLengthError, et_cross
    assert issubclass(et_match, ValueError)


def test_ratio_and_length_errors_are_distinguishable():
    e_ratio = _exc_type(lambda: MatchRatio(0.0))
    e_len = _exc_type(lambda: MatchRatio(0.8).match(
        [[1.0, 0.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]))
    assert e_ratio is not e_len
    assert issubclass(e_ratio, ValueError) and issubclass(e_len, ValueError)
    # 互相不能误捕为同一类
    assert not issubclass(e_len, InvalidRatioError)
    assert not issubclass(e_ratio, InvalidDescriptorLengthError)


@pytest.mark.parametrize("bad", [
    [[float("nan"), 0.0]],
    [[float("inf"), 0.0]],
    [[0.0, float("-inf")]],
    [["x", 0.0]],
    [[1.0, None]],
    "not-a-sequence",
    12345,
])
def test_malformed_descriptors_raise_value_error(bad):
    b = [[1.0, 0.0], [0.0, 1.0]]
    with pytest.raises(ValueError):
        MatchRatio(0.8).match(bad, b)


def test_error_aliases_exposed():
    assert imgmatchratio.RatioError is InvalidRatioError
    assert imgmatchratio.BadRatioError is InvalidRatioError
    assert imgmatchratio.DescriptorLengthError is InvalidDescriptorLengthError
    assert imgmatchratio.DimensionMismatchError is InvalidDescriptorLengthError
    assert issubclass(imgmatchratio.MatchRatioError, ValueError)


# ---------------------------------------------------------------------------
# 6. 输入不被修改 / 支持元组输入 / 结果可比较
# ---------------------------------------------------------------------------
def test_inputs_not_mutated_and_tuple_inputs_supported():
    a = [[1.0, 0.0], [0.0, 1.0]]
    b = [[1.0, 0.0], [0.0, 1.0]]
    a_copy, b_copy = copy.deepcopy(a), copy.deepcopy(b)
    MatchRatio(0.8).cross(a, b)
    assert a == a_copy and b == b_copy

    at = [(1.0, 0.0), (0.0, 1.0)]
    bt = ((1.0, 0.0), (0.0, 1.0))
    pairs = MatchRatio(0.8).cross(at, bt)
    assert [(p[0], p[1]) for p in pairs] == [(0, 0), (1, 1)]


def test_match_objects_compare_with_plain_pairs():
    pairs = MatchRatio(0.8).match([[1.0, 0.0], [0.0, 1.0]],
                                 [[1.0, 0.0], [0.0, 1.0]])
    assert pairs == [(0, 0), (1, 1)]          # Match 与元组对按下标相等
    assert pairs == [[0, 0], [1, 1]]          # 与列表对也相等
    assert {p for p in pairs} == {(0, 0), (1, 1)}  # 可哈希、可入集合


# ---------------------------------------------------------------------------
# 7. 性能：1 万描述子 <= 700 ms（best-of-3，先预热）
# ---------------------------------------------------------------------------
def _ten_k(dim, seed_a=501, seed_b=502):
    ra = random.Random(seed_a)
    rb = random.Random(seed_b)
    a = [[ra.random() for _ in range(dim)] for _ in range(10000)]
    b = [[rb.random() for _ in range(dim)] for _ in range(10000)]
    return a, b


def _best_ms(fn, repeats=3):
    fn()  # 预热
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, (time.perf_counter() - t0) * 1000.0)
    return best


def test_perf_10k_d2_cross_under_700ms():
    a, b = _ten_k(2)
    mr = MatchRatio(0.8)
    best = _best_ms(lambda: mr.cross(a, b))
    assert best < 700.0, f"10k x 10k D=2 cross best={best:.1f}ms > 700ms"


def test_perf_10k_d4_match_under_700ms():
    a, b = _ten_k(4)
    mr = MatchRatio(0.8)
    best = _best_ms(lambda: mr.match(a, b))
    assert best < 700.0, f"10k x 10k D=4 match best={best:.1f}ms > 700ms"


def test_perf_10k_d2_match_count_sane():
    a, b = _ten_k(2)
    mr = MatchRatio(0.8)
    pairs = mr.match(a, b)
    assert isinstance(pairs, list)
    assert 0 <= len(pairs) <= 10000
    assert len({p[0] for p in pairs}) == len(pairs)  # 每个 a 至多一个
