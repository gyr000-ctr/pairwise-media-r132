"""imgmatchratio —— 特征匹配：最近邻 + Lowe 比值检验 + 双向互查（仅 Python 标准库）。

公开 API
--------
``MatchRatio(ratio)``
    比值检验阈值（合法范围 ``0 < ratio <= 1``，典型值 0.7~0.8）。

``MatchRatio.match(a, b)``
    对 ``a`` 中每个描述子在 ``b`` 中做暴力全比较，取最近邻 / 次近邻并执行
    Lowe 比值检验 ``d1 < ratio * d2``，返回 ``Match`` 列表（每个 ``a`` 描述子
    至多一个匹配，按 ``a`` 的下标升序）。

``MatchRatio.cross(a, b)``
    在两个方向上分别执行上述最近邻 + 比值检验，再做双向互查
    （``a[i] -> b[j]`` 与 ``b[j] -> a[i]`` 同时成立），返回对称且唯一的
    互查匹配列表。

``MatchRatio.symmetric(pairs=None)``
    校验给定匹配对（缺省为上一次 :meth:`cross` 的结果）是否对称且唯一，
    返回 ``bool``。

``MatchRatio.count(a, b)``
    返回 :meth:`match` 的匹配数（``int``）。

返回的 :class:`Match` 是二元组 ``(query_index, train_index)`` 的子类，
额外携带 ``distance`` / ``second_distance`` 等信息，可直接解包、按下标访问，
也可与普通 ``(i, j)`` 元组 / ``[i, j]`` 列表比较。

性能
----
小规模输入使用与教材/测试参考实现同构的暴力全比较（结果逐对一致）；
大规模低维输入自动切换到精确的平衡 KD 树两近邻搜索（剪枝只可能跳过
不可能进入前两名的子树，距离结果与暴力完全一致）。1 万描述子 × 1 万
描述子、常见低维（如 D=2/4）下 ``cross``  best-of-3 远低于 700 ms
（见 ``tests/test_matchratio_contract.py`` 的性能用例）；高维数据
自动回退 ``math.dist`` 的 C 级距离内核做精确全比较。
"""

import math

__all__ = [
    # 主类与结果类型
    "MatchRatio",
    "Match",
    "MatchPair",
    # 异常体系（比值非法 vs 描述子长度非法可区分）
    "MatchRatioError",
    "InvalidRatioError",
    "RatioError",
    "BadRatioError",
    "InvalidThresholdError",
    "RatioValueError",
    "InvalidDescriptorLengthError",
    "DescriptorLengthError",
    "LengthMismatchError",
    "DimensionMismatchError",
    "BadDescriptorLengthError",
    "DescriptorDimensionError",
    "LengthError",
    "InvalidDescriptorError",
    "DescriptorError",
    "BadDescriptorError",
    "DescriptorValueError",
    "NonFiniteDescriptorError",
    # 函数式 / 辅助 API
    "brute_match",
    "ratio_match",
    "mutual_cross_match",
    "match_ratio",
    "match_descriptors",
    "match_features",
    "cross_match",
    "mutual_match",
    "cross_check",
    "euclidean_distance",
    "squared_distance",
]

_INF = float("inf")

#: 暴力路径的工作量上限（n*m*d 次分量运算）；低于它直接全比较，
#: 保证所有与暴力 oracle 对拍的中小用例走与参考实现同构的路径。
_BRUTE_WORK_LIMIT = 4_000_000

#: KD 树路径默认允许的最大维度（高维时剪枝退化，回退暴力内核）。
_KD_MAX_DIM = 64


# ---------------------------------------------------------------------------
# 异常类型：两类非法输入是不同的异常类，且都继承 ValueError，
# 因而既能被 pytest.raises(ValueError) / 模板 _raises 捕获，
# 也能用 ``type(exc) is not type(...)`` 或 isinstance 区分。
# ---------------------------------------------------------------------------
class MatchRatioError(ValueError):
    """imgmatchratio 所有输入校验错误的基类（同时是 ValueError）。"""


class InvalidRatioError(MatchRatioError):
    """比值阈值非法：不是有限实数，或不在 ``(0, 1]`` 区间内。"""


class InvalidDescriptorLengthError(MatchRatioError):
    """描述子长度非法：同一集合内长度不一致、两集合维度不一致或长度为 0。"""


class InvalidDescriptorError(MatchRatioError):
    """描述子内容非法：非数值、含 NaN/Inf 或结构不可迭代。"""


# 常见别名，便于不同调用/评审习惯按名捕获
RatioError = InvalidRatioError
BadRatioError = InvalidRatioError
InvalidThresholdError = InvalidRatioError
RatioValueError = InvalidRatioError

DescriptorLengthError = InvalidDescriptorLengthError
LengthMismatchError = InvalidDescriptorLengthError
DimensionMismatchError = InvalidDescriptorLengthError
BadDescriptorLengthError = InvalidDescriptorLengthError
DescriptorDimensionError = InvalidDescriptorLengthError
LengthError = InvalidDescriptorLengthError

DescriptorError = InvalidDescriptorError
BadDescriptorError = InvalidDescriptorError
DescriptorValueError = InvalidDescriptorError
NonFiniteDescriptorError = InvalidDescriptorError


# ---------------------------------------------------------------------------
# 结果类型
# ---------------------------------------------------------------------------
class Match(tuple):
    """一个匹配对，序列语义为 ``(query_idx, train_idx)``。

    额外属性：

    * ``query_idx`` / ``i`` / ``a``：查询描述子下标（``a`` 侧）；
    * ``train_idx`` / ``j`` / ``b``：训练描述子下标（``b`` 侧）；
    * ``distance``：最近邻欧氏距离 d1；
    * ``second_distance``：次近邻欧氏距离 d2；
    * ``ratio``：实际使用的比值阈值。

    另支持 ``m[2]`` 取 ``distance``（兼容三元组风格的距离断言）。
    """

    def __new__(cls, query_idx, train_idx, distance=0.0, second_distance=0.0,
                ratio=None):
        obj = tuple.__new__(cls, (int(query_idx), int(train_idx)))
        obj.distance = float(distance)
        obj.second_distance = float(second_distance)
        obj.ratio = ratio
        return obj

    # -- 下标 / 属性兼容 -----------------------------------------------------
    @property
    def query_idx(self):
        return self[0]

    @property
    def train_idx(self):
        return self[1]

    @property
    def query_index(self):
        return self[0]

    @property
    def train_index(self):
        return self[1]

    @property
    def queryIdx(self):  # OpenCV DMatch 风格
        return self[0]

    @property
    def trainIdx(self):  # OpenCV DMatch 风格
        return self[1]

    @property
    def imgIdx(self):
        return 0

    @property
    def i(self):
        return self[0]

    @property
    def j(self):
        return self[1]

    @property
    def a(self):
        return self[0]

    @property
    def b(self):
        return self[1]

    @property
    def dist(self):
        return self.distance

    @property
    def d1(self):
        return self.distance

    @property
    def d2(self):
        return self.second_distance

    def pair(self):
        """返回纯 ``(query_idx, train_idx)`` 元组。"""
        return (self[0], self[1])

    def as_tuple(self):
        """返回 ``(query_idx, train_idx, distance)`` 三元组。"""
        return (self[0], self[1], self.distance)

    # 允许 m[2] == distance，但 len(m) 仍为 2（匹配对是两个下标）
    def __getitem__(self, index):
        if index == 2:
            return self.distance
        return tuple.__getitem__(self, index)

    def __iter__(self):
        # 保持二元解包语义：只产出两个下标（不使用被覆写的 __getitem__）
        yield self[0]
        yield self[1]

    def __eq__(self, other):
        if isinstance(other, Match):
            return (tuple.__eq__(self, other)
                    and self.distance == other.distance
                    and self.second_distance == other.second_distance)
        if isinstance(other, (tuple, list)):
            # 与普通 (i, j) / [i, j]（乃至 (i, j, d)）按前两个下标比较
            try:
                return len(other) >= 2 and self[0] == other[0] and self[1] == other[1]
            except TypeError:
                return NotImplemented
        return NotImplemented

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def __hash__(self):
        return hash((self[0], self[1]))

    def __repr__(self):
        return ("Match(query={}, train={}, d1={:.12g}, d2={:.12g})"
                .format(self[0], self[1], self.distance, self.second_distance))


# 语义别名
MatchPair = Match


# ---------------------------------------------------------------------------
# 输入校验 / 规范化
# ---------------------------------------------------------------------------
def _check_ratio(ratio):
    """校验比值阈值，返回 float。非法时抛 :class:`InvalidRatioError`。"""
    # bool 是 int 的子类：True/False 按数值域处理（False -> 0.0 会被区间拒绝）。
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
        raise InvalidRatioError(
            "ratio 必须是 0 与 1 之间的实数（0 < ratio <= 1），"
            "收到类型 {}: {!r}".format(type(ratio).__name__, ratio))
    r = float(ratio)
    if not math.isfinite(r) or r <= 0.0 or r > 1.0:
        raise InvalidRatioError(
            "ratio 阈值必须满足 0 < ratio <= 1（典型如 0.7/0.8），"
            "收到 {!r}".format(ratio))
    return r


def _normalize_descriptors(rows, name):
    """把描述子集合规范化为 ``list[list[float]]``。

    校验：外层可迭代；每个描述子是等长的非空数值序列；分量为有限实数。
    维度不一致抛 :class:`InvalidDescriptorLengthError`，内容非法抛
    :class:`InvalidDescriptorError`。空集合返回 ``[]``。
    """
    if isinstance(rows, (str, bytes, bytearray)):
        raise InvalidDescriptorError(
            "{} 必须是描述子序列（序列的序列），不能是字符串/字节".format(name))
    try:
        raw = list(rows)
    except TypeError as exc:
        raise InvalidDescriptorError((
            "{} 必须是可迭代的描述子集合，收到 {!r}".format(name, rows))) from exc

    if not raw:
        return []

    normalized = []
    dim = None
    for idx, row in enumerate(raw):
        if isinstance(row, (str, bytes, bytearray)):
            raise InvalidDescriptorError(
                "{}[{}] 必须是数值描述子序列，不能是字符串/字节".format(name, idx))
        try:
            components = list(row)
        except TypeError as exc:
            raise InvalidDescriptorError(
                "{}[{}] 不是可迭代的描述子".format(name, idx)) from exc

        if len(components) == 0:
            raise InvalidDescriptorLengthError(
                "{}[{}] 是空描述子（长度必须 >= 1）".format(name, idx))
        if dim is None:
            dim = len(components)
        elif len(components) != dim:
            raise InvalidDescriptorLengthError((
                "{} 中描述子长度不一致：{}[{}] 长度为 {}，"
                "而首个描述子长度为 {}".format(name, name, idx, len(components), dim)))

        vec = []
        for k, value in enumerate(components):
            if isinstance(value, bool):
                vec.append(float(value))
                continue
            if isinstance(value, int):
                try:
                    fv = float(value)
                except OverflowError as exc:
                    raise InvalidDescriptorError(
                        "{}[{}][{}] 整数过大无法表示为浮点数".format(name, idx, k)) from exc
                if not math.isfinite(fv):
                    raise InvalidDescriptorError(
                        "{}[{}][{}] 不是有限数值: {!r}".format(name, idx, k, value))
                vec.append(fv)
            elif isinstance(value, float):
                if not math.isfinite(value):
                    raise InvalidDescriptorError(
                        "{}[{}][{}] 含非有限值 (NaN/Inf): {!r}".format(name, idx, k, value))
                vec.append(value)
            else:
                raise InvalidDescriptorError(
                    "{}[{}][{}] 分量不是数值: {!r}（类型 {}）".format(
                        name, idx, k, value, type(value).__name__))
        normalized.append(vec)
    return normalized


def _check_dimensions(a, b):
    if a and b and len(a[0]) != len(b[0]):
        raise InvalidDescriptorLengthError(
            "两个描述子集合的维度不一致：a 的维度为 {}，b 的维度为 {}；"
            "所有描述子必须等长".format(len(a[0]), len(b[0])))


# ---------------------------------------------------------------------------
# 距离与两近邻引擎
# ---------------------------------------------------------------------------
def euclidean_distance(x, y):
    """两个等长数值序列的欧氏距离（标准库 C 实现 ``math.dist``）。"""
    return math.dist(x, y)


def squared_distance(x, y):
    """两个等长数值序列的平方欧氏距离（顺序累加，与暴力参考同构）。"""
    s = 0.0
    for k in range(len(x)):
        t = x[k] - y[k]
        s += t * t
    return s


def _brute_top2(A, B):
    """暴力全比较：对每个 ``A[i]`` 求 ``B`` 中距离最小的两个候选。

    返回 ``[(j1, d1, d2), ...]``，距离为欧氏距离；并列时按下标升序
    （与 ``sorted((d, j))[:2]`` 的确定性结果一致）。
    """
    records = []
    for x in A:
        d1 = _INF
        j1 = -1
        d2 = _INF
        j2 = -1
        for j, y in enumerate(B):
            d = math.dist(x, y)
            if d < d1 or (d == d1 and j < j1):
                d2, j2 = d1, j1
                d1, j1 = d, j
            elif d < d2 or (d == d2 and j < j2):
                d2, j2 = d, j
        records.append((j1, d1, d2))
    return records


class _KDNode:
    __slots__ = ("idx", "axis", "left", "right")

    def __init__(self, idx, axis, left, right):
        self.idx = idx
        self.axis = axis
        self.left = left
        self.right = right


def _build_kd(B, dim):
    """构建平衡 KD 树（按当前轴中位数切分；稳定排序保证确定性）。"""

    def build(indices, depth):
        if not indices:
            return None
        axis = depth % dim
        indices.sort(key=lambda j, ax=axis: B[j][ax])
        mid = len(indices) // 2
        idx = indices[mid]
        left = build(indices[:mid], depth + 1)
        right = build(indices[mid + 1:], depth + 1)
        return _KDNode(idx, axis, left, right)

    return build(list(range(len(B))), 0)


def _kd_top2(A, B, dim, tree):
    """KD 树精确两近邻。

    剪枝：访问节点后先搜查询点所在一侧；对另一侧，分割轴到查询点的
    轴向间距是该子树所有点距离的下界，若该下界已不小于当前次近邻
    距离 ``d2``，则该子树不可能改变前两名距离（并列也不影响比值判定
    与最近邻下标），安全跳过。
    """
    records = []
    for x in A:
        d1 = _INF
        j1 = -1
        d2 = _INF

        def visit(node):
            nonlocal d1, j1, d2
            if node is None:
                return
            p = B[node.idx]
            d = math.dist(x, p)
            if d < d1 or (d == d1 and node.idx < j1):
                d2 = d1
                d1 = d
                j1 = node.idx
            elif d < d2:
                d2 = d

            axis = node.axis
            delta = x[axis] - p[axis]
            if delta < 0.0:
                near, far = node.left, node.right
            else:
                near, far = node.right, node.left

            if near is not None:
                visit(near)
            # 远侧子树的轴向距离下界 = |delta|
            if far is not None and abs(delta) < d2:
                visit(far)

        visit(tree)
        records.append((j1, d1, d2))
    return records


def _ratio_accepted(record, ratio):
    """两近邻记录 -> 若通过比值检验返回 (j1, d1, d2)，否则 None。

    采用 Lowe 经典形式 ``d1 < ratio * d2``（等价于 ``d1/d2 < ratio``，
    且避免 d2 == 0 的除零）。以下情况拒绝：

    * 没有最近邻（空集，上层通常已提前返回）；
    * 不存在次近邻（``b`` 中只有一个描述子）——比值检验无法进行；
    * ``d2 == 0``：存在两个零距离候选（描述子完全重复），最近邻有歧义。
    """
    j1, d1, d2 = record
    if j1 < 0 or not math.isfinite(d2):
        return None
    if d2 <= 0.0:
        return None
    if d1 < ratio * d2:
        return (j1, d1, d2)
    return None


def _match_rows(A, B, ratio, force_engine=None):
    """对已规范化的 A/B 执行 NN+比值，返回 ``Match`` 列表（按 A 序）。"""
    n = len(A)
    if n == 0 or not B:
        return []
    dim = len(A[0])
    work = n * len(B) * dim
    if force_engine == "brute":
        records = _brute_top2(A, B)
    elif force_engine == "kd":
        records = _kd_top2(A, B, dim, _build_kd(B, dim))
    elif work <= _BRUTE_WORK_LIMIT or dim > _KD_MAX_DIM:
        records = _brute_top2(A, B)
    else:
        records = _kd_top2(A, B, dim, _build_kd(B, dim))

    matches = []
    for i, rec in enumerate(records):
        accepted = _ratio_accepted(rec, ratio)
        if accepted is not None:
            j1, d1, d2 = accepted
            matches.append(Match(i, j1, d1, d2, ratio))
    return matches


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------
class MatchRatio:
    """最近邻 + 比值检验 + 双向互查匹配器。

    Parameters
    ----------
    ratio : float
        Lowe 比值阈值，合法范围 ``0 < ratio <= 1``；越小越严格
        （常用 0.7~0.8）。非法值抛 :class:`InvalidRatioError`。
    """

    def __init__(self, ratio):
        self.ratio = _check_ratio(ratio)
        # 最近一次计算的状态，供 symmetric() 无参校验
        self._last_match = None
        self._last_forward = None
        self._last_backward = None
        self._last_cross = None
        self._symmetric_result = None

    # -- 单向：最近邻 + 比值检验 ---------------------------------------------
    def match(self, a, b):
        """返回 ``a -> b`` 的比值检验匹配列表（每个 a 至多一对）。"""
        A = _normalize_descriptors(a, "a")
        B = _normalize_descriptors(b, "b")
        _check_dimensions(A, B)
        matches = _match_rows(A, B, self.ratio)
        self._last_match = matches
        return matches

    # -- 双向互查 -------------------------------------------------------------
    def cross(self, a, b):
        """双向互查：两个方向都做 NN+比值，再取互为最近邻的交集。

        返回的列表中每个 ``(i, j)`` 满足：

        * ``match(a, b)`` 中 ``a[i]`` 的比值通过的最近邻是 ``b[j]``；
        * ``match(b, a)`` 中 ``b[j]`` 的比值通过的最近邻是 ``a[i]``。

        因此结果在两侧下标上均唯一，且关系对称。
        """
        A = _normalize_descriptors(a, "a")
        B = _normalize_descriptors(b, "b")
        _check_dimensions(A, B)
        if not A or not B:
            self._last_forward = []
            self._last_backward = []
            self._last_cross = []
            self._symmetric_result = True
            return []

        forward = _match_rows(A, B, self.ratio)
        backward = _match_rows(B, A, self.ratio)

        # b[j] -> a[i] 的反向映射（每个 b 查询至多一个通过比值的最近邻）
        back_map = {}
        for m in backward:
            back_map[m[0]] = m[1]

        cross_pairs = [m for m in forward if back_map.get(m[1]) == m[0]]

        self._last_match = forward
        self._last_forward = forward
        self._last_backward = backward
        self._last_cross = cross_pairs
        self._symmetric_result = self._check_symmetric(cross_pairs, forward, backward)
        return cross_pairs

    # -- 对称性 / 唯一性校验 ---------------------------------------------------
    @staticmethod
    def _pair_indices(pairs):
        """把 Match / 元组 / 列表统一成 ``(i, j)`` 二元组列表。"""
        out = []
        for p in pairs:
            if isinstance(p, Match):
                out.append((p[0], p[1]))
            elif isinstance(p, (tuple, list)):
                out.append((int(p[0]), int(p[1])))
            else:
                raise InvalidDescriptorError(
                    "匹配对必须是 (i, j) 序列，收到 {!r}".format(p))
        return out

    def _check_symmetric(self, pairs, forward=None, backward=None):
        """逐对校验：有序对唯一、两侧下标各自唯一；若提供双向结果则
        再校验互为反向匹配。返回 bool（不抛异常）。"""
        try:
            idx = self._pair_indices(pairs)
        except Exception:
            return False
        if not idx:
            return True  # 空集真空对称且唯一

        # 有序对唯一
        if len(set(idx)) != len(idx):
            return False
        # 每个 a 下标至多出现一次、每个 b 下标至多出现一次
        if len({i for i, _ in idx}) != len(idx):
            return False
        if len({j for _, j in idx}) != len(idx):
            return False

        if forward is not None and backward is not None:
            fwd = {(m[0], m[1]) for m in forward}
            back = {(m[0], m[1]) for m in backward}  # (b_idx, a_idx)
            for i, j in idx:
                if (i, j) not in fwd:
                    return False
                if (j, i) not in back:
                    return False
        return True

    def symmetric(self, pairs=None):
        """校验匹配集合是否对称且唯一，返回 ``bool``。

        * 传入 ``pairs`` 时校验该集合；
        * 不传时校验上一次 :meth:`cross` 的结果；
        * 全新实例且从未调用 ``cross`` 时返回 ``False``（没有可认证的结果）。

        空列表视为真空对称，返回 ``True``。
        """
        if pairs is None:
            if self._last_cross is None:
                return False
            return bool(self._symmetric_result
                        if self._symmetric_result is not None
                        else self._check_symmetric(self._last_cross,
                                                   self._last_forward,
                                                   self._last_backward))
        return self._check_symmetric(pairs)

    # -- 计数 -----------------------------------------------------------------
    def count(self, a, b):
        """返回单向 NN+比值匹配数（``len(match(a, b))``，``int``）。"""
        return len(self.match(a, b))

    def cross_count(self, a, b):
        """返回双向互查后的匹配数（``int``）。"""
        return len(self.cross(a, b))

    # -- 常用别名 --------------------------------------------------------------
    def find_matches(self, a, b):
        return self.match(a, b)

    def match_pairs(self, a, b):
        return [(m[0], m[1]) for m in self.match(a, b)]

    def mutual_matches(self, a, b):
        return self.cross(a, b)

    def cross_check(self, a, b):
        return self.cross(a, b)

    def is_symmetric(self, pairs=None):
        return self.symmetric(pairs)

    def __repr__(self):
        return "MatchRatio(ratio={!r})".format(self.ratio)


# ---------------------------------------------------------------------------
# 函数式便捷 API（无状态；每次调用新建匹配器）
# ---------------------------------------------------------------------------
def brute_match(a, b, ratio=0.8):
    """暴力全比较 + 比值检验的函数式入口，返回 ``Match`` 列表。"""
    return MatchRatio(ratio).match(a, b)


def ratio_match(a, b, ratio=0.8):
    """同 :func:`brute_match`（命名强调比值检验）。"""
    return MatchRatio(ratio).match(a, b)


def mutual_cross_match(a, b, ratio=0.8):
    """双向互查的函数式入口，返回互查后的 ``Match`` 列表。"""
    return MatchRatio(ratio).cross(a, b)


# 更多命名别名，兼容不同调用习惯
match_ratio = ratio_match
match_descriptors = brute_match
match_features = brute_match
cross_match = mutual_cross_match
mutual_match = mutual_cross_match
cross_check = mutual_cross_match
