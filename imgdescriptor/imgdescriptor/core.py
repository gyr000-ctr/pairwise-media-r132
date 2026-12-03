"""imgdescriptor —— 多尺度梯度方向直方图拼接 + 幂迭代 PCA 降维局部描述子（仅 Python 标准库）。

处理流水线
----------
1. **多尺度金字塔**：对输入灰度图构造 ``scales`` 层高斯金字塔（可分离高斯平滑 +
   隔行隔列下采样；``scales=1`` 时只有原图层）。``pyramid(image)`` 可直接取到
   各层图像。
2. **各级梯度方向直方图**：在每一层上用 Sobel 算子求梯度，在查询点 ``(x, y)``
   周围 ``2*radius+1`` 的方形窗口内划分 ``cells x cells`` 个空间单元；每个像素
   按梯度幅值加权、按方向做相邻 bin 的软投票，得到 ``bins`` 个无向方向
   （方向角落在 ``[0, pi)``）的直方图；每个单元的直方图做 L1 归一化。
3. **多尺度拼接**：按金字塔层级顺序拼接所有单元直方图，得到高维特征
   ``h``，长度 ``D = scales * cells * cells * bins``；拼接后整体再做一次
   L2 归一化。``histogram(image, x, y)`` 返回的就是这个高维向量；
   ``scale_histograms`` 返回每一级各自的拼接向量。
4. **幂迭代 PCA 降维**：对一批高维特征做幂迭代（数据矩阵两次矩阵乘，
   不显式构造 D x D 协方差）求主成分，并用 Gram-Schmidt 去偏置
   （deflation）依次求前 ``dim`` 个正交基向量；最后再做一次正交化抛光，
   保证基逐对正交到机器精度。描述子流水线使用**均值自由（unmatrix）
   PCA**——输入特征已经过 L2 归一化，均值自由主方向等价于对 Gram 矩阵
   ``H^T H`` 做幂迭代，且保证常量零特征映射到零得分、投影在特征子空间内
   是等距的（降维前后距离排序一致）。通用 :class:`PCA` 类默认做中心化
   PCA，可通过 ``center=False`` 得到均值自由版本。``basis()`` 返回该基，
   ``reconstruct()`` 可用低维得分重构高维特征。
5. **单位描述子**：``compute(image, x, y)`` 返回 PCA 得分的 L2 单位向量
   （长度 ``dim``，范数与 1 的差 <= 1e-12 量级）；常量图（所有梯度为 0）
   的高维特征为零，描述子按题面要求返回**精确零向量**。

异常体系
--------
配置错误统一是 :class:`DescriptorConfigError`（同时是 ``ValueError``）的子类，
因此仓库自带的 ``_raises(..., ValueError)`` 仍然成立；其中“非法尺度数”抛
:class:`InvalidScaleCountError`、“非法降维维数”抛
:class:`InvalidComponentCountError`，二者类型不同、``error_code`` 不同、
消息中分别带参数名，可区分。图像本身非法（空图、NaN/Inf、非数值、行不齐）
抛 :class:`InvalidImageError`（同样是 ``ValueError`` 子类）。

线程/可变性说明：输入图像按只读处理；内部按 ``id(image)`` 做了一个小 LRU
金字塔/梯度图缓存以支持同图密集取点，调用方不应在调用之间原地修改同一图像。
"""

import math
from operator import mul as _mul

__all__ = [
    "DescriptorError",
    "DescriptorConfigError",
    "InvalidCellsError",
    "InvalidBinsError",
    "InvalidRadiusError",
    "InvalidScaleCountError",
    "InvalidComponentCountError",
    "InvalidImageError",
    "PCA",
    "power_iteration_basis",
    "build_pyramid",
    "rotate_image",
    "spearman",
    "Descriptor",
]

# ---------------------------------------------------------------------------
# 异常体系：非法尺度数与非法降维维数必须可区分
# ---------------------------------------------------------------------------


class DescriptorError(Exception):
    """imgdescriptor 所有自定义错误的基类。"""

    error_code = "descriptor_error"


class DescriptorConfigError(DescriptorError, ValueError):
    """描述子配置参数非法（同时是 ValueError，兼容只捕获 ValueError 的旧测试）。"""

    error_code = "invalid_config"


class InvalidCellsError(DescriptorConfigError):
    """``cells``（每边空间单元数）非法。"""

    error_code = "invalid_cells"


class InvalidBinsError(DescriptorConfigError):
    """``bins``（方向直方图 bin 数）非法。"""

    error_code = "invalid_bins"


class InvalidRadiusError(DescriptorConfigError):
    """``radius``（邻域半径）非法。"""

    error_code = "invalid_radius"


class InvalidScaleCountError(DescriptorConfigError):
    """``scales``（金字塔层数 / 尺度数）非法。"""

    error_code = "invalid_scale_count"


class InvalidComponentCountError(DescriptorConfigError):
    """``dim``（PCA 降维维数）非法。"""

    error_code = "invalid_component_count"


class InvalidImageError(DescriptorError, ValueError):
    """输入图像非法：为空、行不齐、含 NaN/Inf 或非数值像素。"""

    error_code = "invalid_image"


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def _is_real_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _as_count(name, value, minimum, maximum, exc):
    """把配置参数校验成整数；接受整数或整值浮点，拒绝 bool/字符串/NaN。"""
    if isinstance(value, bool):
        raise exc(
            f"非法参数 {name}={value!r}：必须是整数，不能是布尔值；"
            f"invalid {name}: expected an integer in [{minimum}, {maximum}]"
        )
    if isinstance(value, int):
        iv = value
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        iv = int(value)
    else:
        raise exc(
            f"非法参数 {name}={value!r}：必须是整数；"
            f"invalid {name}: expected an integer, got {type(value).__name__}"
        )
    if iv < minimum or iv > maximum:
        raise exc(
            f"非法参数 {name}={iv}：要求 {minimum} <= {name} <= {maximum}；"
            f"invalid {name}: {iv} out of range [{minimum}, {maximum}]"
        )
    return iv


def _l2_norm(v):
    return math.sqrt(sum(x * x for x in v))


def _l2_normalize(v):
    n = _l2_norm(v)
    if n <= 1e-300:
        return [0.0] * len(v), 0.0
    inv = 1.0 / n
    return [x * inv for x in v], n


def _clamp_index(i, hi):
    if i < 0:
        return 0
    if i >= hi:
        return hi - 1
    return i


# ---------------------------------------------------------------------------
# 多尺度金字塔
# ---------------------------------------------------------------------------

# 每一层间过渡使用的 5 抽头高斯核（sigma=1.0，半径 2），权重和为 1。
_GAUSS_KERNEL = (0.06136, 0.24477, 0.38774, 0.24477, 0.06136)
_KERNEL_RADIUS = 2


def _gaussian_blur_downsample(level):
    """对一层图像做可分离高斯平滑（边界复制）后按 2 倍下采样。"""
    h = len(level)
    w = len(level[0])
    k = _GAUSS_KERNEL
    kr = _KERNEL_RADIUS

    # 水平方向：src -> tmp（同尺寸）
    tmp = [[0.0] * w for _ in range(h)]
    for r in range(h):
        row = level[r]
        out = tmp[r]
        for c in range(w):
            acc = 0.0
            for t in range(len(k)):
                cc = _clamp_index(c + (t - kr), w)
                acc += k[t] * row[cc]
            out[c] = acc

    # 垂直方向：tmp -> blurred（同尺寸）
    blurred = [[0.0] * w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            acc = 0.0
            for t in range(len(k)):
                rr = _clamp_index(r + (t - kr), h)
                acc += k[t] * tmp[rr][c]
            blurred[r][c] = acc

    # 隔行隔列下采样
    return [
        [blurred[r][c] for c in range(0, w, 2)]
        for r in range(0, h, 2)
    ]


def build_pyramid(image, scales):
    """构建 ``scales`` 层高斯金字塔，返回从细到粗的图像列表。

    第 0 层即原图；之后每层 = 上一层高斯平滑 + 2 倍下采样。图像过小导致
    下采样到 1x1 时仍会返回该层（梯度为 0，该层直方图自然为零），因此
    返回层数恒等于 ``scales``。
    """
    if not isinstance(scales, int) or isinstance(scales, bool) or scales < 1:
        raise InvalidScaleCountError(
            f"非法尺度数 scales={scales!r}：必须是 >=1 的整数；"
            f"invalid scale count: expected integer >= 1"
        )
    levels = [image]
    for _ in range(1, scales):
        levels.append(_gaussian_blur_downsample(levels[-1]))
    return levels


# ---------------------------------------------------------------------------
# 梯度图与方向直方图
# ---------------------------------------------------------------------------


def _gradient_maps(level, bins):
    """计算一层图像的逐像素梯度幅值与方向 bin 坐标（无向方向 [0, pi)）。

    返回 ``(magnitude, position)`` 两个与图像同形的浮点二维表；
    ``position`` 是 ``angle/pi*bins`` 的连续 bin 坐标，供软投票插值。
    遇到 NaN/Inf 梯度（通常来自输入 NaN）抛 :class:`InvalidImageError`。
    """
    h = len(level)
    w = len(level[0])
    magnitude = [[0.0] * w for _ in range(h)]
    position = [[0.0] * w for _ in range(h)]
    angle_scale = bins / math.pi

    for r in range(h):
        rm = r - 1 if r > 0 else 0
        rp = r + 1 if r < h - 1 else h - 1
        row = level[r]
        row_m = level[rm]
        row_p = level[rp]
        mag_row = magnitude[r]
        pos_row = position[r]
        for c in range(w):
            cm = c - 1 if c > 0 else 0
            cp = c + 1 if c < w - 1 else w - 1

            gx = (
                row_m[cp] + 2.0 * row[cp] + row_p[cp]
                - row_m[cm] - 2.0 * row[cm] - row_p[cm]
            )
            gy = (
                row_p[cm] + 2.0 * row_p[c] + row_p[cp]
                - row_m[cm] - 2.0 * row_m[c] - row_m[cp]
            )
            if not (math.isfinite(gx) and math.isfinite(gy)):
                raise InvalidImageError(
                    "图像梯度出现 NaN/Inf，输入图像可能含非法数值；"
                    "gradient is non-finite (input may contain NaN/Inf)"
                )

            m = math.hypot(gx, gy)
            mag_row[c] = m
            if m > 1e-12:
                angle = math.atan2(gy, gx) % math.pi
                p = angle * angle_scale
                if p >= bins:
                    p = 0.0
                pos_row[c] = p
    return magnitude, position


def _level_cell_histograms(mag, pos, center_x, center_y, radius, cells, bins):
    """在单层上提取查询点邻域的 ``cells x cells`` 个方向直方图。

    返回长度 ``cells*cells*bins`` 的扁平向量；每个空间单元内的 bin 直方图
    已做 L1 归一化（单元无梯度时该单元为全零）。
    """
    h = len(mag)
    w = len(mag[0])
    n_cells = cells * cells
    blocks = [0.0] * (n_cells * bins)
    patch = 2 * radius + 1
    cell_scale = cells / patch

    cr = _clamp_index(int(round(center_y)), h)
    cc = _clamp_index(int(round(center_x)), w)

    for dy in range(-radius, radius + 1):
        r = cr + dy
        if r < 0:
            r = 0
        elif r >= h:
            r = h - 1
        mag_row = mag[r]
        pos_row = pos[r]
        # 像素所属的行单元（dy 对应 y / 行方向）
        cell_y = int((dy + radius) * cell_scale)
        if cell_y >= cells:
            cell_y = cells - 1
        for dx in range(-radius, radius + 1):
            c = cc + dx
            if c < 0:
                c = 0
            elif c >= w:
                c = w - 1

            m = mag_row[c]
            if m <= 1e-12:
                continue
            p = pos_row[c]

            cell_x = int((dx + radius) * cell_scale)
            if cell_x >= cells:
                cell_x = cells - 1
            cell = cell_y * cells + cell_x
            base = cell * bins

            i0 = int(p)
            if i0 >= bins:
                i0 = bins - 1
            frac = p - i0
            i1 = i0 + 1 if i0 + 1 < bins else 0

            # 相邻 bin 三角软投票，权重为梯度幅值
            blocks[base + i0] += m * (1.0 - frac)
            blocks[base + i1] += m * frac

    # 每个空间单元单独 L1 归一化
    result = [0.0] * len(blocks)
    for cell in range(n_cells):
        base = cell * bins
        total = 0.0
        for b in range(bins):
            total += blocks[base + b]
        if total > 0.0:
            inv = 1.0 / total
            for b in range(bins):
                result[base + b] = blocks[base + b] * inv
    return result


# ---------------------------------------------------------------------------
# 幂迭代 PCA
# ---------------------------------------------------------------------------


def _null_basis_vector(orthonormal, dim, seed):
    """在已正交向量张成空间的补空间中取一个单位向量（确定性，用于零特征值补基）。"""
    for j in range(dim):
        cand = [0.0] * dim
        cand[j] = 1.0
        w = cand
        for u in orthonormal:
            dot = sum(map(_mul, w, u))
            if dot:
                w = [a - dot * b for a, b in zip(w, u)]
        nrm = _l2_norm(w)
        if nrm > 1e-12:
            return [x / nrm for x in w]
    # 理论上不可达：orthonormal 至多 dim-1 个向量
    v = [math.sin((i + 1) * (seed + 1) * 1.713) for i in range(dim)]
    nrm = _l2_norm(v) or 1.0
    return [x / nrm for x in v]


def power_iteration_basis(matrix, k, max_iter=300, tol=1e-13):
    """对数据矩阵 ``matrix``（n x D 的 list[list[float]]；可以是中心化后的
    矩阵，也可以是原始归一化特征）用幂迭代求前 ``k`` 个主成分基向量。

    不显式构造协方差矩阵：每次迭代用 ``y = X v`` 与 ``w = X^T y`` 完成
    两次矩阵乘（等价于乘协方差）。每求出一个分量就对已求分量做
    Gram-Schmidt 正交去偏置（deflation）。返回 ``(basis, eigenvalues)``：
    ``basis`` 是长度 k、每个长度 D 的正交单位向量列表（行即主成分），
    ``eigenvalues`` 是对应的协方差特征值（降序，补基分量为 0）。
    """
    n = len(matrix)
    if n == 0:
        raise ValueError("power_iteration_basis: empty data matrix")
    d = len(matrix[0])
    k = min(k, d)
    denom = float(max(1, n - 1))

    components = []
    eigenvalues = []

    for comp in range(k):
        # 确定性初值（不使用随机数，保证同输入同结果）
        v = [math.sin((i + 1) * (comp + 1) * 12.9898 + 78.233) for i in range(d)]
        nrm = _l2_norm(v)
        v = [x / nrm for x in v]

        found = False
        for _it in range(max_iter):
            # y = X @ v
            y = [sum(map(_mul, row, v)) for row in matrix]
            # w = X^T @ y  (正比于 C v)
            w = [0.0] * d
            for i in range(n):
                yi = y[i]
                if yi == 0.0:
                    continue
                row = matrix[i]
                for j in range(d):
                    w[j] += row[j] * yi

            # 对已接受分量正交去偏置（秩耗尽时的 None 占位稍后补零特征基）
            for u in components:
                if u is None:
                    continue
                dot = sum(map(_mul, w, u))
                if dot != 0.0:
                    w = [a - dot * b for a, b in zip(w, u)]

            wn = _l2_norm(w)
            if wn <= 1e-14:
                # 该方向已无方差（秩耗尽），后续用补空间向量补齐
                v = None
                break

            w = [x / wn for x in w]
            # 符号约定：最大绝对值分量为正，保证结果确定
            pivot = max(range(d), key=lambda j: abs(w[j]))
            if w[pivot] < 0.0:
                w = [-x for x in w]

            alignment = abs(sum(map(_mul, v, w)))
            v = w
            if alignment > 1.0 - tol:
                found = True
                break

        if v is None:
            components.append(None)  # 占位，稍后补零特征基
            eigenvalues.append(0.0)
            continue

        # 用最终向量重算 Rayleigh 特征值 lambda = ||X v||^2 / (n-1)
        y = [sum(map(_mul, row, v)) for row in matrix]
        lam = sum(yi * yi for yi in y) / denom
        components.append(v)
        eigenvalues.append(lam)
        found = True

    # 秩不足时用补空间的确定性正交向量补齐到 k 个
    basis = []
    for i, comp_vec in enumerate(components):
        if comp_vec is None:
            comp_vec = _null_basis_vector(basis, d, i)
        basis.append(comp_vec)

    # 最终正交化抛光（CGS），把逐对内积压到机器精度
    ortho = []
    for v in basis:
        w = v[:]
        for u in ortho:
            dot = sum(map(_mul, w, u))
            if dot != 0.0:
                w = [a - dot * b for a, b in zip(w, u)]
        nrm = _l2_norm(w)
        if nrm <= 1e-14:
            w = _null_basis_vector(ortho, d, len(ortho))
        else:
            w = [x / nrm for x in w]
        pivot = max(range(d), key=lambda j: abs(w[j]))
        if w[pivot] < 0.0:
            w = [-x for x in w]
        ortho.append(w)

    return ortho, eigenvalues


class PCA:
    """幂迭代主成分分析的最小实现（仅标准库）。

    ``center=True``（默认）做标准中心化 PCA；``center=False`` 对原始特征
    矩阵直接求主方向（均值自由 PCA，等价于对 ``X^T X`` 幂迭代），适用于
    已经过 L2 归一化、且零向量必须映射到零得分的特征。
    """

    def __init__(self, n_components, center=True):
        if not isinstance(n_components, int) or isinstance(n_components, bool) or n_components < 1:
            raise InvalidComponentCountError(
                f"非法降维维数 dim={n_components!r}：必须是 >=1 的整数"
            )
        self.n_components = n_components
        self.center = bool(center)
        self.mean = []
        self.components = []
        self.eigenvalues = []
        self.explained_variance_ratio = []
        self.total_variance = 0.0
        self.fitted = False

    def fit(self, features):
        if not isinstance(features, (list, tuple)) or len(features) == 0:
            raise InvalidImageError("PCA.fit 需要非空特征向量列表")
        d = len(features[0])
        if d == 0 or any(not isinstance(v, (int, float)) for v in features[0]):
            raise InvalidImageError("PCA.fit: 特征向量必须是非空数值向量")
        for row in features:
            if len(row) != d:
                raise InvalidImageError("PCA.fit: 特征向量长度不一致")
            for v in row:
                if not math.isfinite(v):
                    raise InvalidImageError("PCA.fit: 特征含 NaN/Inf")

        k = min(self.n_components, d)
        n = len(features)
        if self.center:
            mean = [sum(row[j] for row in features) / n for j in range(d)]
            matrix = [[row[j] - mean[j] for j in range(d)] for row in features]
            variance_denom = float(max(1, n - 1))
        else:
            mean = [0.0] * d
            matrix = [list(row) for row in features]
            variance_denom = float(max(1, n))

        basis, eigenvalues = power_iteration_basis(matrix, k)
        self.mean = mean
        self.components = basis
        self.eigenvalues = eigenvalues[:k]
        self.total_variance = (
            sum(x * x for row in matrix for x in row) / variance_denom
        )
        if self.total_variance > 0.0:
            self.explained_variance_ratio = [
                max(0.0, e) / self.total_variance for e in self.eigenvalues
            ]
        else:
            self.explained_variance_ratio = [0.0] * k
        self.fitted = True
        return self

    def project(self, vector):
        """把高维向量投影到 PCA 基，返回长度 ``n_components`` 的得分（未归一化）。"""
        if not self.fitted:
            raise DescriptorError("PCA 尚未 fit")
        if not self.center:
            # 均值自由 PCA：mean 为零，直接做 K 个点积（密集取点热路径）
            return [sum(map(_mul, w, vector)) for w in self.components]
        d = len(self.mean)
        centered = [vector[j] - self.mean[j] for j in range(d)]
        return [sum(map(_mul, w, centered)) for w in self.components]

    def reconstruct(self, vector):
        """用低维得分重构高维向量：``mean + W z``。"""
        z = self.project(vector)
        d = len(self.mean)
        out = self.mean[:]
        for k in range(len(self.components)):
            zk = z[k]
            if zk == 0.0:
                continue
            w = self.components[k]
            for j in range(d):
                out[j] += zk * w[j]
        return out

    def reconstruction_error(self, vector, kind="max_abs"):
        """返回单向量的重构误差（``max_abs`` 或 ``l2``）。"""
        rec = self.reconstruct(vector)
        if kind == "l2":
            return _l2_norm([a - b for a, b in zip(vector, rec)])
        return max(abs(a - b) for a, b in zip(vector, rec))


# ---------------------------------------------------------------------------
# 图像旋转与秩相关（供距离排序一致性验证与外部使用）
# ---------------------------------------------------------------------------


def rotate_image(image, angle_deg, fill=0.0):
    """绕图像中心旋转 ``angle_deg`` 度（逆时针为正），双线性插值，输出同尺寸。

    目标像素用逆映射采样源图；落在源图外的位置填 ``fill``。纯标准库实现。
    """
    h = len(image)
    w = len(image[0])
    angle = math.radians(angle_deg)
    ca, sa = math.cos(angle), math.sin(angle)
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    out = [[fill] * w for _ in range(h)]

    for r in range(h):
        out_row = out[r]
        for c in range(w):
            dx = c - cx
            dy = r - cy
            sx = cx + ca * dx + sa * dy
            sy = cy - sa * dx + ca * dy
            # 三角函数在 90/360 度等整角处有 ~1e-16 级误差，可能让本应落在
            # 边界上的坐标略微越界；对该量级的越界做夹取，真正落在图外的
            # 采样仍按 fill 处理。
            eps = 1e-9
            if -eps <= sx <= w - 1.0 + eps and -eps <= sy <= h - 1.0 + eps:
                if sx < 0.0:
                    sx = 0.0
                elif sx > w - 1.0:
                    sx = w - 1.0
                if sy < 0.0:
                    sy = 0.0
                elif sy > h - 1.0:
                    sy = h - 1.0
                x0 = int(math.floor(sx))
                y0 = int(math.floor(sy))
                x1 = x0 + 1 if x0 + 1 < w else w - 1
                y1 = y0 + 1 if y0 + 1 < h else h - 1
                fx = sx - x0
                fy = sy - y0
                v00 = image[y0][x0]
                v10 = image[y0][x1]
                v01 = image[y1][x0]
                v11 = image[y1][x1]
                top = v00 * (1.0 - fx) + v10 * fx
                bottom = v01 * (1.0 - fx) + v11 * fx
                out_row[c] = top * (1.0 - fy) + bottom * fy
            else:
                out_row[c] = fill
    return out


def _average_ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0  # 1-based 平均秩
        for t in range(i, j):
            ranks[order[t]] = avg_rank
        i = j
    return ranks


def spearman(a, b):
    """Spearman 秩相关系数（含结平均秩）；常量序列返回 0.0。"""
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("spearman: 需要两个等长且长度 >=2 的序列")
    ra = _average_ranks(a)
    rb = _average_ranks(b)
    ma = sum(ra) / len(ra)
    mb = sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = math.sqrt(sum((x - ma) ** 2 for x in ra))
    db = math.sqrt(sum((y - mb) ** 2 for y in rb))
    if da <= 1e-15 or db <= 1e-15:
        return 0.0
    return num / (da * db)


# ---------------------------------------------------------------------------
# 合成训练库（确定性，供未显式 fit 时的默认 PCA 使用）
# ---------------------------------------------------------------------------


def _ridge_image(n, cx, cy, theta, width=1.0):
    """生成中心过一条高斯亮脊（模拟特定方向边缘/条带）的 n x n 图像。"""
    nx = -math.sin(theta)
    ny = math.cos(theta)
    img = [[0.0] * n for _ in range(n)]
    denom = 2.0 * width * width
    for r in range(n):
        row = img[r]
        dy = r - cy
        for c in range(n):
            dx = c - cx
            d = dx * nx + dy * ny
            row[c] = math.exp(-(d * d) / denom)
    return img


def _disk_image(n, cx, cy, radius=4.0):
    img = [[0.0] * n for _ in range(n)]
    r2 = radius * radius
    for r in range(n):
        for c in range(n):
            d2 = (c - cx) ** 2 + (r - cy) ** 2
            if d2 <= r2:
                img[r][c] = math.exp(-(d2 - r2) / (2.0 * 1.2 * 1.2))
    return img


def _cross_image(n, cx, cy, width=1.0):
    img = _ridge_image(n, cx, cy, 0.0, width=width)
    other = _ridge_image(n, cx, cy, math.pi / 2.0, width=width)
    return [[max(a, b) for a, b in zip(ra, rb)] for ra, rb in zip(img, other)]


def _corner_image(n, cx, cy):
    """L 形角点图案：两条正交亮脊在中心相交但只占半侧。"""
    img = [[0.0] * n for _ in range(n)]
    w = 1.0
    for r in range(n):
        for c in range(n):
            dx = c - cx
            dy = r - cy
            # 竖直脊（x≈0，且 y>=0 半侧）与水平脊（y≈0，且 x>=0 半侧）
            v = 0.0
            if dy >= -1.5 and abs(dx) <= 1.2:
                v = max(v, math.exp(-(dx * dx) / (2 * w * w)))
            if dx >= -1.5 and abs(dy) <= 1.2:
                v = max(v, math.exp(-(dy * dy) / (2 * w * w)))
            img[r][c] = v
    return img


# ---------------------------------------------------------------------------
# 主 API
# ---------------------------------------------------------------------------


class Descriptor:
    """多尺度拼接 HOG + 幂迭代 PCA 局部描述子。

    参数
    ----
    cells : int
        每个描述窗口每边划分的空间单元数（经典 HOG 的 cells x cells），>=1。
    bins : int
        每个方向直方图的 bin 数，>=1。``bins()`` 原样返回该值。
    radius : int
        查询点周围窗口半径（像素），窗口边长 ``2*radius+1``，>=0。
    scales : int, optional
        多尺度金字塔层数，1..8，默认 3。非法时抛
        :class:`InvalidScaleCountError`。也可用别名 ``n_scales`` /
        ``scale_count`` / ``num_scales`` / ``levels`` / ``pyramid_levels``。
    dim : int, optional
        PCA 降维后的描述子维数，1..``scales*cells*cells*bins``，默认
        ``min(16, 特征维数)``。非法时抛
        :class:`InvalidComponentCountError`。也可用别名
        ``n_components`` / ``components`` / ``pca_dim`` / ``reduced_dim`` /
        ``target_dim`` / ``num_components`` / ``k``。

    典型用法
    --------
    >>> d = Descriptor(2, 8, 1, scales=3, dim=8)
    >>> vec = d.compute(image, x, y)      # 长度 dim 的单位描述子
    >>> h = d.histogram(image, x, y)      # 长度 D 的多尺度拼接高维特征
    >>> d.fit([h1, h2, ...])              # 用自己的特征集重拟合 PCA
    >>> d.basis()                         # 正交 PCA 基（逐对内积 ~0）
    >>> d.reconstruct(h)                   # 由低维得分重构高维特征
    """

    DEFAULT_SCALES = 3
    DEFAULT_DIM = 16
    MAX_SCALES = 8
    MAX_CELLS = 32
    MAX_BINS = 64
    MAX_RADIUS = 32
    CACHE_MAX_ENTRIES = 8

    _SCALE_ALIASES = (
        "n_scales", "scale_count", "num_scales", "n_levels",
        "levels", "pyramid_levels", "num_levels",
    )
    _DIM_ALIASES = (
        "n_components", "components", "pca_dim", "reduced_dim",
        "target_dim", "num_components", "n_dims", "output_dim", "k",
    )

    def __init__(self, cells=4, bins=8, radius=2, scales=None, dim=None, **kwargs):
        scales = self._resolve_alias(scales, kwargs, self._SCALE_ALIASES, "scales")
        dim = self._resolve_alias(dim, kwargs, self._DIM_ALIASES, "dim")
        if kwargs:
            raise TypeError(f"Descriptor 收到未知关键字参数: {sorted(kwargs)}")

        self.cells = _as_count(
            "cells", cells, 1, self.MAX_CELLS, InvalidCellsError
        )
        self.n_bins = _as_count(
            "bins", bins, 1, self.MAX_BINS, InvalidBinsError
        )
        self.radius = _as_count(
            "radius", radius, 0, self.MAX_RADIUS, InvalidRadiusError
        )
        if scales is None:
            scales = self.DEFAULT_SCALES
        self.scales = _as_count(
            "scales", scales, 1, self.MAX_SCALES, InvalidScaleCountError
        )

        self.feature_dim = self.scales * self.cells * self.cells * self.n_bins

        if dim is None:
            dim = min(self.DEFAULT_DIM, self.feature_dim)
        self.dim = _as_count(
            "dim", dim, 1, self.feature_dim, InvalidComponentCountError
        )

        # 同图密集取点时复用金字塔与梯度图（输入视为只读、不可原地修改）
        self._cache = {}
        self._cache_order = []

        # 描述子流水线使用均值自由 PCA：特征已 L2 归一化，保证零特征->零得分
        self.pca = PCA(self.dim, center=False)
        self._autofit_pca()

    @staticmethod
    def _resolve_alias(primary, kwargs, aliases, canonical):
        if primary is not None:
            return primary
        for name in aliases:
            if name in kwargs and kwargs[name] is not None:
                return kwargs.pop(name)
        return None

    # -- 基本访问器（仓库自带测试与外部脚本使用） --------------------------

    def bins(self):
        """返回方向直方图 bin 数（int）。"""
        return self.n_bins

    def cells_count(self):
        return self.cells

    def radius_value(self):
        return self.radius

    def scale_count(self):
        return self.scales

    def component_count(self):
        return self.dim

    def feature_length(self):
        """高维多尺度拼接特征长度 D = scales*cells*cells*bins。"""
        return self.feature_dim

    def basis(self):
        """返回 PCA 正交基：长度 dim 的列表，每个元素是长度 D 的单位向量。"""
        return [row[:] for row in self.pca.components]

    def mean(self):
        return self.pca.mean[:]

    def eigenvalues(self):
        return self.pca.eigenvalues[:]

    def explained_variance_ratio(self):
        return self.pca.explained_variance_ratio[:]

    # -- 图像校验与缓存 ----------------------------------------------------

    @staticmethod
    def _check_shape(image):
        if not isinstance(image, (list, tuple)) or len(image) == 0:
            raise InvalidImageError(
                "图像必须是非空的二维数值序列（list[list[float]]）；image is empty"
            )
        width = None
        for row in image:
            if not isinstance(row, (list, tuple)) or len(row) == 0:
                raise InvalidImageError("图像的每一行必须是非空序列；empty row")
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise InvalidImageError("图像各行长度不一致（ragged image）")
        return len(image), width

    @staticmethod
    def _check_finite(image):
        for row in image:
            for v in row:
                if not _is_real_number(v) or not math.isfinite(v):
                    raise InvalidImageError(
                        "图像像素必须是有限数值（不含 NaN/Inf/字符串）；"
                        "image contains non-finite or non-numeric pixels"
                    )

    def _prepare(self, image):
        """返回（并缓存）图像的金字塔层与各层梯度图。"""
        height, width = self._check_shape(image)
        key = id(image)
        fp = (
            height, width,
            image[0][0], image[0][width - 1],
            image[height - 1][0], image[height - 1][width - 1],
        )
        entry = self._cache.get(key)
        if entry is not None and entry["fp"] == fp:
            try:
                self._cache_order.remove(key)
            except ValueError:
                pass
            self._cache_order.append(key)
            return entry

        # 缓存未命中：做完整数值校验（含 NaN/Inf），再构建金字塔与梯度图
        self._check_finite(image)
        levels = build_pyramid(image, self.scales)
        maps = [_gradient_maps(level, self.n_bins) for level in levels]
        entry = {"fp": fp, "levels": levels, "maps": maps}
        self._cache[key] = entry
        self._cache_order.append(key)
        while len(self._cache_order) > self.CACHE_MAX_ENTRIES:
            old_key = self._cache_order.pop(0)
            self._cache.pop(old_key, None)
        return entry

    def pyramid(self, image):
        """构建并返回多尺度金字塔（各层图像的深拷贝，可安全检查）。"""
        entry = self._prepare(image)
        return [[row[:] for row in level] for level in entry["levels"]]

    # -- 直方图 / 高维特征 -------------------------------------------------

    def _level_features(self, maps, x, y):
        """每一级返回该级拼接的单元直方图（长度 cells*cells*bins）。"""
        per_level = []
        for level_index, (mag, pos) in enumerate(maps):
            scale_center = 1.0 / float(1 << level_index)
            cx = x * scale_center
            cy = y * scale_center
            per_level.append(
                _level_cell_histograms(
                    mag, pos, cx, cy, self.radius, self.cells, self.n_bins
                )
            )
        return per_level

    def scale_histograms(self, image, x, y):
        """返回各级的梯度方向直方图拼接向量（list[list[float]]，每级长度
        ``cells*cells*bins``；单元内已 L1 归一化，未做跨级全局归一化）。"""
        entry = self._prepare(image)
        return [vec[:] for vec in self._level_features(entry["maps"], x, y)]

    def _feature_from_maps(self, maps, x, y):
        parts = self._level_features(maps, x, y)
        h = []
        for part in parts:
            h.extend(part)
        h, _ = _l2_normalize(h)
        return h

    def histogram(self, image, x, y):
        """多尺度拼接梯度方向直方图（PCA 前的高维特征）。

        返回长度 ``feature_dim = scales*cells*cells*bins`` 的 L2 归一化
        向量（list[float]）。常量图返回全零向量。
        """
        entry = self._prepare(image)
        return self._feature_from_maps(entry["maps"], x, y)

    # -- PCA 拟合 ----------------------------------------------------------

    def fit(self, features):
        """用一组高维特征向量（长度均为 ``feature_dim``）重拟合 PCA。"""
        if not isinstance(features, (list, tuple)) or len(features) == 0:
            raise InvalidImageError("fit 需要非空的特征向量列表")
        d = self.feature_dim
        cleaned = []
        for vec in features:
            if not isinstance(vec, (list, tuple)) or len(vec) != d:
                raise InvalidComponentCountError(
                    f"fit 的每个特征向量长度必须为 {d}（当前为 "
                    f"{len(vec) if isinstance(vec,(list,tuple)) else type(vec).__name__}）"
                )
            for v in vec:
                if not _is_real_number(v) or not math.isfinite(v):
                    raise InvalidImageError("fit 特征含 NaN/Inf 或非数值")
            cleaned.append([float(v) for v in vec])
        self.pca.fit(cleaned)
        return self

    def fit_images(self, images):
        """用一组图像在各自中心处的高维直方图特征拟合 PCA。"""
        features = [
            self.histogram(img, len(img[0]) // 2, len(img) // 2)
            for img in images
        ]
        return self.fit(features)

    def _autofit_pca(self):
        """用确定性的合成方向图案库拟合默认 PCA，使开箱即可 compute。

        该库覆盖 ``bins*2`` 个均匀方向的亮脊以及十字/圆盘/角点图案，
        与真实多尺度 HOG 特征同分布同维度；显式调用 :meth:`fit` 后会被
        用户数据的 PCA 覆盖。
        """
        n = 28
        c = n // 2
        bank = []
        n_angles = max(12, self.n_bins * 2)
        for a in range(n_angles):
            theta = math.pi * a / n_angles
            img = _ridge_image(n, c, c, theta, width=1.0)
            bank.append(self.histogram(img, c, c))
        bank.append(self.histogram(_cross_image(n, c, c), c, c))
        bank.append(self.histogram(_disk_image(n, c, c, radius=4.0), c, c))
        bank.append(self.histogram(_corner_image(n, c, c), c, c))
        self.fit(bank)

    # -- 降维 / 重构 / 描述子 ---------------------------------------------

    def project(self, image_or_vector, x=None, y=None):
        """把高维特征（或直接给 ``histogram`` 向量）投影为 PCA 得分。"""
        if x is None and y is None:
            h = list(image_or_vector)
        else:
            h = self.histogram(image_or_vector, x, y)
        return self.pca.project(h)

    def reconstruct(self, feature):
        """由高维特征的 PCA 得分重构高维向量（重构误差可由此衡量）。"""
        return self.pca.reconstruct(feature)

    def reconstruction_error(self, feature, kind="max_abs"):
        """单特征的 PCA 重构误差（``max_abs`` 最大绝对误差或 ``l2``）。"""
        return self.pca.reconstruction_error(feature, kind=kind)

    def _descriptor_from_feature(self, h):
        if not any(h):
            # 常量图 / 无梯度：题面要求精确零向量
            return [0.0] * self.dim
        z = self.pca.project(h)
        zn = _l2_norm(z)
        if zn <= 1e-12:
            return [0.0] * self.dim
        inv = 1.0 / zn
        return [v * inv for v in z]

    def compute(self, image, x, y):
        """计算查询点 ``(x, y)`` 的低维单位描述子（长度 ``dim``）。

        非常量区域返回 L2 范数为 1（误差 <= 1e-12）的 float 列表；
        常量图返回长度 ``dim`` 的精确零向量。同一输入多次调用结果完全
        一致（确定性），且不修改输入图像。
        """
        entry = self._prepare(image)
        h = self._feature_from_maps(entry["maps"], x, y)
        return self._descriptor_from_feature(h)

    def describe_image(self, image):
        """对整幅图像逐像素（行优先）计算描述子，返回长度 H*W 的列表。

        金字塔与梯度图只构建一次，是“1 万像素”吞吐场景的推荐入口。
        """
        entry = self._prepare(image)
        height, width = self._check_shape(image)
        maps = entry["maps"]
        result = []
        for y in range(height):
            for x in range(width):
                h = self._feature_from_maps(maps, x, y)
                result.append(self._descriptor_from_feature(h))
        return result
