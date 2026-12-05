"""DoG 尺度空间斑点检测（仅使用 Python 标准库）。

实现要点
--------
* :class:`BlobDetect` 构建高斯-差分（Difference of Gaussians, DoG）尺度
  金字塔，并在 *尺度 × 行 × 列* 三维邻域内取局部极值。
* 尺度按几何级数采样（每个尺度 sigma 相对前一尺度乘固定因子 k），
  尺度在 log 空间均匀；尺度数增加时只在尾部追加尺度、已有尺度不变，
  使最近网格尺度对任意目标的误差随尺度数单调不增（网格嵌套）。
* 尺度与半径的解析关系为 ``radius = sqrt(2) * sigma``
  （归一化高斯拉普拉斯的零交叉半径，也是 DoG 教学实现中的标准约定）。
* 同一空间位置（8 邻域）在相邻尺度上的多个极值只保留响应最强的一个，
  因此同一斑点不会在相邻尺度重复检出。
"""

import math

__all__ = [
    "BlobDetect",
    "Blob",
    "BlobError",
    "InvalidScaleCountError",
    "InvalidSigmaError",
    "InvalidThresholdError",
    "InvalidImageError",
]

# 尺度 -> 半径 的解析系数（归一化 LoG 零交叉半径 = sqrt(2) * sigma）
_RADIUS_FACTOR = math.sqrt(2.0)

# 高斯核截断半径（单位 sigma）
_TRUNCATE = 3.0


class BlobError(ValueError):
    """斑点检测相关错误的基类（同时是 :class:`ValueError`）。"""


class InvalidScaleCountError(BlobError):
    """非法尺度数（sigmas 必须是 >= 1 的整数）。"""


class InvalidSigmaError(BlobError):
    """非法初始 sigma（必须是有限且大于 0 的数值）。"""


class InvalidThresholdError(BlobError):
    """InvalidThresholdError：非法阈值（thresh 必须为有限正数）。"""


class InvalidImageError(BlobError):
    """非法输入图像。"""


class Blob(tuple):
    """斑点：三元组 ``(x, y, radius)``，另附 ``sigma`` 与 ``scale`` 元数据。

    坐标约定：``x`` 为列号、``y`` 为行号；继承自 tuple，与普通三元组
    完全相等，可直接用 ``blob[0]`` / ``blob[1]`` / ``blob[2]`` 访问。
    """

    def __new__(cls, x, y, sigma, scale):
        obj = super().__new__(cls, (x, y, _RADIUS_FACTOR * sigma))
        obj.sigma = sigma
        obj.scale = scale
        return obj

    @property
    def x(self):
        return self[0]

    @property
    def y(self):
        return self[1]

    @property
    def col(self):
        """列号（即 x）。"""
        return self[0]

    @property
    def row(self):
        """行号（即 y）。"""
        return self[1]

    @property
    def radius(self):
        return self[2]

    def __repr__(self):
        return ("Blob(x=%r, y=%r, radius=%r, sigma=%r, scale=%r)"
                % (self[0], self[1], self[2], self.sigma, self.scale))


def _is_finite_positive_number(value):
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value > 0)


class BlobDetect:
    """DoG 尺度空间斑点检测器。

    Parameters
    ----------
    sigmas:
        尺度数（金字塔中的高斯层数，必须为 >= 1 的整数）。
    thresh:
        DoG 响应阈值（> 0），尺度空间极值的响应绝对值必须严格超过它。
    sigma0:
        初始尺度 sigma_0（> 0，默认 1.6，SIFT 约定）。
        也可通过关键字 ``sigma`` / ``initial_sigma`` 传入。
    """

    def __init__(self, sigmas, thresh, sigma0=1.6, **kwargs):
        # 允许不同的初始 sigma 关键字命名
        for alias in ("sigma", "initial_sigma", "init_sigma"):
            if alias in kwargs:
                sigma0 = kwargs.pop(alias)
        if kwargs:
            raise InvalidSigmaError(
                "invalid initial sigma: unknown argument %r"
                % next(iter(kwargs)))

        # --- 尺度数校验（与初始 sigma 可区分报错）---
        if (isinstance(sigmas, bool) or not isinstance(sigmas, int)
                or sigmas < 1):
            raise InvalidScaleCountError(
                "invalid scale count: sigmas=%r must be an integer >= 1"
                % (sigmas,))
        # --- 初始 sigma 校验 ---
        if not _is_finite_positive_number(sigma0):
            raise InvalidSigmaError(
                "invalid initial sigma: sigma0=%r must be a finite number > 0"
                % (sigma0,))
        # --- 阈值校验 ---
        if not _is_finite_positive_number(thresh):
            raise InvalidThresholdError(
                "invalid threshold: thresh=%r must be a finite number > 0"
                % (thresh,))

        self.num_sigmas = sigmas
        self.thresh = float(thresh)
        self.sigma0 = float(sigma0)

        # 固定公比的几何级数尺度采样：sigma_i = sigma0 * k^i。
        # 尺度数增加时只在尾部追加更大尺度、已有尺度保持不变（网格嵌套），
        # 因此对任意目标尺度，最近网格尺度的误差随尺度数单调不增，
        # 检出半径误差亦单调不增。k = sqrt(2)（每尺度乘 sqrt2，两尺度一倍频）。
        self._k = math.sqrt(2.0)
        self._sigmas = [float(sigma0) * (self._k ** i) for i in range(sigmas)]

    # ------------------------------------------------------------------ #
    # 公开属性
    # ------------------------------------------------------------------ #
    @property
    def sigmas(self):
        """各尺度的 sigma 列表（长度等于尺度数）。"""
        return list(self._sigmas)

    def radius(self, scale):
        """尺度 ``scale``（从 0 起的整数索引）对应的解析斑点半径。

        解析关系：``radius(scale) = sqrt(2) * sigma(scale)``。
        """
        if isinstance(scale, bool) or not isinstance(scale, int):
            raise InvalidScaleCountError(
                "invalid scale index: %r must be an integer" % (scale,))
        if not 0 <= scale < self.num_sigmas:
            raise InvalidScaleCountError(
                "scale index %r out of range [0, %d)"
                % (scale, self.num_sigmas))
        return _RADIUS_FACTOR * self._sigmas[scale]

    # ------------------------------------------------------------------ #
    # 图像校验与高斯滤波
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_image(image):
        if not isinstance(image, (list, tuple)) or len(image) == 0:
            raise InvalidImageError("image must be a non-empty 2D sequence")
        width = None
        flat = []
        for row in image:
            if not isinstance(row, (list, tuple)) or len(row) == 0:
                raise InvalidImageError(
                    "image rows must be non-empty sequences")
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise InvalidImageError("image rows must have equal length")
            for value in row:
                if (isinstance(value, bool)
                        or not isinstance(value, (int, float))):
                    raise InvalidImageError("image pixels must be numeric")
                if not math.isfinite(value):
                    raise InvalidImageError(
                        "image pixels must be finite (no NaN/Inf)")
                flat.append(float(value))
        return flat, len(image), width

    @staticmethod
    def _gaussian_kernel(sigma):
        radius = max(1, int(math.ceil(_TRUNCATE * sigma)))
        core = [math.exp(-(d * d) / (2.0 * sigma * sigma))
                for d in range(radius + 1)]
        kernel = core[:0:-1] + core
        total = sum(kernel)
        return [v / total for v in kernel], radius

    @staticmethod
    def _blur(flat, height, width, sigma):
        """可分离高斯滤波（边界采用 clamp 延拓）。"""
        kernel, radius = BlobDetect._gaussian_kernel(sigma)
        klen = len(kernel)

        # 预计算 clamp 索引，避免内层循环反复做边界判断
        col_idx = [
            [min(width - 1, max(0, x + d))
             for d in range(-radius, radius + 1)]
            for x in range(width)
        ]
        row_idx = [
            [min(height - 1, max(0, y + d)) * width
             for d in range(-radius, radius + 1)]
            for y in range(height)
        ]

        tmp = [0.0] * (height * width)
        for y in range(height):
            base = y * width
            for x in range(width):
                ids = col_idx[x]
                acc = 0.0
                for t in range(klen):
                    acc += kernel[t] * flat[base + ids[t]]
                tmp[base + x] = acc

        dst = [0.0] * (height * width)
        for y in range(height):
            base = y * width
            ids = row_idx[y]
            for x in range(width):
                acc = 0.0
                for t in range(klen):
                    acc += kernel[t] * tmp[x + ids[t]]
                dst[base + x] = acc
        return dst

    def _dog_planes(self, flat, height, width):
        """构建 DoG 尺度金字塔（扁平数组形式，供内部复用）。"""
        # 增量高斯模糊：G(sigma_{i+1}) = G(sigma_i) * G(delta_i)，
        # delta_i = sqrt(sigma_{i+1}^2 - sigma_i^2)，与 SIFT 一致。
        gaussian = self._blur(flat, height, width, self._sigmas[0])
        dog_flats = []
        size = height * width
        for i in range(1, self.num_sigmas):
            delta = math.sqrt(self._sigmas[i] ** 2
                              - self._sigmas[i - 1] ** 2)
            nxt = self._blur(gaussian, height, width, delta)
            dog_flats.append([nxt[p] - gaussian[p] for p in range(size)])
            gaussian = nxt
        return dog_flats

    def pyramid(self, image):
        """构建 DoG 尺度金字塔。

        返回长度为 ``sigmas - 1`` 的列表，每个元素是一层 DoG 响应图
        （二维 list，尺寸与输入图像相同）。尺度数为 1 时返回空列表。
        """
        flat, height, width = self._validate_image(image)
        dog_flats = self._dog_planes(flat, height, width)
        return [
            [[dog[y * width + x] for x in range(width)]
             for y in range(height)]
            for dog in dog_flats
        ]

    # ------------------------------------------------------------------ #
    # 尺度空间极值与斑点
    # ------------------------------------------------------------------ #
    def _extrema(self, dog_flats, height, width):
        """在 (scale, y, x) 三维邻域内做 3x3x3 局部极值（含尺度边界层）。"""
        thresh = self.thresh
        num_dog = len(dog_flats)
        extrema = []  # (scale, y, x, response)
        offsets = (-width, 0, width)

        for s in range(num_dog):
            cur = dog_flats[s]
            prev = dog_flats[s - 1] if s > 0 else None
            nxt = dog_flats[s + 1] if s + 1 < num_dog else None
            for y in range(1, height - 1):
                base = y * width
                for x in range(1, width - 1):
                    center = cur[base + x]
                    if -thresh < center < thresh:
                        continue
                    is_max = center > thresh
                    is_min = center < -thresh
                    # 当前层 8 邻域
                    for dy in offsets:
                        for dx in (-1, 0, 1):
                            if dy == 0 and dx == 0:
                                continue
                            v = cur[base + x + dy + dx]
                            if v >= center:
                                is_max = False
                            if v <= center:
                                is_min = False
                            if not is_max and not is_min:
                                break
                        if not is_max and not is_min:
                            break
                    # 相邻尺度层 3x3 邻域
                    if (is_max or is_min) and prev is not None:
                        for dy in offsets:
                            for dx in (-1, 0, 1):
                                v = prev[base + x + dy + dx]
                                if v >= center:
                                    is_max = False
                                if v <= center:
                                    is_min = False
                                if not is_max and not is_min:
                                    break
                            if not is_max and not is_min:
                                break
                    if (is_max or is_min) and nxt is not None:
                        for dy in offsets:
                            for dx in (-1, 0, 1):
                                v = nxt[base + x + dy + dx]
                                if v >= center:
                                    is_max = False
                                if v <= center:
                                    is_min = False
                                if not is_max and not is_min:
                                    break
                            if not is_max and not is_min:
                                break
                    if is_max or is_min:
                        extrema.append((s, y, x, center))
        return extrema

    def blobs(self, image):
        """检测斑点，返回 :class:`Blob` 列表（确定性、无重复）。"""
        flat, height, width = self._validate_image(image)

        # 平坦图（所有像素相等）在任何 DoG 层响应恒为 0，必然无斑点
        first = flat[0]
        if all(v == first for v in flat):
            return []

        dog_flats = self._dog_planes(flat, height, width)
        extrema = self._extrema(dog_flats, height, width)

        # 按响应强度降序做贪心抑制：同一空间位置（8 邻域，切比雪夫距离 <=1）
        # 在相邻尺度上只保留最强响应，确保同一斑点不跨相邻尺度重复检出。
        extrema.sort(key=lambda e: -abs(e[3]))
        kept = []
        for s, y, x, _resp in extrema:
            duplicate = False
            for ks, ky, kx, _ in kept:
                if (abs(s - ks) == 1 and abs(y - ky) <= 1
                        and abs(x - kx) <= 1):
                    duplicate = True
                    break
            if not duplicate:
                kept.append((s, y, x, _resp))

        # 按 (尺度, 行, 列) 排序，保证输出确定
        kept.sort(key=lambda e: (e[0], e[1], e[2]))
        return [Blob(x, y, self._sigmas[s], s) for s, y, x, _ in kept]

    def dedup_ok(self, image):
        """检查检出结果中不存在“同一斑点在相邻尺度重复检出”。

        任意两个处于相邻尺度、且空间上位于同一 8 邻域内的斑点即视为
        重复。返回 ``True`` 表示无重复。
        """
        blobs = self.blobs(image)
        for i in range(len(blobs)):
            bi = blobs[i]
            for j in range(i + 1, len(blobs)):
                bj = blobs[j]
                if (abs(bi.scale - bj.scale) == 1
                        and abs(bi[1] - bj[1]) <= 1
                        and abs(bi[0] - bj[0]) <= 1):
                    return False
        return True
