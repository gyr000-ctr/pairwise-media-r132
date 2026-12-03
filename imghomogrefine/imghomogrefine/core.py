"""imghomogrefine 核心实现：RANSAC 单应估计 + 重投影最小二乘细化（仅标准库）。"""

import math
import random

__all__ = ["HomogRefine"]


def _solve(a, b):
    """部分主元高斯消元解 a x = b；奇异（或近奇异）时返回 None。"""
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = c
        pv = abs(m[c][c])
        for r in range(c + 1, n):
            v = abs(m[r][c])
            if v > pv:
                pv = v
                p = r
        if pv < 1e-13:
            return None
        if p != c:
            m[c], m[p] = m[p], m[c]
        mc = m[c]
        d = mc[c]
        for r in range(c + 1, n):
            mr = m[r]
            f = mr[c] / d
            if f:
                for k in range(c, n + 1):
                    mr[k] -= f * mc[k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        mi = m[i]
        s = mi[n]
        for j in range(i + 1, n):
            s -= mi[j] * x[j]
        x[i] = s / mi[i]
    return x


def _dlt4(pts):
    """4 点精确 DLT（h9=1 参数化），返回 9 元单应或 None。"""
    a = []
    b = []
    for (x, y), (u, v) in pts:
        a.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        b.append(u)
        a.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        b.append(v)
    h = _solve(a, b)
    if h is None:
        return None
    return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0]


def _dlt_ls(pts):
    """多点代数最小二乘（法方程，h9=1 参数化），返回 9 元单应或 None。"""
    ata = [[0.0] * 8 for _ in range(8)]
    atb = [0.0] * 8
    for (x, y), (u, v) in pts:
        rows = ((x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y), u,
                (0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y), v)
        for k in (0, 2):
            row = rows[k]
            bi = rows[k + 1]
            for i in range(8):
                ri = row[i]
                if ri:
                    atb[i] += ri * bi
                    ai = ata[i]
                    for j in range(i, 8):
                        ai[j] += ri * row[j]
    for i in range(8):
        for j in range(i):
            ata[i][j] = ata[j][i]
    h = _solve(ata, atb)
    if h is None:
        return None
    return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0]


def _normalize(h):
    """归一化使 h[8] == 1；无法归一化返回 None。"""
    h8 = h[8]
    if not h8 or not math.isfinite(h8):
        return None
    if h8 == 1.0:
        return list(h)
    return [v / h8 for v in h]


def _sse(h, pts):
    """重投影平方误差和（h 已归一化）。"""
    h0, h1, h2, h3, h4, h5, h6, h7 = h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]
    s = 0.0
    for (x, y), (u, v) in pts:
        d = h6 * x + h7 * y + 1.0
        du = (h0 * x + h1 * y + h2) / d - u
        dv = (h3 * x + h4 * y + h5) / d - v
        s += du * du + dv * dv
    return s


def _refine(h, pts, max_iter=25):
    """对内点做重投影最小二乘（Levenberg-Marquardt）细化。

    只接受使误差下降的步骤，返回 (h, sse)，保证 sse 不超过初值。
    """
    h = list(h)
    cur = _sse(h, pts)
    lam = 1e-8
    for _ in range(max_iter):
        h0, h1, h2, h3, h4, h5, h6, h7 = h[:8]
        jtj = [[0.0] * 8 for _ in range(8)]
        jtr = [0.0] * 8
        for (x, y), (u, v) in pts:
            d = h6 * x + h7 * y + 1.0
            pu = (h0 * x + h1 * y + h2) / d
            pv = (h3 * x + h4 * y + h5) / d
            ru = pu - u
            rv = pv - v
            xd = x / d
            yd = y / d
            idd = 1.0 / d
            row_u = (xd, yd, idd, 0.0, 0.0, 0.0, -pu * xd, -pu * yd)
            row_v = (0.0, 0.0, 0.0, xd, yd, idd, -pv * xd, -pv * yd)
            for row, r in ((row_u, ru), (row_v, rv)):
                for i in range(8):
                    ri = row[i]
                    if ri:
                        jtr[i] += ri * r
                        ji = jtj[i]
                        for j in range(i, 8):
                            ji[j] += ri * row[j]
        for i in range(8):
            for j in range(i):
                jtj[i][j] = jtj[j][i]
        improved = False
        for _ in range(8):
            aug = [row[:] for row in jtj]
            for i in range(8):
                aug[i][i] += lam if lam > 0 else 1e-12
            delta = _solve(aug, [-g for g in jtr])
            if delta is None:
                lam = lam * 10.0 if lam else 1e-10
                continue
            hn = [h[i] + delta[i] for i in range(8)] + [1.0]
            cnew = _sse(hn, pts)
            if cnew < cur:
                if cur - cnew <= 1e-14 * max(1.0, cur):
                    return hn, cnew
                h = hn
                cur = cnew
                lam = max(lam * 0.3, 1e-12)
                improved = True
                break
            lam *= 10.0
            if lam > 1e12:
                return h, cur
        if not improved:
            break
    return h, cur


def _inv3(h):
    """3x3 求逆（h 为 9 元行主序）；奇异返回 None。"""
    a, b, c, d, e, f, g, k, l = h
    A = e * l - f * k
    B = c * k - b * l
    C = b * f - c * e
    det = a * A + d * B + g * C
    if det == 0.0 or not math.isfinite(det):
        return None
    D = f * g - d * l
    E = a * l - c * g
    F = c * d - a * f
    G = d * k - e * g
    K = b * g - a * k
    L = a * e - b * d
    return [A / det, B / det, C / det,
            D / det, E / det, F / det,
            G / det, K / det, L / det]


class HomogRefine:
    """RANSAC 单应估计 + 内点重投影最小二乘细化。

    thresh: 内点重投影误差阈值（正的有限数）。
    iters:  RANSAC 最大迭代数（正整数）。
    max_outlier_ratio: 允许的最大外点比例，超过即报错并给出比例。
    """

    def __init__(self, thresh, iters, max_outlier_ratio=0.5):
        if (isinstance(thresh, bool) or not isinstance(thresh, (int, float))
                or not math.isfinite(thresh) or thresh <= 0.0):
            raise ValueError(
                "thresh 必须为正的有限数（内点重投影误差阈值），得到 %r" % (thresh,))
        if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
            raise ValueError(
                "iters 必须为正整数（RANSAC 迭代次数），得到 %r" % (iters,))
        if (isinstance(max_outlier_ratio, bool)
                or not isinstance(max_outlier_ratio, (int, float))
                or not 0.0 <= max_outlier_ratio < 1.0):
            raise ValueError(
                "max_outlier_ratio 必须在 [0, 1) 内，得到 %r" % (max_outlier_ratio,))
        self.thresh = float(thresh)
        self.iters = iters
        self.max_outlier_ratio = float(max_outlier_ratio)
        self._h = None
        self._inliers = []
        self._error = 0.0
        self._initial_error = 0.0
        self._outlier_ratio = 0.0

    @staticmethod
    def _validate(src, dst):
        src = list(src)
        dst = list(dst)
        if len(src) != len(dst):
            raise ValueError(
                "src 与 dst 样本数不一致：%d != %d" % (len(src), len(dst)))
        if len(src) < 4:
            raise ValueError(
                "样本数不足：估计单应至少需要 4 对点，得到 %d" % len(src))
        pts = []
        for p, q in zip(src, dst):
            try:
                x, y = p
                u, v = q
            except (TypeError, ValueError):
                raise ValueError("每个样本必须是 (x, y) 形式的二元组")
            vals = (x, y, u, v)
            for val in vals:
                if (isinstance(val, bool) or not isinstance(val, (int, float))
                        or not math.isfinite(val)):
                    raise ValueError("坐标必须为有限数值，得到 %r" % (val,))
            pts.append(((float(x), float(y)), (float(u), float(v))))
        return pts

    def fit(self, src, dst):
        """RANSAC 剔除外点 + 内点重投影最小二乘细化，返回 3x3 单应（list）。"""
        pts = self._validate(src, dst)
        n = len(pts)
        xs = [p[0][0] for p in pts]
        ys = [p[0][1] for p in pts]
        us = [p[1][0] for p in pts]
        vs = [p[1][1] for p in pts]
        thresh = self.thresh
        thresh2 = thresh * thresh
        rng = random.Random(0)
        order = list(range(n))

        best_h = None
        best_inl = None
        iters = self.iters
        i = 0
        while i < iters:
            i += 1
            idx = rng.sample(order, 4)
            h = _dlt4([pts[k] for k in idx])
            if h is None:
                continue
            h0, h1, h2, h3, h4, h5, h6, h7, h8 = h
            inl = []
            ap = inl.append
            for k in range(n):
                x = xs[k]
                y = ys[k]
                d = h6 * x + h7 * y + h8
                if d == 0.0:
                    continue
                du = (h0 * x + h1 * y + h2) / d - us[k]
                dv = (h3 * x + h4 * y + h5) / d - vs[k]
                if du * du + dv * dv <= thresh2:
                    ap(k)
            if best_inl is None or len(inl) > len(best_inl):
                best_inl = inl
                best_h = h
                nin = len(inl)
                if nin == n:
                    break
                # 自适应迭代次数：p=0.99 至少采到一次全内点样本
                w = nin / n
                den = 1.0 - w * w * w * w
                if den > 1e-12:
                    need = math.log(0.01) / math.log(den)
                    if need < iters:
                        iters = max(i, int(need) + 1)

        if best_inl is None or len(best_inl) < 4:
            raise ValueError(
                "无法估计单应：RANSAC 内点不足（%d/4）"
                % (0 if best_inl is None else len(best_inl),))

        def classify(h):
            """用单应 h 逐样本暴力判定内点（与最终内点集合口径一致）。"""
            g0, g1, g2, g3, g4, g5, g6, g7, g8 = h
            res = []
            ap = res.append
            for k in range(n):
                x = xs[k]
                y = ys[k]
                d = g6 * x + g7 * y + g8
                if d == 0.0:
                    continue
                du = (g0 * x + g1 * y + g2) / d - us[k]
                dv = (g3 * x + g4 * y + g5) / d - vs[k]
                if math.sqrt(du * du + dv * dv) <= thresh:
                    ap(k)
            return res

        # 内点代数最小二乘重拟合，作为细化的初值
        inl_pts = [pts[k] for k in best_inl]
        h0 = _dlt_ls(inl_pts) or best_h
        h0 = _normalize(h0) or _normalize(best_h)
        if h0 is None:
            raise ValueError("无法估计单应：归一化失败（h33 为 0）")

        # LO-RANSAC 风格：重投影最小二乘细化 + 重新判定内点，迭代至内点集稳定
        h = h0
        inl = best_inl
        for _ in range(6):
            pts_inl = [pts[k] for k in inl]
            hn, en = _refine(h, pts_inl)
            # 同一内点集上从初值 h0 再细化，保证不劣于初始单应
            ha, ea = _refine(h0, pts_inl)
            if ea < en:
                hn = ha
            new_inl = classify(hn)
            h = hn
            if len(new_inl) < 4 or new_inl == inl:
                break
            inl = new_inl

        # 用细化后的单应逐样本暴力判定最终内点集合
        inl = classify(h)
        if len(inl) < 4:
            raise ValueError(
                "无法估计单应：细化后内点不足（%d/4）" % len(inl))

        ratio = 1.0 - len(inl) / n
        if ratio > self.max_outlier_ratio:
            raise ValueError(
                "外点比例 %.6f 超过允许阈值 %.6f（内点 %d/%d）"
                % (ratio, self.max_outlier_ratio, len(inl), n))

        if _inv3(h) is None:
            raise ValueError("估计出的单应不可逆（奇异矩阵）")

        inl_pts = [pts[k] for k in inl]
        self._h = h
        self._inliers = inl
        self._initial_error = math.sqrt(_sse(h0, inl_pts) / len(inl))
        self._error = math.sqrt(_sse(h, inl_pts) / len(inl))
        self._outlier_ratio = ratio
        return self._matrix()

    def _matrix(self):
        h = self._h
        return [h[0:3], h[3:6], h[6:9]]

    def inliers(self):
        """最终内点索引列表（未拟合时为空列表）。"""
        return list(self._inliers)

    def error(self):
        """细化后内点的 RMS 重投影误差（未拟合时为 0.0）。"""
        return float(self._error)

    def initial_error(self):
        """细化前（RANSAC + 代数最小二乘）内点的 RMS 重投影误差。"""
        return float(self._initial_error)

    def outlier_ratio(self):
        """外点比例（未拟合时为 0.0）。"""
        return float(self._outlier_ratio)

    def roundtrip(self):
        """H 与其逆的往返误差 max|H·H⁻¹ − I|（未拟合时为 0.0）。"""
        if self._h is None:
            return 0.0
        inv = _inv3(self._h)
        if inv is None:
            raise ValueError("单应不可逆（奇异矩阵）")
        h = self._h
        worst = 0.0
        for r in range(3):
            for c in range(3):
                s = (h[r * 3] * inv[c] + h[r * 3 + 1] * inv[3 + c]
                     + h[r * 3 + 2] * inv[6 + c])
                d = abs(s - (1.0 if r == c else 0.0))
                if d > worst:
                    worst = d
        return float(worst)
