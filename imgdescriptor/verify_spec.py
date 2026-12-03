#!/usr/bin/env python3
"""imgdescriptor 题面约束的独立验收脚本（仅标准库）。

用法：
    cd imgdescriptor && python3 verify_spec.py
    （或 python verify_spec.py；从任意目录运行均可）

逐项检查题面条款并打印实测数值；全部通过退出码 0，否则 1。
注意：本脚本不是 pytest 用例（文件名不以 test_ 开头），``python -m pytest
tests -q`` 不会收集它；它是可直接复跑的独立证据。
"""

import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from imgdescriptor import (  # noqa: E402
    Descriptor,
    PCA,
    spearman,
    rotate_image,
    InvalidScaleCountError,
    InvalidComponentCountError,
    InvalidImageError,
)
from imgdescriptor.core import _cross_image, _corner_image, _ridge_image  # noqa: E402

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    return bool(ok)


def l2(v):
    return math.sqrt(sum(x * x for x in v))


def pair_dists(V):
    return [l2([V[i][k] - V[j][k] for k in range(len(V[i]))])
            for i in range(len(V)) for j in range(i + 1, len(V))]


def jacobi_eigvals(a, sweeps=300, tol=1e-12):
    n = len(a)
    m = [row[:] for row in a]
    for _ in range(sweeps):
        p = q = -1
        best = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if abs(m[i][j]) > best:
                    best, p, q = abs(m[i][j]), i, j
        if p < 0 or best < tol:
            break
        apq, app, aqq = m[p][q], m[p][p], m[q][q]
        tau = (aqq - app) / (2.0 * apq)
        t = 1.0 if tau == 0.0 else math.copysign(
            1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau)), tau)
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


def main():
    print("=" * 78)
    print("imgdescriptor 约束验收（多尺度拼接 + 幂迭代 PCA + 距离一致性）")
    print("=" * 78)

    # 1. 官方冒烟契约 -------------------------------------------------------
    smoke_img = [[0.1, 0.9], [0.9, 0.1]]
    d = Descriptor(2, 8, 1)
    v = d.compute(smoke_img, 0, 0)
    check("官方 API: Descriptor(2,8,1).compute -> list[float]",
          isinstance(v, list) and all(isinstance(t, float) for t in v) and len(v) == d.dim,
          f"dim={d.dim}, D={d.feature_dim}")
    check("官方 API: bins() == 8 (int)", d.bins() == 8 and isinstance(d.bins(), int))
    check("确定性: 同输入两次 compute 完全相等",
          d.compute(smoke_img, 0, 0) == d.compute(smoke_img, 0, 0))
    check("不修改输入", smoke_img == [[0.1, 0.9], [0.9, 0.1]])

    # 2. 单位长度 / 常量零向量 ---------------------------------------------
    unit_err = max(abs(l2(Descriptor(2, 8, 1).compute(im, 0, 0)) - 1.0)
                   for im in (smoke_img, [[0.0, 1.0], [1.0, 0.0]]))
    check("描述子单位长度，误差 <= 1e-9", unit_err <= 1e-9, f"max |norm-1|={unit_err:.2e}")

    const = [[0.5] * 16 for _ in range(16)]
    zd = Descriptor(4, 8, 2, scales=3, dim=12)
    zv = zd.compute(const, 8, 8)
    zh = zd.histogram(const, 8, 8)
    check("常量图描述子为精确零向量（长度 dim）", zv == [0.0] * 12, f"norm={l2(zv):.1e}")
    check("常量图高维直方图为零", all(x == 0.0 for x in zh))

    # 3. 多尺度金字塔 + 拼接长度 --------------------------------------------
    img32 = [[float((r * 7 + c * 3) % 11) / 10.0 for c in range(32)] for r in range(32)]
    d3 = Descriptor(2, 8, 2, scales=3, dim=8)
    pyr = d3.pyramid(img32)
    sizes = [(len(lv), len(lv[0])) for lv in pyr]
    check("构建 3 层高斯金字塔且尺寸递减",
          len(pyr) == 3 and sizes == [(32, 32), (16, 16), (8, 8)], str(sizes))
    h = d3.histogram(_ridge_image(40, 20, 20, 0.9, 1.3), 20, 20)
    check("拼接各级直方图长度 = scales*cells^2*bins = 96",
          len(h) == 3 * 2 * 2 * 8, f"len={len(h)}")
    parts = d3.scale_histograms(_ridge_image(40, 20, 20, 0.9, 1.3), 20, 20)
    check("scale_histograms 返回每级 vectors", len(parts) == 3 and all(len(p) == 32 for p in parts))

    # 4. 异常可区分 ---------------------------------------------------------
    def raises(exc, fn):
        try:
            fn()
        except exc:
            return True
        except Exception as e:  # noqa: BLE001
            return f"raised {type(e).__name__} instead"
        return False

    s0 = raises(InvalidScaleCountError, lambda: Descriptor(2, 8, 1, scales=0))
    d0 = raises(InvalidComponentCountError, lambda: Descriptor(2, 8, 1, dim=0))
    check("非法尺度数 -> InvalidScaleCountError(ValueError)", s0 is True, str(s0))
    check("非法降维维数 -> InvalidComponentCountError(ValueError)", d0 is True, str(d0))
    e1, e2 = None, None
    try:
        Descriptor(2, 8, 1, scales=9)
    except InvalidScaleCountError as ex:
        e1 = ex
    try:
        Descriptor(2, 8, 1, dim=999)
    except InvalidComponentCountError as ex:
        e2 = ex
    check("两类配置错误类型/错误码/消息可区分",
          e1 is not None and e2 is not None and type(e1) is not type(e2)
          and e1.error_code != e2.error_code and isinstance(e1, ValueError)
          and isinstance(e2, ValueError),
          f"{e1.error_code} vs {e2.error_code}")
    check("空图/NaN  -> InvalidImageError",
          raises(InvalidImageError, lambda: d.compute([], 0, 0)) is True
          and raises(InvalidImageError, lambda: d.compute([[float('nan')]], 0, 0)) is True)
    check("旧冒烟口径: cells=0 / bins=0 抛 ValueError",
          raises(ValueError, lambda: Descriptor(0, 8, 1)) is True
          and raises(ValueError, lambda: Descriptor(2, 0, 1)) is True)

    # 5. PCA 基正交（逐对可测）+ 幂迭代 vs Jacobi --------------------------
    basis = d.basis()
    worst_dot = max(
        abs(sum(a * b for a, b in zip(basis[i], basis[j])))
        for i in range(len(basis)) for j in range(i + 1, len(basis)))
    worst_norm = max(abs(l2(w) - 1.0) for w in basis)
    check("PCA 基逐对正交（max |wi·wj| <= 1e-10）", worst_dot < 1e-10,
          f"max dot={worst_dot:.2e}, max |norm-1|={worst_norm:.2e}")

    n, dim = 6, 8
    data = [[math.sin((i + 1) * (j + 2) * 0.7) * (j + 1) * 0.37
             + math.cos(i * 3.1 + j) * 0.05 for j in range(dim)] for i in range(n)]
    pca = PCA(dim, center=True).fit(data)
    mean = [sum(r[j] for r in data) / n for j in range(dim)]
    xc = [[r[j] - mean[j] for j in range(dim)] for r in data]
    cov = [[sum(xc[i][a] * xc[i][b] for i in range(n)) / (n - 1)
            for b in range(dim)] for a in range(dim)]
    jac = jacobi_eigvals(cov)
    pg = sorted(pca.eigenvalues, reverse=True)
    eig_ok = all(abs(g - j) <= 1e-6 * max(1.0, abs(j)) for g, j in zip(pg[:5], jac[:5]))
    check("幂迭代特征值与独立 Jacobi oracle 一致（前 5 个）", eig_ok,
          f"power={[round(x,4) for x in pg[:5]]} jacobi={[round(x,4) for x in jac[:5]]}")
    pca_recon = max(pca.reconstruction_error(r) for r in data)
    check("中心化全分量 PCA 重构训练数据 <= 1e-6", pca_recon <= 1e-6, f"max err={pca_recon:.2e}")

    # 6. 旋转距离排序一致性（端到端 compute 单位描述子） ---------------------
    base = [[max(a, b) for a, b in zip(r1, r2)]
            for r1, r2 in zip(_cross_image(64, 32, 32, width=1.8),
                              _corner_image(64, 32, 32))]
    angles = [0, 15, 30, 45, 60, 75, 90]
    imgs = [rotate_image(base, a) for a in angles]
    dr = Descriptor(cells=2, bins=8, radius=4, scales=3, dim=12)
    hs = [dr.histogram(im, 32, 32) for im in imgs]
    dr.fit(hs)
    zs = [dr.compute(im, 32, 32) for im in imgs]
    d_hi, d_lo = pair_dists(hs), pair_dists(zs)
    gap = max(abs(a - b) for a, b in zip(d_hi, d_lo))
    rho = spearman([round(x, 5) for x in d_hi], [round(x, 5) for x in d_lo])
    concord = sum(1 for i in range(len(d_hi)) for j in range(i + 1, len(d_hi))
                 if abs(d_hi[i] - d_hi[j]) > 1e-4
                 and (d_hi[i] - d_hi[j]) * (d_lo[i] - d_lo[j]) > 0)
    total_sep = sum(1 for i in range(len(d_hi)) for j in range(i + 1, len(d_hi))
                    if abs(d_hi[i] - d_hi[j]) > 1e-4)
    check("旋转族：低维单位描述子逐对距离与高维距离一致（gap <= 1e-8）",
          gap <= 1e-8, f"max |d_low-d_high|={gap:.2e}")
    check("旋转族：距离排序一致（Spearman >= 0.999，分离对方向全一致）",
          rho >= 0.999 and concord == total_sep,
          f"spearman={rho:.6f}, concordant={concord}/{total_sep}")
    check("旋转族：低维描述子仍单位长度", all(abs(l2(z) - 1.0) <= 1e-9 for z in zs))

    # 另一组：解析方向条带 + 更高 bin 数，验证非拟合捷径
    bars = [_ridge_image(64, 32, 32, math.radians(a), width=1.6)
            for a in range(0, 81, 10)]
    db = Descriptor(cells=2, bins=16, radius=5, scales=3, dim=16)
    hb = [db.histogram(im, 32, 32) for im in bars]
    db.fit(hb)
    zb = [db.compute(im, 32, 32) for im in bars]
    gh = max(abs(a - b) for a, b in zip(pair_dists(hb), pair_dists(zb)))
    check("方向条带族：低/高维距离同样一致（gap <= 1e-8）", gh <= 1e-8, f"gap={gh:.2e}")

    # 7. 性能：1 万像素 <= 800 ms ------------------------------------------
    big = [[0.5 + 0.25 * math.sin(c / 3.0) + 0.20 * math.cos(r / 4.0)
            + 0.10 * math.sin((r + c) / 7.0)
            + 0.03 * math.sin(r * 12.9898 + c * 78.233)
            for c in range(100)] for r in range(100)]
    dt = Descriptor(2, 8, 1, scales=3, dim=16)  # 仓库冒烟同款参数
    dt.describe_image(big)  # 预热
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        out = dt.describe_image(big)
        times.append((time.perf_counter() - t0) * 1000.0)
    best = min(times)
    check("100x100=1万像素 dense 描述 <= 800 ms（best-of-3）",
          len(out) == 10000 and best <= 800.0,
          f"times={[f'{t:.0f}ms' for t in times]}, best={best:.0f}ms")

    # 8. 标准库依赖自检：模块源码不得 import 第三方包 ------------------------
    src_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "imgdescriptor", "core.py")
    src = open(src_path, encoding="utf-8").read()
    third_party = [ln.strip() for ln in src.splitlines()
                   if ln.startswith(("import ", "from "))
                   and not ln.split()[1].split(".")[0] in
                   {"math", "os", "sys", "time", "operator", "__future__"}]
    check("实现仅使用 Python 标准库", not third_party, f"imports={third_party or 'stdlib only'}")

    print("=" * 78)
    failed = [name for name, ok, _ in CHECKS if not ok]
    print(f"合计 {len(CHECKS)} 项检查，通过 {len(CHECKS) - len(failed)}，失败 {len(failed)}")
    if failed:
        print("失败项：")
        for name in failed:
            print("  -", name)
        return 1
    print("全部约束验收通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
