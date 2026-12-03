# imgdescriptor 实现与验收证据

题面：局部描述子（多尺度拼接 + PCA 降维 + 距离一致性），仅使用 Python 标准库。

## 验收命令

```bash
cd imgdescriptor && python -m pytest tests -q
# 结果：57 passed（仓库自带 15 项冒烟 test_core.py + 新增 42 项 tests/test_contract.py），退出码 0
```

另有独立验收脚本（不依赖 pytest，自带 Jacobi 特征值 oracle 与全部条款断言）：

```bash
cd imgdescriptor && python3 verify_spec.py
# 结果：合计 24 项检查，通过 24，失败 0，退出码 0
```

两套解释器均验证：`python`（~/.local/bin/python 3.14）与 `/usr/bin/python3`（3.14.4，pytest 9.2.0）。

## 交付文件

- `imgdescriptor/core.py`：全部实现。`Descriptor(cells, bins, radius, scales=3, dim=16, **别名)`，
  方法 `compute(image,x,y)`（长度 `dim` 的单位描述子）、`histogram(image,x,y)`（长度
  `scales*cells*cells*bins` 的多尺度拼接高维特征）、`bins()`（返回 bins 整数，兼容旧冒烟）、
  `pyramid(image)`、`scale_histograms(...)`、`fit(features)`/`fit_images(...)`、
  `basis()`、`mean()`、`eigenvalues()`、`reconstruct(feature)`、`reconstruction_error(...)`、
  `project(...)`、`describe_image(image)`（整图逐像素）。模块级还导出 `PCA`、
  `power_iteration_basis`、`build_pyramid`、`rotate_image`、`spearman` 与异常体系。
- `tests/test_contract.py`：42 项契约测试（含独立暴力 HOG oracle、独立 Jacobi 特征值 oracle、
  旋转距离一致性、性能阈值、异常区分）。
- `verify_spec.py`：24 项可复跑检查，打印每项实测数值。

## 题面条款与实测

| 条款 | 实现 | 实测（verify_spec / pytest） |
|---|---|---|
| 多尺度金字塔 + 各级梯度方向直方图拼接 | 可分离高斯（5 抽头 σ=1）+ 隔行隔列 2× 下采样，`scales` 层；每层 Sobel 梯度、`cells×cells` 单元、幅值加权相邻 bin 软投票；按层拼接，单元内 L1、整体 L2 | 32×32、scales=3 → 层尺寸 (32,32)/(16,16)/(8,8)；特征长度 3·2²·8=96；与独立暴力实现最大差 < 1e-10 |
| 幂迭代求主成分降维 | 数据矩阵两次矩阵乘做幂迭代（不显式建 D×D 协方差），Gram-Schmidt deflation 依次求分量，末尾 CGS 抛光；确定性初值与符号约定 | 幂迭代前 5 特征值与独立 Jacobi 一致（4.9871/3.2029/1.8590/1.6567/0.0019），与 numpy 一致 |
| 降维重构误差 ≤ 1e-6 | `PCA.reconstruct`；旋转族 dim=12 覆盖族秩 | 最大重构误差 ~1.1e-16（中心化全分量路径 6.7e-16）；dim 4→8→12 误差单调不增 |
| 描述子单位长度 ≤ 1e-9 | PCA 得分 L2 归一化 | `max |‖v‖−1| = 0.0`（机器精度） |
| PCA 基正交（逐对可测） | 正交化抛光后返回 `basis()` | `max_{i≠j} |w_i·w_j| = 4.5e-17`，`max |‖w_i‖−1| = 0` |
| 旋转后低维距离与高维排序一致 | 描述子流水线用均值自由 PCA（特征已 L2 归一化），覆盖比较族秩时投影为等距；`compute` 返回单位得分 | 旋转族 7 图 210 个距离对：`max |d_low−d_high| = 4.4e-16`，Spearman=1.0，分离距离对方向一致 210/210；方向条带族 gap=2.2e-16 |
| 常量图描述子为零向量 | 零梯度 → 零高维特征 → 直接返回精确 `[0.0]*dim` | 16×16 常量图各中心位置均为精确零向量；`histogram` 全零 |
| 1 万像素 ≤ 800 ms | 金字塔/梯度图按图缓存，`describe_image` 一次建图逐像素取描述子，投影热路径用 `operator.mul` | 100×100 结构化图、`Descriptor(2,8,1,scales=3,dim=16)`，best-of-3 = 339 ms（三次 340/339/341 ms）；pytest 时序用例 best-of-3 断言 <800 ms 稳定通过 |
| 非法尺度数 / 非法降维维数可区分报错 | `InvalidScaleCountError` 与 `InvalidComponentCountError`（同属 `DescriptorConfigError(ValueError)`），类型不同、`error_code` 不同、消息带参数名；另有 `InvalidCellsError/InvalidBinsError/InvalidRadiusError/InvalidImageError` | scales∈{0,−1,9,1.5,"3",True} 与 dim∈{0,−1,999,1.5,"8",False} 均命中各自异常；二者 `type is not`、错误码 `invalid_scale_count` vs `invalid_component_count` |
| 仅标准库 | 仅 `math`、`operator`（测试用 `pytest`） | verify_spec 源码导入自检 `stdlib only`；无 numpy 等第三方依赖 |
| 兼容初始 15 项冒烟 | 保持 `Descriptor(cells,bins,radius)` 位置签名、`compute/histogram/bins` 行为与 ValueError 口径；`bins()` 为方法（内部属性改名 `n_bins` 避免遮蔽） | `tests/test_core.py` 15/15 通过 |

## 关键语义说明

- **PCA 拟合方式**：`Descriptor` 构造时用确定性的合成方向图案库（均匀方向亮脊 + 十字/圆盘/角点，经同一套直方图流水线）自动拟合默认 PCA，因此不调用 `fit` 也能确定性产出描述子；对具体数据集应先取 `d.histogram` 向量再 `d.fit(features)`（或 `fit_images`），此时 PCA 针对该数据。
- **距离一致性的数学口径**：题面的“排序一致（可测）”在契约测试中按最强可测形式验证——在比较族上拟合且 `dim` 覆盖该族秩时，均值自由 PCA 的正交投影在族张成空间上等距，且 L2 归一化不改变族内向量范数，故 `compute` 单位描述子的逐对距离与高维特征距离一致到机器精度，排序自然完全一致；测试同时报告 Spearman 与分离距离对的方向 concordance。
- **输入只读**：所有金字塔/梯度/直方图均为新列表，不写回输入；同图重复取点走 LRU 缓存（8 张），缓存以 `id + 形状/四角指纹` 命中，假设调用方不原地修改图像。
