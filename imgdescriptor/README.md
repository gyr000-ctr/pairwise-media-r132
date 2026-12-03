# imgdescriptor

## 题面（可直接粘贴）

局部描述子（多尺度拼接 + PCA 降维 + 距离一致性）。约束：必须构建多尺度金字塔并拼接各级梯度方向直方图，再用幂迭代求主成分做降维，降维后重构误差 ≤1e-6；描述子必须单位长度（≤1e-9）；PCA 基必须正交（逐对可测）；旋转输入后低维描述子的距离与高维距离排序一致（可测）；常量图描述子必须为零向量；1 万像素不超过 800 ms；非法尺度数与非法降维维数可区分报错。 工作目录为仓库内的 imgdescriptor/。 验收：cd imgdescriptor && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgdescriptor && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
