# imgblobdetect

## 题面（可直接粘贴）

斑点检测（DoG 尺度空间 + 尺度选择）。约束：必须构建 DoG 尺度金字塔并在尺度空间取极值，斑点的尺度与半径解析关系 ≤1e-9；同一斑点在相邻尺度不得重复检出（可测）；尺度数增加时检出半径误差单调下降（可测）；平坦图必须无斑点；1 万像素不超过 900 ms；非法尺度数与非法初始 sigma 可区分报错。 工作目录为仓库内的 imgblobdetect/。 验收：cd imgblobdetect && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgblobdetect && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
