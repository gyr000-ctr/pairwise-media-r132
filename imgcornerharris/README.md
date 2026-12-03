# imgcornerharris

## 题面（可直接粘贴）

Harris 角点（结构张量 + 非极大抑制 + 亚像素）。约束：必须由结构张量特征值算响应并做非极大抑制，响应与逐像素解析式 ≤1e-9；角点间距必须 ≥最小间距（逐对可测）；亚像素精化后位置与真值差 ≤0.5 像素（可测）；平坦图必须无角点（可测）；1 万像素不超过 700 ms；非法窗口与非法阈值可区分报错。 工作目录为仓库内的 imgcornerharris/。 验收：cd imgcornerharris && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgcornerharris && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
