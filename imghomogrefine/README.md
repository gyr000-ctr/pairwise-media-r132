# imghomogrefine

## 题面（可直接粘贴）

单应细化（RANSAC + 重投影最小二乘）。约束：必须用 RANSAC 剔除外点并对内点做重投影最小二乘细化，内点集合与逐样本暴力判定一致（≤1e-12）；细化后重投影误差必须小于初始值（可测）；外点比例超过阈值时必须报错并给出比例；单应必须可逆且往返 ≤1e-6；1 万点不超过 900 ms；非法阈值与非法样本数可区分报错。 工作目录为仓库内的 imghomogrefine/。 验收：cd imghomogrefine && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imghomogrefine && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
