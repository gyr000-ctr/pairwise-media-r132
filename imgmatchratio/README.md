# imgmatchratio

## 题面（可直接粘贴）

特征匹配（最近邻 + 比值检验 + 互查）。约束：必须做最近邻与次近邻的比值检验并做双向互查，匹配对与暴力全比较一致（≤1e-12）；比值阈值增大时匹配数单调不减（可测）；互查后匹配必须对称且唯一（逐对可测）；无匹配时必须返回空列表；1 万描述子不超过 700 ms；非法比值阈值与非法描述子长度可区分报错。 工作目录为仓库内的 imgmatchratio/。 验收：cd imgmatchratio && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgmatchratio && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
