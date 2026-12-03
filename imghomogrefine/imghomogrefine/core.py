"""imghomogrefine 核心 API（初始未实现，仅标准库）。"""


class HomogRefine:
    def __init__(self, thresh, iters):
        """构造"""
        raise NotImplementedError

    def fit(self, src, dst):
        """拟合"""
        raise NotImplementedError

    def inliers(self):
        """内点"""
        raise NotImplementedError
