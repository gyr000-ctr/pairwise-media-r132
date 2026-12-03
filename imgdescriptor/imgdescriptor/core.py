"""imgdescriptor 核心 API（初始未实现，仅标准库）。"""


class Descriptor:
    def __init__(self, cells, bins, radius):
        """构造"""
        raise NotImplementedError

    def compute(self, image, x, y):
        """描述子"""
        raise NotImplementedError

    def histogram(self, image, x, y):
        """直方图"""
        raise NotImplementedError
