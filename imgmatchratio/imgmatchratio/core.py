"""imgmatchratio 核心 API（初始未实现，仅标准库）。"""


class MatchRatio:
    def __init__(self, ratio):
        """构造"""
        raise NotImplementedError

    def match(self, a, b):
        """匹配"""
        raise NotImplementedError

    def cross(self, a, b):
        """互查"""
        raise NotImplementedError
