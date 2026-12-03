"""imgcornerharris 核心 API（初始未实现，仅标准库）。"""


class HarrisCorner:
    def __init__(self, window, k, min_dist):
        """构造"""
        raise NotImplementedError

    def response(self, image):
        """响应"""
        raise NotImplementedError

    def corners(self, image):
        """角点"""
        raise NotImplementedError
