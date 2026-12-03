"""imgblobdetect 核心 API（初始未实现，仅标准库）。"""


class BlobDetect:
    def __init__(self, sigmas, thresh):
        """构造"""
        raise NotImplementedError

    def pyramid(self, image):
        """金字塔"""
        raise NotImplementedError

    def blobs(self, image):
        """斑点"""
        raise NotImplementedError
