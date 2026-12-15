from typing import Self

from Foundation import NSObject

class WKContentWorld(NSObject):
    @classmethod
    def pageWorld(cls) -> Self: ...
