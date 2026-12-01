"""Deep-copied dataclass defaults (`Config()@DF`)."""
from copy import deepcopy
from dataclasses import field


class _DefaultField:
    def __rmatmul__(self, value):
        template = deepcopy(value)
        return field(default_factory=lambda: deepcopy(template))


DF = _DefaultField()
