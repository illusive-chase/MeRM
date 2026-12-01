"""Lazy imports for optional compiled dependencies."""
from importlib import import_module


class LazyModule:
    def __init__(self, module):
        self.module = module

    def __getattr__(self, name):
        return getattr(import_module(self.module), name)


def exports(namespace, mapping):
    def get(name):
        if name not in mapping:
            raise AttributeError(name)
        module = import_module(mapping[name])
        result = getattr(module, name)
        namespace[name] = result
        return result
    return get
