from __future__ import annotations

import functools
from functools import wraps
from inspect import isfunction, isgenerator
from typing import Any, Callable, List, Optional, TypeVar, Union, overload


def get_wrapped_chains(fn: Callable[..., Any]) -> List[Callable[..., Any]]:
    lst = [fn]
    while hasattr(fn, '__wrapped__'):
        fn = fn.__wrapped__
        lst.append(fn)
    return lst


def check_for_decorated_method(self, fn: Callable[..., Any], wrapper: Callable[..., Any]) -> bool:
    assert not isinstance(self, type)
    class_method = getattr(self.__class__, fn.__name__, None)
    if isinstance(class_method, property):
        return class_method.fget is wrapper
    return isfunction(class_method) and class_method is wrapper


F = TypeVar('F', bound=Callable[..., Any])
P = TypeVar('P')


_CACHED_FUNCTIONS: List[Callable] = []

def cache(maxsize: Optional[int]) -> Callable[[F], F]:
    def lru_cache_decorator(func: Callable) -> Callable:
        wrapped = functools.lru_cache(maxsize=maxsize)(func)
        _CACHED_FUNCTIONS.append(wrapped)
        return wrapped
    return lru_cache_decorator

def cache_clear() -> None:
    for func in _CACHED_FUNCTIONS:
        func.cache_clear()


@overload
def lazy(fn: F, /, *, manually_decide: bool = False) -> F:
    ...


@overload
def lazy(fn: None = None, /, *, manually_decide: bool = False) -> Callable[[F], F]:
    ...


def lazy(fn: Optional[F] = None, /, *, manually_decide: bool = False) -> Union[F, Callable[[F], F]]:
    if fn is None:
        return lambda x: lazy(x, manually_decide=manually_decide)

    name = '__cache_fn__' + fn.__name__

    if manually_decide:

        @wraps(fn)
        def manually_cached_fn(self, *args, **kwargs) -> Any:
            closure: F = fn
            assert check_for_decorated_method(self, closure, manually_cached_fn)
            g = closure(self, *args, **kwargs)
            assert isgenerator(g), f"Function {closure.__name__} must yield twice when manually_decide is set to True"
            condition = next(g)
            old_condition = getattr(self, name)[0] if hasattr(self, name) else None
            if condition == old_condition:
                return getattr(self, name)[1]
            result = next(g)
            setattr(self, name, (condition, result))
            return result

        return manually_cached_fn

    else:

        @wraps(fn)
        def cached_fn(self, *args, **kwargs) -> Any:
            closure: F = fn
            assert check_for_decorated_method(self, closure, cached_fn)
            if hasattr(self, name):
                return getattr(self, name)
            result = closure(self, *args, **kwargs)
            setattr(self, name, result)
            return result

        return cached_fn


def lazy_property(fn: Callable[..., P], /) -> property:
    return property(lazy(fn))
