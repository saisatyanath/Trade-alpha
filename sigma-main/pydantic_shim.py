"""
pydantic_shim.py — fallback when pydantic is not installed.
Provides BaseModel, Field, field_validator as thin dataclass wrappers.
Install pydantic for full validation: pip install pydantic>=2.0
"""
try:
    from pydantic import BaseModel, Field, field_validator
    PYDANTIC_AVAILABLE = True
except ImportError:
    import dataclasses
    from typing import Any, Callable, Optional, get_type_hints

    PYDANTIC_AVAILABLE = False

    def Field(default=None, **kwargs):
        if callable(default):
            return dataclasses.field(default_factory=default)
        if default is None and kwargs.get("default_factory"):
            return dataclasses.field(default_factory=kwargs["default_factory"])
        return dataclasses.field(default=default)

    def field_validator(*fields, **kwargs):
        """No-op decorator — validation skipped without pydantic."""
        def decorator(fn):
            return fn
        return decorator

    class _ModelMeta(type):
        def __new__(mcs, name, bases, namespace):
            # Collect annotations
            annotations = namespace.get("__annotations__", {})
            # Build dataclass fields
            for base in bases:
                if hasattr(base, "__annotations__"):
                    merged = dict(base.__annotations__)
                    merged.update(annotations)
                    annotations = merged
            namespace["__annotations__"] = annotations
            cls = super().__new__(mcs, name, bases, namespace)
            cls = dataclasses.dataclass(cls, eq=False)
            return cls

    class BaseModel(metaclass=_ModelMeta):
        def __init_subclass__(cls, **kwargs):
            super().__init_subclass__(**kwargs)

        def dict(self):
            return dataclasses.asdict(self)

        def model_dump(self):
            return dataclasses.asdict(self)

        @classmethod
        def model_validate(cls, data: dict):
            return cls(**data)
