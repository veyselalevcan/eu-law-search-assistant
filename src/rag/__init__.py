"""Retrieval-augmented question answering over a personal document collection."""


def __getattr__(name: str):  # lazy: importing a submodule must not load the search stack
    if name in ("retrieve", "ask"):
        from . import api

        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["ask", "retrieve"]
