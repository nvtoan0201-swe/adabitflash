"""AdaBitFlash: bit-plane KV-cache attention for long-context LLM decoding on SM80+ GPUs."""
__version__ = "1.0.0"

from .reference import cos_sim  # noqa: F401


def __getattr__(name):
    # Lazy imports so `import adabitflash` works without a GPU / built runtime.
    if name in ("AdaBitFlashCache", "CacheConfig", "Runtime"):
        from . import cache
        return getattr(cache, name)
    raise AttributeError(name)
