from __future__ import annotations

from collections.abc import Iterable

from morph.backend import GemmCase, MemoryCase


BOUNDARY_VALUES = (15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257)
MEMORY_BANDWIDTH_VALUES_MB = (1, 4, 16, 64, 256)


def parse_int_list(value: str) -> list[int]:
    items: list[int] = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        items.append(int(token))
    if not items:
        raise ValueError("Expected at least one integer")
    if any(item <= 0 for item in items):
        raise ValueError("Matrix dimensions must be positive")
    return items


def parse_size_mb_list(value: str) -> list[int]:
    items = parse_int_list(value)
    if any(item <= 0 for item in items):
        raise ValueError("Memory sizes must be positive")
    return items


def preset_values(name: str) -> tuple[list[int], list[int], list[int]]:
    normalized = name.lower()
    if normalized == "boundary":
        return list(BOUNDARY_VALUES), [256], [256]
    if normalized == "square":
        values = [16, 32, 64, 128, 256, 512, 1024]
        return values, values, values
    if normalized == "skinny":
        return [1, 2, 4, 8, 16, 32, 64], [256, 512, 1024], [256]
    raise ValueError(f"Unknown preset: {name}")


def memory_preset_values(name: str) -> list[int]:
    normalized = name.lower()
    if normalized == "bandwidth":
        return list(MEMORY_BANDWIDTH_VALUES_MB)
    raise ValueError(f"Unknown memory preset: {name}")


def build_cases(ms: Iterable[int], ns: Iterable[int], ks: Iterable[int], dtype: str) -> list[GemmCase]:
    return [GemmCase(m=m, n=n, k=k, dtype=dtype) for m in ms for n in ns for k in ks]


def build_memory_cases(sizes_mb: Iterable[int], dtype: str, access: str = "copy") -> list[MemoryCase]:
    return [MemoryCase(size_mb=size_mb, dtype=dtype, access=access) for size_mb in sizes_mb]
