from __future__ import annotations

from collections.abc import Iterable

from morph.backend import GemmCase


BOUNDARY_VALUES = (15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257)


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


def build_cases(ms: Iterable[int], ns: Iterable[int], ks: Iterable[int], dtype: str) -> list[GemmCase]:
    return [GemmCase(m=m, n=n, k=k, dtype=dtype) for m in ms for n in ns for k in ks]
