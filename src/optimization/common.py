"""Shared data structures for route optimization solvers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class OptimizationOutput:
    """Unified solver return object for consistent comparison & visualization."""

    method_name: str
    routes: list[list[int]]
    runtime_sec: float
    metrics: dict[str, Any]
    convergence_history: list[float] = field(default_factory=list)
    notes: str = ""
