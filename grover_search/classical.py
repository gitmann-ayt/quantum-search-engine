"""Classical baseline: scan the records one by one, each look is one query to f."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .database import StudentDatabase
from .query import Query


@dataclass
class ClassicalResult:
    record_index: int | None
    queries: int


def linear_scan(db: StudentDatabase, query: Query, order=None) -> ClassicalResult:
    """Check records in `order` (default 0..N-1) until one matches."""
    order = range(db.size) if order is None else order
    queries = 0
    for i in order:
        queries += 1
        if query.matches(db[int(i)]):
            return ClassicalResult(int(i), queries)
    return ClassicalResult(None, queries)


def random_order_scan(db: StudentDatabase, query: Query, rng: np.random.Generator) -> ClassicalResult:
    return linear_scan(db, query, rng.permutation(db.size))


def average_random_scan_queries(db: StudentDatabase, query: Query, trials: int = 2000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    return float(np.mean([random_order_scan(db, query, rng).queries for _ in range(trials)]))
