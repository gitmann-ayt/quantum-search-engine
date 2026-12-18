"""Search queries: up to five simultaneous criteria combined with AND.

    f(x) = 1  if record x satisfies every active criterion
    f(x) = 0  otherwise

The classical method `Query.matches` is the ground truth that the quantum
oracle is tested against.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from .database import (
    AGE_MAX,
    AGE_MIN,
    DEPARTMENTS,
    GPA_BANDS,
    GPA_THRESHOLDS,
    Student,
    StudentDatabase,
)


@dataclass(frozen=True)
class Query:
    department: str | None = None   # department == value
    min_gpa: float | None = None    # gpa >= value   (2.5, 3.0 or 3.5)
    min_age: int | None = None      # age >= value
    max_age: int | None = None      # age <= value
    eligible: bool | None = None    # eligible == value

    def __post_init__(self):
        if self.department is not None and self.department not in DEPARTMENTS:
            raise ValueError(f"department must be one of {DEPARTMENTS}, got {self.department!r}")
        if self.min_gpa is not None and float(self.min_gpa) not in GPA_THRESHOLDS:
            raise ValueError(f"min_gpa must be one of {GPA_THRESHOLDS}, got {self.min_gpa!r}")
        for name in ("min_age", "max_age"):
            value = getattr(self, name)
            if value is not None and not (AGE_MIN <= int(value) <= AGE_MAX):
                raise ValueError(f"{name} must be in {AGE_MIN}..{AGE_MAX}, got {value!r}")
        if not self.active_criteria():
            raise ValueError("a query needs at least one criterion")

    # ------------------------------------------------------------------
    def active_criteria(self) -> list[str]:
        return [
            name
            for name in ("department", "min_gpa", "min_age", "max_age", "eligible")
            if getattr(self, name) is not None
        ]

    @property
    def num_criteria(self) -> int:
        return len(self.active_criteria())

    def required_fields(self) -> list[str]:
        """Database attributes the oracle has to load for this query."""
        fields = []
        if self.department is not None:
            fields.append("department")
        if self.min_gpa is not None:
            fields.append("gpa_band")
        if self.min_age is not None or self.max_age is not None:
            fields.append("age")
        if self.eligible is not None:
            fields.append("eligible")
        return fields

    def min_gpa_band(self) -> int | None:
        if self.min_gpa is None:
            return None
        return GPA_BANDS.index(float(self.min_gpa))

    # ------------------------------------------------------------------
    def matches(self, s: Student) -> bool:
        """Classical predicate f(x)."""
        if self.department is not None and s.department != self.department:
            return False
        if self.min_gpa is not None and not s.gpa >= self.min_gpa:
            return False
        if self.min_age is not None and not s.age >= self.min_age:
            return False
        if self.max_age is not None and not s.age <= self.max_age:
            return False
        if self.eligible is not None and s.eligible != self.eligible:
            return False
        return True

    def matching_indices(self, db: StudentDatabase) -> list[int]:
        return [s.id for s in db if self.matches(s)]

    def describe(self) -> str:
        parts = []
        if self.department is not None:
            parts.append(f"department = {self.department}")
        if self.min_gpa is not None:
            parts.append(f"GPA >= {self.min_gpa:.1f}")
        if self.min_age is not None:
            parts.append(f"age >= {self.min_age}")
        if self.max_age is not None:
            parts.append(f"age <= {self.max_age}")
        if self.eligible is not None:
            parts.append("eligible" if self.eligible else "not eligible")
        return " AND ".join(parts)


def all_queries(min_criteria: int = 1):
    """Every possible query, in a fixed deterministic order."""
    departments = [None, *DEPARTMENTS]
    gpas = [None, *GPA_THRESHOLDS]
    ages = [None, *range(AGE_MIN, AGE_MAX + 1)]
    eligibles = [None, True, False]
    for d, g, lo, hi, e in product(departments, gpas, ages, ages, eligibles):
        if lo is not None and hi is not None and lo > hi:
            continue
        if sum(v is not None for v in (d, g, lo, hi, e)) < max(1, min_criteria):
            continue
        yield Query(d, g, lo, hi, e)


def find_query(db: StudentDatabase, num_matches: int, min_criteria: int = 3) -> Query | None:
    """First query (in the fixed order of `all_queries`) that has exactly
    `num_matches` matching records. Used to set up experiments."""
    for q in all_queries(min_criteria):
        if len(q.matching_indices(db)) == num_matches:
            return q
    return None
