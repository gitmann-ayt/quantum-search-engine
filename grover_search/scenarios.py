"""Fixed test and demo queries with a known number of matches.

`expected` lists the matching record ids in the saved databases
(data/students_16.csv and data/students_32.csv, seed 420). The test suite checks
these, so if the database is ever regenerated differently the tests will say so.
"""

from __future__ import annotations

from dataclasses import dataclass

from .query import Query


@dataclass(frozen=True)
class Scenario:
    name: str
    size: int
    query: Query
    expected: tuple[int, ...]

    @property
    def num_matches(self) -> int:
        return len(self.expected)


SCENARIOS: tuple[Scenario, ...] = (
    # ---- N = 32 ---------------------------------------------------------
    Scenario("zero matches", 32, Query("CS", 3.5, None, 22, True), ()),
    Scenario("one match", 32, Query("CS", 3.0, None, 22, True), (21,)),
    Scenario("two matches (5 criteria)", 32, Query("Math", 3.0, 20, 24, True), (1, 30)),
    Scenario("four matches", 32, Query("EE", 2.5, None, 22, True), (12, 19, 22, 29)),
    Scenario("eight matches", 32, Query(None, 2.5, None, 20, True), (6, 7, 13, 16, 17, 21, 24, 29)),
    # ---- N = 16 ---------------------------------------------------------
    Scenario("zero matches", 16, Query("CS", 3.0, None, 22, True), ()),
    Scenario("one match", 16, Query("CS", 2.5, None, 21, True), (5,)),
    Scenario("two matches", 16, Query("CS", 3.0, None, 24, True), (3, 11)),
    Scenario("four matches", 16, Query("CS", 2.5, None, None, True), (3, 5, 9, 11)),
)


def scenario(size: int, num_matches: int) -> Scenario:
    for s in SCENARIOS:
        if s.size == size and s.num_matches == num_matches:
            return s
    raise KeyError(f"no scenario with N={size}, M={num_matches}")
