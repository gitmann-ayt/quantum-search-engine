"""The search engine: Grover's algorithm with classical verification.

In a real search the number of matches M is NOT known in advance, so the
optimal iteration count cannot be computed. We use the randomized
exponential search of Boyer, Brassard, Hoyer and Tapp (BBHT, 1998):

    m = 1, lambda = 6/5
    repeat:
        pick j uniformly from {0, ..., ceil(m) - 1}
        run Grover with j iterations, measure the index register -> candidate x
        check x classically; if it matches, return it
        m = min(lambda * m, sqrt(N))
    until the oracle-call budget is used up

Every returned record is verified, so the engine never reports a record that
does not match. When the budget runs out it reports "no match found". If
M >= 1 the expected number of oracle calls is O(sqrt(N / M)), so running out of
budget is strong (not absolute) evidence that M = 0. Grover's algorithm itself
cannot "find" a non-existent record: with M = 0 the oracle is the identity and
the measurement is uniformly random.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .database import Student, StudentDatabase
from .grover import GroverSearchProblem
from .query import Query

BBHT_LAMBDA = 6 / 5
# Oracle-call budget = BUDGET_FACTOR * sqrt(N). BBHT's bound on the expected
# number of iterations is (9/2) sqrt(N/M); we allow twice that for M = 1.
BUDGET_FACTOR = 9.0


@dataclass
class SearchAttempt:
    iterations: int
    measured_index: int
    verified: bool


@dataclass
class SearchOutcome:
    found: bool
    record: Student | None
    attempts: list[SearchAttempt] = field(default_factory=list)
    oracle_queries: int = 0          # Grover iterations = quantum oracle calls
    classical_checks: int = 0        # classical verifications of candidates
    budget: int = 0

    def summary(self) -> str:
        if self.found:
            r = self.record
            return (
                f"Found record #{r.id} {r.name} ({r.department}, GPA {r.gpa:.2f}, age {r.age}, "
                f"{'eligible' if r.eligible else 'not eligible'}) after {self.oracle_queries} oracle "
                f"calls and {self.classical_checks} classical checks."
            )
        return (
            f"No matching record found: {self.oracle_queries} oracle calls and "
            f"{self.classical_checks} classical checks (budget {self.budget}) produced no verified match, "
            f"so with high probability no record satisfies the query."
        )


class QuantumSearchEngine:
    """Search a database with Grover's algorithm.

    Measurement results are drawn from the exact output distribution of the
    simulated circuit for each iteration count (computed once with the Aer
    statevector simulator and cached). Sampling one outcome from that
    distribution is statistically identical to a one-shot run, and much faster
    when BBHT needs many rounds.
    """

    def __init__(self, db: StudentDatabase, query: Query):
        self.problem = GroverSearchProblem(db, query)
        self._distributions: dict[int, np.ndarray] = {}

    @property
    def db(self) -> StudentDatabase:
        return self.problem.db

    @property
    def query(self) -> Query:
        return self.problem.query

    def distribution(self, iterations: int) -> np.ndarray:
        if iterations not in self._distributions:
            from .simulate import exact_run

            probs = exact_run(self.problem, iterations).index_probabilities
            probs = np.clip(probs, 0.0, None)
            self._distributions[iterations] = probs / probs.sum()
        return self._distributions[iterations]

    def measure(self, iterations: int, rng: np.random.Generator) -> int:
        probs = self.distribution(iterations)
        return int(rng.choice(len(probs), p=probs))

    def default_budget(self) -> int:
        return math.ceil(BUDGET_FACTOR * math.sqrt(self.db.size))

    # ------------------------------------------------------------------
    def search(self, rng: np.random.Generator | int | None = None, budget: int | None = None) -> SearchOutcome:
        """BBHT search for an unknown number of matches."""
        rng = np.random.default_rng(rng)
        budget = self.default_budget() if budget is None else budget
        outcome = SearchOutcome(found=False, record=None, budget=budget)
        m = 1.0
        sqrt_n = math.sqrt(self.db.size)
        while outcome.oracle_queries < budget:
            j = int(rng.integers(0, math.ceil(m)))
            x = self.measure(j, rng)
            ok = self.problem.verify(x)
            outcome.oracle_queries += j
            outcome.classical_checks += 1
            outcome.attempts.append(SearchAttempt(j, x, ok))
            if ok:
                outcome.found = True
                outcome.record = self.db[x]
                return outcome
            m = min(BBHT_LAMBDA * m, sqrt_n)
        return outcome

    def search_known_count(
        self, num_matches: int, rng: np.random.Generator | int | None = None, max_rounds: int = 3
    ) -> SearchOutcome:
        """Grover with the optimal iteration count for a KNOWN M (for experiments).
        Repeats up to max_rounds times if verification fails."""
        from .grover import optimal_iterations

        rng = np.random.default_rng(rng)
        k = optimal_iterations(self.db.size, num_matches)
        outcome = SearchOutcome(found=False, record=None, budget=k * max_rounds)
        for _ in range(max_rounds):
            x = self.measure(k, rng)
            ok = self.problem.verify(x)
            outcome.oracle_queries += k
            outcome.classical_checks += 1
            outcome.attempts.append(SearchAttempt(k, x, ok))
            if ok:
                outcome.found = True
                outcome.record = self.db[x]
                break
        return outcome
