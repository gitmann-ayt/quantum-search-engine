"""Grover's algorithm assembled from the explicit oracle and diffusion operator
(none of Qiskit's ready-made Grover classes are used), plus the
closed-form theory used to check the simulations.

Theory (N records, M of them marked):
    sin(theta) = sqrt(M / N)
    P_success(k) = sin^2((2k + 1) theta)        after k Grover iterations
    k_opt = the k that maximises P_success     (about pi / (4 theta) - 1/2)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from .database import StudentDatabase
from .oracle import OracleLayout, append_diffusion, build_oracle
from .query import Query


# ---------------------------------------------------------------------------
# Theory
# ---------------------------------------------------------------------------
def grover_angle(num_records: int, num_matches: int) -> float:
    if not 0 <= num_matches <= num_records:
        raise ValueError("need 0 <= M <= N")
    return math.asin(math.sqrt(num_matches / num_records))


def theoretical_success(num_records: int, num_matches: int, iterations: int) -> float:
    """Probability that measuring the index register gives a matching record."""
    if num_matches == 0:
        return 0.0
    theta = grover_angle(num_records, num_matches)
    return math.sin((2 * iterations + 1) * theta) ** 2


def optimal_iterations(num_records: int, num_matches: int) -> int:
    """The k at the first peak of P_success(k), i.e. the best k among
    0 <= k <= pi/(4 theta). (Later peaks can come slightly closer to 1, but they
    cost far more oracle calls.) Returns 0 when M = 0, where nothing can be
    amplified, and when M >= N/2, where k = 0 is already as good as any k."""
    if num_matches == 0 or num_matches == num_records:
        return 0
    theta = grover_angle(num_records, num_matches)
    # The continuous optimum is pi/(4 theta) - 1/2; the better of its two integer
    # neighbours is never above pi/(4 theta), so this range contains it.
    best_k, best_p = 0, -1.0
    for k in range(math.floor(math.pi / (4 * theta)) + 1):
        p = math.sin((2 * k + 1) * theta) ** 2
        if p > best_p + 1e-12:
            best_k, best_p = k, p
    return best_k


def classical_expected_queries(num_records: int, num_matches: int) -> float:
    """Expected number of records a classical scan in random order inspects
    before it finds a match (or all N if there is none)."""
    if num_matches == 0:
        return float(num_records)
    return (num_records + 1) / (num_matches + 1)


def classical_worst_case_queries(num_records: int, num_matches: int) -> int:
    if num_matches == 0:
        return num_records
    return num_records - num_matches + 1


# ---------------------------------------------------------------------------
# Circuits
# ---------------------------------------------------------------------------
def grover_circuit(
    oracle: QuantumCircuit,
    layout: OracleLayout,
    iterations: int,
    measure: bool = True,
    barriers: bool = False,
) -> QuantumCircuit:
    """H on the index register, then `iterations` x (oracle, diffusion),
    then (optionally) measure the index register."""
    if iterations < 0:
        raise ValueError("iterations must be >= 0")
    regs: list = list(layout.registers())
    if measure:
        regs.append(ClassicalRegister(layout.index.size, "result"))
    qc = QuantumCircuit(*regs, name=f"grover_k{iterations}")
    qc.h(layout.index)
    for _ in range(iterations):
        if barriers:
            qc.barrier()
        qc.compose(oracle, qubits=list(range(oracle.num_qubits)), inplace=True)
        if barriers:
            qc.barrier()
        append_diffusion(qc, layout.index)
    if measure:
        if barriers:
            qc.barrier()
        qc.measure(layout.index, qc.cregs[0])
    return qc


def diffusion_circuit(num_qubits: int) -> QuantumCircuit:
    reg = QuantumRegister(num_qubits, "idx")
    qc = QuantumCircuit(reg, name="diffusion")
    append_diffusion(qc, reg)
    return qc


@dataclass
class GroverSearchProblem:
    """A database + query, with the oracle built once and reused."""

    db: StudentDatabase
    query: Query

    @cached_property
    def _oracle_and_layout(self) -> tuple[QuantumCircuit, OracleLayout]:
        return build_oracle(self.db, self.query)

    @property
    def oracle(self) -> QuantumCircuit:
        return self._oracle_and_layout[0]

    @property
    def layout(self) -> OracleLayout:
        return self._oracle_and_layout[1]

    @property
    def num_records(self) -> int:
        return self.db.size

    @cached_property
    def solutions(self) -> list[int]:
        """Ground truth from the classical predicate (used only for checking
        and for the 'known M' experiments, never inside the oracle)."""
        return self.query.matching_indices(self.db)

    @property
    def num_matches(self) -> int:
        return len(self.solutions)

    @property
    def optimal_iterations(self) -> int:
        return optimal_iterations(self.num_records, self.num_matches)

    def circuit(self, iterations: int, measure: bool = True, barriers: bool = False) -> QuantumCircuit:
        return grover_circuit(self.oracle, self.layout, iterations, measure=measure, barriers=barriers)

    def index_qubit_positions(self) -> list[int]:
        """Positions of the index qubits inside the full circuit (they come first)."""
        return list(range(self.layout.index.size))

    def helper_qubit_positions(self) -> list[int]:
        n = self.layout.index.size
        return list(range(n, self.layout.num_qubits))

    def verify(self, record_index: int) -> bool:
        """Classical check of one candidate (costs one classical lookup)."""
        return self.query.matches(self.db[record_index])


def success_probability_from_distribution(probs: np.ndarray, solutions: list[int]) -> float:
    return float(sum(probs[i] for i in solutions))
