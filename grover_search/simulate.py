"""Running circuits on Qiskit Aer: exact statevector and shot-based sampling."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import qiskit_aer  # noqa: F401  (registers QuantumCircuit.save_statevector)
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from .grover import GroverSearchProblem

_STATEVECTOR_SIM = None
_SHOT_SIM = None


def statevector_simulator() -> AerSimulator:
    global _STATEVECTOR_SIM
    if _STATEVECTOR_SIM is None:
        _STATEVECTOR_SIM = AerSimulator(method="statevector")
    return _STATEVECTOR_SIM


def shot_simulator() -> AerSimulator:
    global _SHOT_SIM
    if _SHOT_SIM is None:
        _SHOT_SIM = AerSimulator()
    return _SHOT_SIM


def final_statevector(qc: QuantumCircuit) -> Statevector:
    """Exact final state of a circuit without measurements."""
    sim = statevector_simulator()
    circ = qc.copy()
    circ.save_statevector()
    result = sim.run(transpile(circ, sim)).result()
    return Statevector(result.get_statevector())


@dataclass
class ExactResult:
    index_probabilities: np.ndarray   # length N, P(measure record i)
    helper_leakage: float             # probability that any helper qubit is not |0>
    success_probability: float        # P(measured record is a match)


def exact_run(problem: GroverSearchProblem, iterations: int) -> ExactResult:
    sv = final_statevector(problem.circuit(iterations, measure=False))
    probs = np.asarray(sv.probabilities(problem.index_qubit_positions()), dtype=float)
    helpers = problem.helper_qubit_positions()
    leakage = 1.0 - float(sv.probabilities(helpers)[0]) if helpers else 0.0
    success = float(sum(probs[i] for i in problem.solutions))
    return ExactResult(probs, max(leakage, 0.0), success)


@dataclass
class ShotResult:
    counts: dict[int, int]            # record index -> number of shots
    shots: int
    runtime_s: float                  # wall-clock time of the simulator run

    def most_frequent(self) -> int:
        return max(self.counts, key=self.counts.get)

    def as_array(self, num_records: int) -> np.ndarray:
        arr = np.zeros(num_records, dtype=int)
        for i, c in self.counts.items():
            arr[i] = c
        return arr


def shot_run(problem: GroverSearchProblem, iterations: int, shots: int = 2048, seed: int | None = 7) -> ShotResult:
    sim = shot_simulator()
    tqc = transpile(problem.circuit(iterations, measure=True), sim)
    start = time.perf_counter()
    result = sim.run(tqc, shots=shots, seed_simulator=seed).result()
    runtime = time.perf_counter() - start
    counts: dict[int, int] = {}
    for bitstring, c in result.get_counts().items():
        i = int(bitstring.replace(" ", ""), 2)
        counts[i] = counts.get(i, 0) + c
    return ShotResult(counts, shots, runtime)
