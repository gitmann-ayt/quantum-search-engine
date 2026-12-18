"""Gate-level verification of every oracle building block and of the full oracle."""

import itertools
from pathlib import Path

import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Operator, Statevector

from grover_search.database import load_database
from grover_search.grover import diffusion_circuit
from grover_search.oracle import (
    append_equals,
    append_geq_const,
    append_leq_const,
    build_oracle,
    lookup_circuit,
    make_layout,
)
from grover_search.query import Query
from grover_search.scenarios import SCENARIOS
from grover_search.simulate import final_statevector


def basis_index(sv: Statevector) -> int:
    """The single basis state a computational-basis input was mapped to."""
    probs = np.abs(sv.data) ** 2
    i = int(np.argmax(probs))
    assert probs[i] == pytest.approx(1.0, abs=1e-9), "output is not a basis state"
    return i


def bits_of(i: int, positions) -> int:
    return sum(((i >> p) & 1) << k for k, p in enumerate(positions))


# --------------------------------------------------------------- comparators
@pytest.mark.parametrize("k", [1, 2, 3])
def test_equality_exhaustive(k):
    for value, x in itertools.product(range(2**k), repeat=2):
        xr, out = QuantumRegister(k, "x"), QuantumRegister(1, "out")
        qc = QuantumCircuit(xr, out)
        for b in range(k):
            if (x >> b) & 1:
                qc.x(xr[b])
        append_equals(qc, list(xr), value, out[0])
        i = basis_index(Statevector(qc))
        assert bits_of(i, range(k)) == x                      # input unchanged
        assert (i >> k) & 1 == int(x == value)


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("kind", ["geq", "leq"])
def test_comparators_exhaustive(k, kind):
    """Every input x and every constant c, including the always-true and
    always-false edge cases. Scratch qubits must come back to |0>."""
    for c in range(-1, 2**k + 2):
        for x in range(2**k):
            xr = QuantumRegister(k, "x")
            scratch = QuantumRegister(max(1, k - 1), "s")
            out = QuantumRegister(1, "out")
            qc = QuantumCircuit(xr, scratch, out)
            for b in range(k):
                if (x >> b) & 1:
                    qc.x(xr[b])
            fn = append_geq_const if kind == "geq" else append_leq_const
            fn(qc, list(xr), c, out[0], list(scratch))
            i = basis_index(Statevector(qc))
            expected = x >= c if kind == "geq" else x <= c
            assert bits_of(i, range(k)) == x
            assert bits_of(i, range(k, k + scratch.size)) == 0, "scratch not uncomputed"
            assert (i >> (k + scratch.size)) & 1 == int(expected), (k, kind, c, x)


# --------------------------------------------------------------- lookup
@pytest.mark.parametrize("size", [16, 32])
def test_lookup_loads_every_record(size):
    db = load_database(size)
    query = Query("CS", 3.0, 20, 22, True)       # needs all four attributes
    layout = make_layout(db, query)
    lookup = lookup_circuit(db, layout)
    regs = layout.registers()
    offsets, pos = {}, 0
    for r in regs:
        offsets[r.name] = list(range(pos, pos + r.size))
        pos += r.size
    for i in range(size):
        qc = QuantumCircuit(*regs)
        for b in range(layout.index.size):
            if (i >> b) & 1:
                qc.x(layout.index[b])
        qc.compose(lookup, inplace=True)
        out = basis_index(Statevector(qc))
        assert bits_of(out, offsets["idx"]) == i
        for field, reg in layout.data.items():
            assert bits_of(out, offsets[reg.name]) == db[i].field_value(field), (i, field)
        assert bits_of(out, offsets["anc"]) == 0


# --------------------------------------------------------------- full oracle
def _expected_oracle_state(problem_db, query, phases):
    n = problem_db.num_index_qubits
    amps = np.exp(1j * phases) / np.sqrt(2**n)
    for i in query.matching_indices(problem_db):
        amps[i] *= -1
    return amps


@pytest.mark.parametrize("sc", SCENARIOS, ids=lambda s: f"N{s.size}-{s.name}")
def test_oracle_phase_flips_exactly_the_matches(sc):
    """Input: uniform superposition with a distinct random phase on every
    index state. Output must be the same state with a minus sign on exactly
    the matching records, and all helper qubits back in |0>. Distinct phases
    make this test catch permutations, not only sign errors."""
    db = load_database(sc.size)
    oracle, layout = build_oracle(db, sc.query)
    n = layout.index.size
    rng = np.random.default_rng(sc.size + sc.num_matches)
    thetas = rng.uniform(0, 2 * np.pi, n)
    qc = QuantumCircuit(*layout.registers())
    qc.h(layout.index)
    for b in range(n):
        qc.p(thetas[b], layout.index[b])
    qc.compose(oracle, inplace=True)
    sv = final_statevector(qc).data

    phases = np.array([sum(thetas[b] for b in range(n) if (i >> b) & 1) for i in range(2**n)])
    expected = _expected_oracle_state(db, sc.query, phases)
    np.testing.assert_allclose(sv[: 2**n], expected, atol=1e-9)        # helpers = 0 block
    assert np.sum(np.abs(sv[2**n:]) ** 2) == pytest.approx(0.0, abs=1e-12)


def test_oracle_on_every_basis_state():
    """O|i>|0> = (-1)^f(i) |i>|0> checked input by input (N = 16, two matches)."""
    sc = next(s for s in SCENARIOS if s.size == 16 and s.num_matches == 2)
    db = load_database(16)
    oracle, layout = build_oracle(db, sc.query)
    for i in range(16):
        qc = QuantumCircuit(*layout.registers())
        for b in range(4):
            if (i >> b) & 1:
                qc.x(layout.index[b])
        qc.compose(oracle, inplace=True)
        sv = final_statevector(qc).data
        expected = np.zeros_like(sv)
        expected[i] = -1 if i in sc.expected else 1
        np.testing.assert_allclose(sv, expected, atol=1e-9)


def test_oracle_depends_on_query_not_on_index():
    """Same database, different queries -> different marked sets, with no
    change to how the index is handled. Guards against a hard-coded answer."""
    db = load_database(32)
    marked = set()
    for dept in ("CS", "EE", "Math", "Physics"):
        q = Query(dept, 2.5, None, 22, True)
        oracle, layout = build_oracle(db, q)
        qc = QuantumCircuit(*layout.registers())
        qc.h(layout.index)
        qc.compose(oracle, inplace=True)
        sv = final_statevector(qc).data[:32]
        flipped = tuple(int(i) for i in np.where(sv.real < 0)[0])
        assert flipped == tuple(q.matching_indices(db))
        marked.add(flipped)
    assert len(marked) == 4


# --------------------------------------------------------------- diffusion
@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_diffusion_operator(n):
    """D = I - 2|s><s|  (= -(2|s><s| - I), a global phase of -1)."""
    s = np.full(2**n, 1 / np.sqrt(2**n))
    expected = np.eye(2**n) - 2 * np.outer(s, s)
    np.testing.assert_allclose(Operator(diffusion_circuit(n)).data, expected, atol=1e-9)


def test_no_built_in_grover_is_used():
    src = "\n".join(p.read_text() for p in (Path(__file__).parent.parent / "grover_search").glob("*.py"))
    for forbidden in ("GroverOperator", "AmplificationProblem", "from qiskit_algorithms", "PhaseOracle"):
        assert forbidden not in src
