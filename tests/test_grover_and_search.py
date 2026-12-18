import math

import numpy as np
import pytest

from grover_search.classical import average_random_scan_queries, linear_scan
from grover_search.database import load_database
from grover_search.grover import (
    GroverSearchProblem,
    classical_expected_queries,
    classical_worst_case_queries,
    optimal_iterations,
    theoretical_success,
)
from grover_search.scenarios import SCENARIOS, scenario
from grover_search.search import QuantumSearchEngine
from grover_search.simulate import exact_run, shot_run


# --------------------------------------------------------------- theory
def test_theory_known_values():
    assert optimal_iterations(32, 1) == 4
    assert optimal_iterations(16, 1) == 3
    assert optimal_iterations(32, 4) == 2
    assert optimal_iterations(32, 8) == 1
    assert optimal_iterations(32, 0) == 0
    assert theoretical_success(32, 1, 4) == pytest.approx(0.99918, abs=1e-5)
    assert theoretical_success(16, 1, 3) == pytest.approx(0.96131, abs=1e-5)
    assert theoretical_success(32, 0, 5) == 0.0
    assert theoretical_success(32, 8, 1) == pytest.approx(1.0)   # theta = pi/6
    assert optimal_iterations(32, 20) == 0                        # M > N/2: just measure


def test_optimal_is_the_maximum():
    for N in (16, 32, 64):
        for M in range(1, N):
            k = optimal_iterations(N, M)
            theta = math.asin(math.sqrt(M / N))
            first_period = range(0, math.ceil(math.pi / (4 * theta)) + 1)
            best = max(theoretical_success(N, M, j) for j in first_period)
            assert theoretical_success(N, M, k) == pytest.approx(best, abs=1e-12)
            assert k <= math.pi / (4 * theta)


def test_classical_formulas():
    assert classical_expected_queries(32, 1) == pytest.approx(16.5)
    assert classical_worst_case_queries(32, 1) == 32
    assert classical_expected_queries(32, 0) == 32


# --------------------------------------------------------------- simulation vs theory
SIM_CASES = [s for s in SCENARIOS if s.num_matches in (1, 2, 4)]


@pytest.mark.parametrize("sc", SIM_CASES, ids=lambda s: f"N{s.size}-M{s.num_matches}")
def test_exact_simulation_matches_theory(sc):
    problem = GroverSearchProblem(load_database(sc.size), sc.query)
    for k in range(0, problem.optimal_iterations + 2):
        r = exact_run(problem, k)
        assert r.helper_leakage < 1e-10
        assert r.success_probability == pytest.approx(theoretical_success(sc.size, sc.num_matches, k), abs=1e-9)
        # all marked records are equally likely, all unmarked ones too
        marked = r.index_probabilities[list(sc.expected)]
        np.testing.assert_allclose(marked, marked[0], atol=1e-9)


def test_zero_matches_gives_uniform_output_for_any_k():
    """With M = 0 the oracle is the identity, so Grover cannot amplify anything."""
    sc = scenario(32, 0)
    problem = GroverSearchProblem(load_database(32), sc.query)
    for k in (0, 1, 4):
        r = exact_run(problem, k)
        np.testing.assert_allclose(r.index_probabilities, np.full(32, 1 / 32), atol=1e-9)
        assert r.success_probability == 0.0


def test_shot_based_run_finds_the_match():
    sc = scenario(32, 1)
    problem = GroverSearchProblem(load_database(32), sc.query)
    res = shot_run(problem, problem.optimal_iterations, shots=2048, seed=11)
    assert sum(res.counts.values()) == 2048
    assert res.most_frequent() == sc.expected[0]
    assert res.counts[sc.expected[0]] / 2048 > 0.98


# --------------------------------------------------------------- search engine
@pytest.mark.parametrize("sc", [s for s in SCENARIOS if s.num_matches > 0], ids=lambda s: f"N{s.size}-M{s.num_matches}")
def test_bbht_finds_a_verified_match(sc):
    engine = QuantumSearchEngine(load_database(sc.size), sc.query)
    for seed in range(15):
        out = engine.search(rng=seed)
        assert out.found
        assert out.record.id in sc.expected
        assert out.attempts[-1].verified and not any(a.verified for a in out.attempts[:-1])


@pytest.mark.parametrize("size", [16, 32])
def test_bbht_never_claims_a_nonexistent_match(size):
    sc = scenario(size, 0)
    engine = QuantumSearchEngine(load_database(size), sc.query)
    for seed in range(10):
        out = engine.search(rng=seed)
        assert not out.found and out.record is None
        assert out.oracle_queries >= out.budget
        assert not any(a.verified for a in out.attempts)
        assert "No matching record" in out.summary()


def test_known_count_search():
    sc = scenario(32, 4)
    engine = QuantumSearchEngine(load_database(32), sc.query)
    out = engine.search_known_count(4, rng=3)
    assert out.found and out.record.id in sc.expected


# --------------------------------------------------------------- classical baseline
def test_linear_scan():
    sc = scenario(32, 1)
    db = load_database(32)
    r = linear_scan(db, sc.query)
    assert r.record_index == sc.expected[0] and r.queries == sc.expected[0] + 1
    assert linear_scan(db, scenario(32, 0).query).queries == 32


def test_random_scan_average_matches_formula():
    for m in (1, 2, 4):
        sc = scenario(32, m)
        avg = average_random_scan_queries(load_database(32), sc.query, trials=4000, seed=1)
        assert avg == pytest.approx(classical_expected_queries(32, m), rel=0.06)
