"""Command-line search tool.

    python -m grover_search --dept CS --min-gpa 3.0 --max-age 22 --eligible yes
    python -m grover_search --size 16 --dept CS --min-gpa 2.5 --eligible yes --shots 4096
    python -m grover_search --list            # print the database
"""

from __future__ import annotations

import argparse

from .classical import linear_scan
from .database import DEPARTMENTS, load_database
from .grover import classical_expected_queries, theoretical_success
from .query import Query
from .resources import logical_resources
from .search import QuantumSearchEngine
from .simulate import shot_run


def _yes_no(value: str) -> bool:
    v = value.strip().lower()
    if v in ("yes", "y", "true", "1"):
        return True
    if v in ("no", "n", "false", "0"):
        return False
    raise argparse.ArgumentTypeError("use yes or no")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m grover_search", description="Quantum multi-criteria student search")
    p.add_argument("--size", type=int, choices=(16, 32), default=32, help="database size N")
    p.add_argument("--dept", choices=DEPARTMENTS, help="department must equal this")
    p.add_argument("--min-gpa", type=float, choices=(2.5, 3.0, 3.5), help="GPA must be at least this")
    p.add_argument("--min-age", type=int, help="age must be at least this (18-25)")
    p.add_argument("--max-age", type=int, help="age must be at most this (18-25)")
    p.add_argument("--eligible", type=_yes_no, help="eligibility must be yes / no")
    p.add_argument("--shots", type=int, default=2048)
    p.add_argument("--seed", type=int, default=None, help="random seed for the BBHT search")
    p.add_argument("--list", action="store_true", help="print the database and exit")
    a = p.parse_args(argv)

    db = load_database(a.size)
    if a.list:
        for s in db:
            print(f"#{s.id:2d}  {s.name:20s} {s.department:8s} GPA {s.gpa:.2f}  age {s.age}  {'eligible' if s.eligible else 'not eligible'}")
        return

    query = Query(a.dept, a.min_gpa, a.min_age, a.max_age, a.eligible)
    engine = QuantumSearchEngine(db, query)
    problem = engine.problem
    print(f"Query  : {query.describe()}")
    print(f"Circuit: {problem.layout.num_qubits} qubits "
          f"(index {problem.layout.index.size}, helpers {problem.layout.num_qubits - problem.layout.index.size})")

    out = engine.search(rng=a.seed)
    print("\n[Quantum search, number of matches unknown (BBHT)]")
    for t in out.attempts:
        print(f"  {t.iterations} Grover iterations -> measured #{t.measured_index:2d} -> {'MATCH' if t.verified else 'no match'}")
    print("  " + out.summary())

    m = problem.num_matches
    print(f"\n[Check against the classical ground truth: {m} matching record(s) {problem.solutions}]")
    if m:
        k = problem.optimal_iterations
        res = shot_run(problem, k, shots=a.shots, seed=a.seed)
        hit = sum(res.counts.get(i, 0) for i in problem.solutions) / a.shots
        print(f"  with M known: k_opt = {k}, theory P = {theoretical_success(db.size, m, k):.4f}, "
              f"measured {hit:.4f} over {a.shots} shots ({res.runtime_s:.2f} s)")
    scan = linear_scan(db, query)
    print(f"  classical scan in index order: {scan.queries} queries; "
          f"random order expected {classical_expected_queries(db.size, m):.1f}")
    lg = logical_resources(problem.oracle, "oracle")
    print(f"  oracle: depth {lg.depth}, {lg.size} gates ({lg.two_qubit_or_more} multi-qubit)")


if __name__ == "__main__":
    main()
