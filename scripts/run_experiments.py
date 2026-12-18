"""Run every experiment for the report and save tables (results/*.csv) and
figures (figures/*.png).

    python scripts/run_experiments.py          # full run (a few minutes)
    python scripts/run_experiments.py --quick  # fewer random trials

Experiments
  E1  success probability vs Grover iterations   (N = 16, 32; M = 1, 2, 4)
  E2  measured distributions for 0 / 1 / 2 / 4 / 8 matches  (N = 32, 2048 shots)
  E3  success probability at the optimal k vs database size (N = 8 .. 64)
  E4  oracle queries: classical scan vs Grover (known M) vs BBHT (unknown M)
  E5  resources: qubits, depth, gate counts (logical and transpiled), runtime
  E6  oracle cost vs database size (why the speed-up is in queries, not gates)
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from grover_search.classical import average_random_scan_queries  # noqa: E402
from grover_search.database import generate_database, load_database  # noqa: E402
from grover_search.grover import (  # noqa: E402
    GroverSearchProblem,
    classical_expected_queries,
    classical_worst_case_queries,
    diffusion_circuit,
    optimal_iterations,
    theoretical_success,
)
from grover_search.query import find_query  # noqa: E402
from grover_search.resources import logical_resources, transpiled_resources  # noqa: E402
from grover_search.scenarios import SCENARIOS, scenario  # noqa: E402
from grover_search.search import QuantumSearchEngine  # noqa: E402
from grover_search.simulate import exact_run, shot_run  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

BLUE, ORANGE, GREEN, GREY = "#2b6cb0", "#dd6b20", "#2f855a", "#718096"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def write_csv(name: str, rows: list[dict]) -> None:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  saved {path.relative_to(ROOT)}")


def save_fig(fig, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
def e1_success_vs_iterations():
    print("E1 success probability vs iterations")
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, size, kmax in ((axes[0], 16, 9), (axes[1], 32, 12)):
        db = load_database(size)
        for m, color in ((1, BLUE), (2, ORANGE), (4, GREEN)):
            sc = scenario(size, m)
            problem = GroverSearchProblem(db, sc.query)
            ks = np.arange(kmax + 1)
            sim = []
            for k in ks:
                r = exact_run(problem, int(k))
                sim.append(r.success_probability)
                rows.append({
                    "N": size, "M": m, "query": sc.query.describe(), "iterations": int(k),
                    "theory": round(theoretical_success(size, m, int(k)), 6),
                    "simulated": round(r.success_probability, 6),
                    "helper_leakage": f"{r.helper_leakage:.1e}",
                })
            fine = np.linspace(0, kmax, 400)
            theta = math.asin(math.sqrt(m / size))
            ax.plot(fine, np.sin((2 * fine + 1) * theta) ** 2, color=color, lw=1.2, alpha=0.6)
            ax.plot(ks, sim, "o", color=color, ms=5, label=f"M = {m} (k_opt = {optimal_iterations(size, m)})")
        ax.set_title(f"N = {size} records")
        ax.set_xlabel("Grover iterations k")
        ax.set_xticks(range(kmax + 1))
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    axes[0].set_ylabel("P(measured record matches)")
    fig.suptitle("Success probability: simulation (dots) vs theory sin²((2k+1)θ) (lines)", fontsize=10)
    save_fig(fig, "success_vs_iterations.png")
    write_csv("success_vs_iterations.csv", rows)
    return rows


def e2_distributions(shots: int):
    print("E2 measured distributions (N = 32)")
    rows = []
    cases = [s for s in SCENARIOS if s.size == 32]
    db = load_database(32)
    fig, axes = plt.subplots(len(cases), 1, figsize=(10, 2.0 * len(cases)), sharex=True)
    for ax, sc in zip(axes, cases):
        problem = GroverSearchProblem(db, sc.query)
        k = problem.optimal_iterations
        res = shot_run(problem, k, shots=shots, seed=2026)
        exact = exact_run(problem, k).index_probabilities
        counts = res.as_array(32)
        for i in range(32):
            rows.append({
                "scenario": sc.name, "query": sc.query.describe(), "M": sc.num_matches, "iterations": k,
                "record": i, "is_match": i in sc.expected, "shots": int(counts[i]),
                "measured_fraction": round(counts[i] / shots, 5), "exact_probability": round(float(exact[i]), 6),
            })
        colors = [ORANGE if i in sc.expected else GREY for i in range(32)]
        ax.bar(range(32), counts / shots, color=colors)
        hit = sum(counts[i] for i in sc.expected) / shots
        label = f"{sc.name}: {sc.query.describe()}  |  k = {k}"
        label += f"  |  matches measured {hit:.1%}" if sc.num_matches else "  |  output is uniform (nothing to amplify)"
        ax.set_title(label, fontsize=8.5, loc="left")
        ax.set_ylim(0, 1)
        ax.set_ylabel("fraction")
    axes[-1].set_xlabel("record index (orange = matching record)")
    axes[-1].set_xticks(range(32))
    save_fig(fig, "distributions_N32.png")
    write_csv("distributions_N32.csv", rows)


def first_single_match_query(db):
    """A readable 4-criterion query (department, GPA, max age, eligibility) with
    exactly one match; falls back to the generic search if none exists."""
    from grover_search.query import Query

    for dept in ("CS", "EE", "Math", "Physics"):
        for gpa in (3.0, 2.5, 3.5):
            for max_age in (22, 21, 23, 20, 24, 19, 25):
                for elig in (True, False):
                    q = Query(dept, gpa, None, max_age, elig)
                    if len(q.matching_indices(db)) == 1:
                        return q
    for min_criteria in (3, 2, 1):
        q = find_query(db, 1, min_criteria)
        if q is not None:
            return q
    raise RuntimeError("no single-match query")


def e3_success_vs_size():
    print("E3 success at the optimal k vs database size")
    rows = []
    for size in (8, 16, 32, 64):
        db = load_database(size) if size in (16, 32) else generate_database(size)
        q = first_single_match_query(db)
        problem = GroverSearchProblem(db, q)
        k = problem.optimal_iterations
        r = exact_run(problem, k)
        rows.append({
            "N": size, "M": 1, "query": q.describe(), "qubits": problem.layout.num_qubits, "k_opt": k,
            "theory": round(theoretical_success(size, 1, k), 6), "simulated": round(r.success_probability, 6),
            "classical_expected_queries": round(classical_expected_queries(size, 1), 2),
        })
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    sizes = [r["N"] for r in rows]
    ax.plot(sizes, [r["classical_expected_queries"] for r in rows], "s-", color=GREY, label="classical scan, expected (N+1)/2")
    ax.plot(sizes, [r["k_opt"] for r in rows], "o-", color=BLUE, label="Grover k_opt ≈ (π/4)√N")
    for r in rows:
        ax.annotate(f"P={r['simulated']:.3f}", (r["N"], r["k_opt"]), textcoords="offset points", xytext=(4, 6), fontsize=7.5, color=BLUE)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels(sizes)
    ax.set_xlabel("database size N (one matching record)")
    ax.set_ylabel("oracle queries")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    save_fig(fig, "queries_vs_size.png")
    write_csv("success_vs_size.csv", rows)


def e4_query_comparison(trials: int):
    print("E4 oracle-query comparison")
    rows = []
    for sc in SCENARIOS:
        db = load_database(sc.size)
        engine = QuantumSearchEngine(db, sc.query)
        n, m = sc.size, sc.num_matches
        k = optimal_iterations(n, m)
        p_k = theoretical_success(n, m, k)
        outcomes = [engine.search(rng=1000 + t) for t in range(trials)]
        found = [o for o in outcomes if o.found]
        false_positive = sum(1 for o in found if not sc.query.matches(o.record))
        rows.append({
            "N": n, "M": m, "query": sc.query.describe(),
            "classical_expected": round(classical_expected_queries(n, m), 2),
            "classical_measured_avg": round(average_random_scan_queries(db, sc.query, trials=4000, seed=5), 2),
            "classical_worst": classical_worst_case_queries(n, m),
            "grover_k_opt": k,
            "grover_P_success": round(p_k, 4),
            "grover_expected_calls_with_retries": round(k / p_k, 2) if m else "n/a",
            "bbht_avg_oracle_calls": round(float(np.mean([o.oracle_queries for o in outcomes])), 2),
            "bbht_avg_classical_checks": round(float(np.mean([o.classical_checks for o in outcomes])), 2),
            "bbht_found_rate": round(len(found) / trials, 4),
            "bbht_false_positives": false_positive,
            "bbht_budget": outcomes[0].budget,
            "trials": trials,
        })
        print(f"  N={n} M={m}: classical {rows[-1]['classical_expected']}  k_opt {k}  BBHT {rows[-1]['bbht_avg_oracle_calls']}  found {rows[-1]['bbht_found_rate']}")
    write_csv("query_comparison.csv", rows)

    sel = [r for r in rows if r["M"] in (1, 2, 4)]
    labels = [f"N={r['N']}\nM={r['M']}" for r in sel]
    x = np.arange(len(sel))
    w = 0.27
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.bar(x - w, [r["classical_expected"] for r in sel], w, color=GREY, label="classical scan (expected)")
    ax.bar(x, [r["grover_k_opt"] for r in sel], w, color=BLUE, label="Grover, M known (k_opt)")
    ax.bar(x + w, [r["bbht_avg_oracle_calls"] for r in sel], w, color=ORANGE, label="Grover, M unknown (BBHT, average)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("oracle queries")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    save_fig(fig, "query_comparison.png")
    return rows


def e5_resources(shots: int):
    print("E5 resources")
    rows = []
    for size in (16, 32):
        sc = scenario(size, 1)
        problem = GroverSearchProblem(load_database(size), sc.query)
        k = problem.optimal_iterations
        items = [
            ("oracle", problem.oracle),
            ("diffusion", diffusion_circuit(problem.layout.index.size)),
            (f"full Grover (k={k})", problem.circuit(k, measure=False)),
        ]
        for label, qc in items:
            lg = logical_resources(qc, label)
            row = {
                "N": size, "circuit": label, "qubits": lg.qubits,
                "logical_depth": lg.depth, "logical_gates": lg.size, "logical_multi_qubit_gates": lg.two_qubit_or_more,
                "logical_gate_counts": lg.as_row()["gate_counts"],
            }
            try:
                tr = transpiled_resources(qc, label)
                row.update({"transpiled_depth": tr.depth, "transpiled_gates": tr.size, "transpiled_cx": tr.two_qubit_or_more})
            except NotImplementedError:
                row.update({"transpiled_depth": "n/a", "transpiled_gates": "n/a", "transpiled_cx": "n/a"})
            if label.startswith("full"):
                t0 = time.perf_counter()
                exact_run(problem, k)
                row["statevector_runtime_s"] = round(time.perf_counter() - t0, 3)
                row["shots_runtime_s"] = round(shot_run(problem, k, shots=shots, seed=1).runtime_s, 3)
            else:
                row["statevector_runtime_s"] = ""
                row["shots_runtime_s"] = ""
            rows.append(row)
    write_csv("resources.csv", rows)
    return rows


def e6_oracle_scaling():
    print("E6 oracle cost vs database size")
    rows = []
    for size in (4, 8, 16, 32, 64):
        db = load_database(size) if size in (16, 32) else generate_database(size)
        from grover_search.query import Query

        q = Query("CS", 3.0, None, 22, True)          # same 4-criterion query for every N
        problem = GroverSearchProblem(db, q)
        lg = logical_resources(problem.oracle, "oracle")
        k = optimal_iterations(size, 1)
        row = {"N": size, "qubits": lg.qubits, "oracle_logical_gates": lg.size,
               "oracle_mcx_like": lg.two_qubit_or_more, "k_opt_M1": k}
        try:
            tr = transpiled_resources(problem.oracle, "oracle")
            row["oracle_transpiled_cx"] = tr.two_qubit_or_more
            row["grover_total_cx_k_opt"] = tr.two_qubit_or_more * k
        except NotImplementedError:
            row["oracle_transpiled_cx"] = "n/a"
            row["grover_total_cx_k_opt"] = "n/a"
        rows.append(row)
    write_csv("oracle_scaling.csv", rows)

    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ns = np.array([r["N"] for r in rows])
    gates = np.array([r["oracle_logical_gates"] for r in rows])
    ax.plot(ns, gates, "o-", color=BLUE, label="gates in one oracle call")
    ax.plot(ns, gates * np.array([max(r["k_opt_M1"], 1) for r in rows]), "s-", color=ORANGE, label="gates for k_opt oracle calls")
    ax.plot(ns, ns, "--", color=GREY, label="classical scan: N record checks")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels(ns)
    ax.set_xlabel("database size N")
    ax.set_ylabel("count (log scale)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    save_fig(fig, "oracle_scaling.png")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="fewer random trials")
    args = parser.parse_args()
    trials = 60 if args.quick else 300
    shots = 2048
    t0 = time.time()
    import qiskit
    import qiskit_aer

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "environment.txt").write_text(
        f"qiskit {qiskit.__version__}\nqiskit_aer {getattr(qiskit_aer, '__version__', '?')}\n"
        f"python {sys.version.split()[0]}\n"
    )
    e1_success_vs_iterations()
    e2_distributions(shots)
    e3_success_vs_size()
    e4_query_comparison(trials)
    e5_resources(shots)
    e6_oracle_scaling()
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
