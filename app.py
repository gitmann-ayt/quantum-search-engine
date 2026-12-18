"""Live demo: quantum multi-criteria student search.

    streamlit run app.py
"""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from grover_search.classical import linear_scan
from grover_search.database import AGE_MAX, AGE_MIN, DEPARTMENTS, load_database
from grover_search.grover import (
    classical_expected_queries,
    classical_worst_case_queries,
    diffusion_circuit,
    optimal_iterations,
    theoretical_success,
)
from grover_search.query import Query
from grover_search.resources import logical_resources, transpiled_resources
from grover_search.scenarios import SCENARIOS
from grover_search.search import QuantumSearchEngine
from grover_search.simulate import exact_run, shot_run

st.set_page_config(page_title="Quantum student search", page_icon="⚛", layout="wide")

ANY = "Any"
AGES = [ANY] + [str(a) for a in range(AGE_MIN, AGE_MAX + 1)]
GPAS = [ANY, "2.5", "3.0", "3.5"]
ELIG = [ANY, "Yes", "No"]
PRESETS = {"Custom": None, **{f"N={s.size}: {s.name}": s for s in SCENARIOS}}

DEFAULTS = {"preset": "Custom", "size": 32, "dept": "CS", "gpa": "3.0", "min_age": ANY,
            "max_age": "22", "elig": "Yes", "shots": 2048, "seed": 1}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def apply_preset():
    sc = PRESETS[st.session_state.preset]
    if sc is None:
        return
    q = sc.query
    st.session_state.size = sc.size
    st.session_state.dept = q.department or ANY
    st.session_state.gpa = ANY if q.min_gpa is None else f"{q.min_gpa:.1f}"
    st.session_state.min_age = ANY if q.min_age is None else str(q.min_age)
    st.session_state.max_age = ANY if q.max_age is None else str(q.max_age)
    st.session_state.elig = ANY if q.eligible is None else ("Yes" if q.eligible else "No")


@st.cache_resource(show_spinner=False)
def get_engine(size, dept, gpa, min_age, max_age, elig) -> QuantumSearchEngine:
    query = Query(dept, gpa, min_age, max_age, elig)
    return QuantumSearchEngine(load_database(size), query)


@st.cache_data(show_spinner=False)
def success_curve(size, dept, gpa, min_age, max_age, elig, kmax):
    engine = get_engine(size, dept, gpa, min_age, max_age, elig)
    return [exact_run(engine.problem, k).success_probability for k in range(kmax + 1)]


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("1. Search criteria")
    st.selectbox("Load a demo scenario", list(PRESETS), key="preset", on_change=apply_preset)
    st.radio("Database size N", [32, 16], key="size", horizontal=True)
    st.selectbox("Department", [ANY, *DEPARTMENTS], key="dept")
    st.selectbox("GPA at least", GPAS, key="gpa")
    c1, c2 = st.columns(2)
    c1.selectbox("Age at least", AGES, key="min_age")
    c2.selectbox("Age at most", AGES, key="max_age")
    st.selectbox("Eligible", ELIG, key="elig")
    st.header("2. Settings")
    st.select_slider("Shots for the histogram", [512, 1024, 2048, 4096], key="shots")
    st.number_input("Random seed", min_value=0, max_value=10_000, step=1, key="seed")
    run = st.button("Run quantum search", type="primary")

st.title("Quantum student search")
st.caption("Grover's algorithm with a hand-built, criterion-driven oracle · Qiskit Aer simulator")

ss = st.session_state
params = (
    int(ss.size),
    None if ss.dept == ANY else ss.dept,
    None if ss.gpa == ANY else float(ss.gpa),
    None if ss.min_age == ANY else int(ss.min_age),
    None if ss.max_age == ANY else int(ss.max_age),
    None if ss.elig == ANY else ss.elig == "Yes",
)

if params[3] is not None and params[4] is not None and params[3] > params[4]:
    st.error("'Age at least' is larger than 'Age at most', so the query can never match. Change one of them.")
    st.stop()
if all(v is None for v in params[1:]):
    st.info("Choose at least one criterion in the sidebar.")
    st.stop()

if run:
    with st.spinner("Building the oracle and running Grover's algorithm..."):
        engine = get_engine(*params)
        outcome = engine.search(rng=int(ss.seed))
        problem = engine.problem
        m = problem.num_matches
        # Histogram: the iteration count a user would pick for this many matches;
        # with M = 0 we show what happens at the M = 1 setting.
        k_hist = optimal_iterations(problem.num_records, m if m else 1)
        shots = shot_run(problem, k_hist, shots=int(ss.shots), seed=int(ss.seed))
    ss.last = {"params": params, "outcome": outcome, "k_hist": k_hist, "shots": shots}

if "last" not in ss or ss.last["params"] != params:
    st.info("Set the criteria in the sidebar and press **Run quantum search**.")
    st.stop()

last = ss.last
engine = get_engine(*params)
problem = engine.problem
db, query, outcome = problem.db, problem.query, last["outcome"]
n_rec, m = problem.num_records, problem.num_matches

# --------------------------------------------------------------------------- result
st.subheader(f"Query: {query.describe()}")
if outcome.found:
    r = outcome.record
    st.success(
        f"**Found #{r.id} {r.name}**: {r.department}, GPA {r.gpa:.2f}, age {r.age}, "
        f"{'eligible' if r.eligible else 'not eligible'}. Verified classically against all criteria."
    )
else:
    st.error(
        f"**No student matches this query.** {outcome.oracle_queries} oracle calls "
        f"(budget {outcome.budget}) gave no verified match. Grover cannot find a record that does not exist; "
        "when nothing matches, the measurement is uniformly random and every candidate fails verification."
    )

c = st.columns(5)
c[0].metric("Quantum oracle calls", outcome.oracle_queries)
c[1].metric("Classical checks", outcome.classical_checks)
c[2].metric("Classical scan, expected", f"{classical_expected_queries(n_rec, m):.1f}")
c[3].metric("Qubits", problem.layout.num_qubits)
c[4].metric("Actual matches (ground truth)", m)

with st.expander("How the search went (BBHT rounds: the number of matches was not given to the algorithm)"):
    st.dataframe(
        pd.DataFrame(
            [{"round": i + 1, "Grover iterations": a.iterations, "measured record": a.measured_index,
              "verified match": "yes" if a.verified else "no"} for i, a in enumerate(outcome.attempts)]
        ),
        hide_index=True,
    )

tabs = st.tabs(["Measurement histogram", "Database", "Success vs iterations", "Circuits", "Resources"])

# --------------------------------------------------------------------------- histogram
with tabs[0]:
    k = last["k_hist"]
    res = last["shots"]
    counts = res.as_array(n_rec)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.bar(range(n_rec), counts / res.shots, color=["#dd6b20" if i in problem.solutions else "#a0aec0" for i in range(n_rec)])
    ax.set_xticks(range(n_rec))
    ax.set_xlabel("record index (orange = matching record)")
    ax.set_ylabel("fraction of shots")
    ax.set_ylim(0, 1)
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)
    plt.close(fig)
    if m:
        hit = sum(counts[i] for i in problem.solutions) / res.shots
        st.write(f"k = {k} iterations (optimal for M = {m}). Matching records measured in **{hit:.1%}** of "
                 f"{res.shots} shots; theory predicts {theoretical_success(n_rec, m, k):.1%}. "
                 f"Simulator time {res.runtime_s:.2f} s.")
    else:
        st.write(f"k = {k} iterations (the setting for one match). With no matching record the oracle does nothing, "
                 "so the output stays uniform: about 1/N for every record.")
    st.caption("The histogram uses the true number of matches only to choose k for illustration. "
               "The search result above did not use it.")

# --------------------------------------------------------------------------- database
with tabs[1]:
    df = pd.DataFrame(db.to_rows())
    df.insert(0, "match", ["✓" if query.matches(s) else "" for s in db])
    st.dataframe(df, hide_index=True, height=min(38 * (n_rec + 1), 700))
    scan = linear_scan(db, query)
    st.caption(f"Classical scan in index order: {scan.queries} checks. Random order: "
               f"{classical_expected_queries(n_rec, m):.1f} on average, {classical_worst_case_queries(n_rec, m)} in the worst case.")

# --------------------------------------------------------------------------- success curve
with tabs[2]:
    kmax = 2 * math.isqrt(n_rec) + 1
    sim = success_curve(*params, kmax)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    if m:
        theta = math.asin(math.sqrt(m / n_rec))
        fine = np.linspace(0, kmax, 300)
        ax.plot(fine, np.sin((2 * fine + 1) * theta) ** 2, color="#2b6cb0", alpha=0.5, label="theory sin²((2k+1)θ)")
    ax.plot(range(kmax + 1), sim, "o", color="#2b6cb0", label="simulated (exact statevector)")
    ax.set_xlabel("Grover iterations k")
    ax.set_ylabel("P(match)")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(range(kmax + 1))
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)
    plt.close(fig)
    if m:
        st.write(f"Best k = {problem.optimal_iterations}. More iterations overshoot and the probability falls again.")

# --------------------------------------------------------------------------- circuits
with tabs[3]:
    from grover_search.oracle import predicate_circuit

    st.markdown("**Diffusion operator** on the index register: H, X, multi-controlled Z, X, H")
    try:
        st.pyplot(diffusion_circuit(problem.layout.index.size).draw(output="mpl"))
    except Exception:
        st.code(str(diffusion_circuit(problem.layout.index.size).draw(output="text")))
    st.markdown("**Predicate** for this query (equality test and constant comparators). "
                "The oracle is: lookup → predicate → multi-controlled Z → predicate⁻¹ → lookup⁻¹.")
    pred, _ = predicate_circuit(query, problem.layout)
    try:
        st.pyplot(pred.draw(output="mpl", fold=40))
    except Exception:
        st.code(str(pred.draw(output="text", fold=120)))
    st.caption(f"The full oracle has {len(problem.oracle.data)} gates: too many to draw readably. "
               "scripts/draw_circuits.py saves every diagram to the figures/ folder.")

# --------------------------------------------------------------------------- resources
with tabs[4]:
    k_opt = max(problem.optimal_iterations, 1)
    rows = []
    for label, qc in (("oracle", problem.oracle), ("diffusion", diffusion_circuit(problem.layout.index.size)),
                      (f"Grover, k = {k_opt}", problem.circuit(k_opt, measure=False))):
        lg = logical_resources(qc, label)
        row = {"circuit": label, "qubits": lg.qubits, "depth": lg.depth, "gates": lg.size,
               "multi-qubit gates": lg.two_qubit_or_more}
        try:
            tr = transpiled_resources(qc, label)
            row.update({"transpiled depth": tr.depth, "transpiled gates": tr.size, "CX after transpiling": tr.two_qubit_or_more})
        except Exception:
            pass
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Transpiled = decomposed to the basis {cx, rz, sx, x}. Grover saves oracle *queries*; each query "
               "still has to load all N records, so the gate count per query grows with N.")
