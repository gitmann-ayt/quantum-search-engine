# Quantum Search Engine for a Multi-Criteria Database

CS 420 Introduction to Quantum Computing, Design Project 1 (Grover's search).

The project finds students who meet several conditions at once (department, GPA,
age range, eligibility) in a database of 16 or 32 records, using Grover's
algorithm. The oracle **reads each record's attributes** and evaluates the
criteria with reversible logic. It never compares the index with a known answer.
The oracle and the diffusion operator are built gate by gate; no built-in Grover
solver is used.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_all.py                    # tests + experiments + diagrams + report (a few minutes)
streamlit run app.py                 # live demo in the browser
```

Command-line search:

```bash
python -m grover_search --dept CS --min-gpa 3.0 --max-age 22 --eligible yes
python -m grover_search --dept CS --min-gpa 3.5 --max-age 22 --eligible yes   # zero matches
python -m grover_search --list                                                # show the database
```

## What is where

| Path | Contents |
|---|---|
| `data/students_16.csv`, `data/students_32.csv` | the database (seed 420, reproducible) |
| `grover_search/database.py` | database generator and attribute encoding |
| `grover_search/query.py` | `Query` (up to 5 criteria) and the classical predicate f(x) |
| `grover_search/oracle.py` | QROM lookup, equality test, carry-chain comparators, phase oracle, diffusion |
| `grover_search/grover.py` | Grover circuit, theory sin²((2k+1)θ), optimal k |
| `grover_search/simulate.py` | Qiskit Aer statevector and shot-based runs |
| `grover_search/search.py` | search with unknown M (BBHT) and classical verification |
| `grover_search/classical.py` | classical scan baseline |
| `grover_search/resources.py` | qubits, depth, gate counts (logical and transpiled) |
| `grover_search/scenarios.py` | fixed queries with 0, 1, 2, 4, 8 matches |
| `tests/` | pytest suite |
| `scripts/run_experiments.py` | all experiments → `results/*.csv`, `figures/*.png` |
| `scripts/draw_circuits.py` | circuit diagrams → `figures/circuits/` |
| `scripts/make_report.py` | technical report → `report/CS420_Grover_Search_Report.docx` |
| `app.py` | Streamlit demo |

## Design in one paragraph

Index register `idx` (5 qubits for N = 32) in uniform superposition. The oracle:
(1) **lookup**: for each record, a multi-controlled X sets a select qubit when
`idx == i`, and CNOTs copy that record's attribute bits into data qubits;
(2) **predicate**: an equality test for the department and carry-chain
comparators against constants for GPA ≥ g, age ≥ a and age ≤ a;
(3) **phase**: a multi-controlled Z on the criterion qubits;
(4) **uncompute**: predicate⁻¹ and lookup⁻¹ return every helper qubit to |0⟩.
Diffusion is H X (MCZ) X H on `idx`. With M unknown, the engine runs the
BBHT schedule and verifies every candidate classically. It never reports a
non-matching record, and it answers "no match" when nothing qualifies.

## Requirements covered

| Brief | Where |
|---|---|
| 1. Reproducible database, ≥ 3 criteria | `database.py`, `scenarios.py` (all scenarios use 3–5 criteria) |
| 2. Reversible lookup / predicate circuit | `oracle.py`: `append_lookup`, `append_equals`, `append_geq_const`, `append_leq_const` |
| 3. Explicit phase oracle and diffusion | `oracle.py`: `build_oracle`, `append_diffusion` |
| 4. Zero / one / multiple matches, honest M = 0 | `search.py`, experiment E2, tests |
| 5. Success vs iterations and size | experiments E1, E3 |
| 6. Classical vs quantum queries; qubits, depth, gates, runtime | experiments E4, E5, E6 |

## Notes

* All results are from noiseless simulation (Qiskit Aer).
* The scenario tests expect the seed-420 database. If you regenerate with another
  seed, those tests will report different match counts.
