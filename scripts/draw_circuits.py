"""Save circuit diagrams (Qiskit matplotlib drawer) to figures/circuits/.

    python scripts/draw_circuits.py

Diagrams
  grover_overview.png       Grover circuit, oracle and diffusion drawn as boxes (N = 32, k = 1)
  diffusion.png             diffusion operator on the 5 index qubits
  toy_oracle.png            complete oracle for a 4-record toy database (readable size)
  predicate_N32.png         predicate of the main one-match query
  comparator_geq.png        x >= 2 on a 2-bit register (carry-chain comparator)
  comparator_leq.png        x <= 4 on a 3-bit register (age <= 22)
  oracle_N32_full.txt       the full N = 32 oracle as text (hundreds of gates)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister  # noqa: E402

from grover_search.database import StudentDatabase, load_database  # noqa: E402
from grover_search.grover import GroverSearchProblem, diffusion_circuit  # noqa: E402
from grover_search.oracle import append_geq_const, append_leq_const, build_oracle, predicate_circuit  # noqa: E402
from grover_search.query import Query  # noqa: E402
from grover_search.scenarios import scenario  # noqa: E402

OUT = ROOT / "figures" / "circuits"


def save(qc: QuantumCircuit, name: str, fold: int = 30) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig = qc.draw(output="mpl", fold=fold)
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figures/circuits/{name}")


def main():
    # Grover overview with boxes
    sc = scenario(32, 1)
    problem = GroverSearchProblem(load_database(32), sc.query)
    lay = problem.layout
    creg = ClassicalRegister(lay.index.size, "result")
    qc = QuantumCircuit(*lay.registers(), creg)
    qc.h(lay.index)
    qc.barrier()
    qc.append(problem.oracle.to_gate(label="Oracle\n(lookup, predicate,\nphase, uncompute)"), list(range(lay.num_qubits)))
    qc.append(diffusion_circuit(lay.index.size).to_gate(label="Diffusion"), list(range(lay.index.size)))
    qc.barrier()
    qc.measure(lay.index, creg)
    save(qc, "grover_overview.png", fold=60)

    save(diffusion_circuit(5), "diffusion.png")

    # Toy oracle: first 4 records, department = CS AND eligible
    toy = StudentDatabase(load_database(32).students[:4])
    toy_oracle, _ = build_oracle(toy, Query(department="CS", eligible=True), barriers=True)
    save(toy_oracle, "toy_oracle.png", fold=45)

    pred, _ = predicate_circuit(sc.query, lay)
    save(pred, "predicate_N32.png", fold=40)

    x, s, out = QuantumRegister(2, "gpa"), QuantumRegister(1, "carry"), QuantumRegister(1, "gpa_ok")
    qc = QuantumCircuit(x, s, out)
    append_geq_const(qc, list(x), 2, out[0], list(s))
    save(qc, "comparator_geq.png")

    x, s, out = QuantumRegister(3, "age"), QuantumRegister(2, "carry"), QuantumRegister(1, "age_ok")
    qc = QuantumCircuit(x, s, out)
    append_leq_const(qc, list(x), 22 - 18, out[0], list(s))
    save(qc, "comparator_leq.png")

    full, _ = build_oracle(load_database(32), sc.query, barriers=True)
    (OUT / "oracle_N32_full.txt").write_text(str(full.draw(output="text", fold=200)))
    print("saved figures/circuits/oracle_N32_full.txt")


if __name__ == "__main__":
    main()
