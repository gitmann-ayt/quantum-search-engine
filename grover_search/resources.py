"""Resource analysis: qubits, depth, gate counts (logical and transpiled), runtime."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from qiskit import QuantumCircuit, transpile

# A typical hardware basis (IBM-style). Multi-controlled gates are decomposed
# into these, which is what the "transpiled" columns count.
HARDWARE_BASIS = ["cx", "rz", "sx", "x"]


@dataclass
class CircuitResources:
    label: str
    qubits: int
    depth: int
    size: int
    two_qubit_or_more: int
    gate_counts: dict

    def as_row(self) -> dict:
        row = asdict(self)
        row["gate_counts"] = ", ".join(f"{k}: {v}" for k, v in sorted(self.gate_counts.items()))
        return row


def _strip_non_gates(qc: QuantumCircuit) -> QuantumCircuit:
    out = qc.copy()
    out.remove_final_measurements(inplace=True)
    return out


def logical_resources(qc: QuantumCircuit, label: str) -> CircuitResources:
    """Counts of the circuit exactly as we built it (multi-controlled X kept whole)."""
    circ = _strip_non_gates(qc)
    counts = {str(k): int(v) for k, v in circ.count_ops().items() if k != "barrier"}
    multi = sum(1 for inst in circ.data if inst.operation.num_qubits >= 2)
    return CircuitResources(label, circ.num_qubits, circ.depth(), sum(counts.values()), multi, counts)


def transpiled_resources(qc: QuantumCircuit, label: str, optimization_level: int = 1) -> CircuitResources:
    """Counts after decomposing to the hardware basis HARDWARE_BASIS."""
    circ = _strip_non_gates(qc)
    t = transpile(circ, basis_gates=HARDWARE_BASIS, optimization_level=optimization_level, seed_transpiler=0)
    counts = {str(k): int(v) for k, v in t.count_ops().items() if k != "barrier"}
    multi = int(counts.get("cx", 0))
    return CircuitResources(label, t.num_qubits, t.depth(), sum(counts.values()), multi, counts)
