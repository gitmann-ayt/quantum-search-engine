"""Criterion-driven phase oracle, built gate by gate.

The oracle never compares the index with a hard-coded answer. For every basis
state |i> of the index register it

  1. LOOKUP     loads record i's attributes into data qubits (a QROM: one
                multi-controlled "select" per record, then CNOTs);
  2. PREDICATE  evaluates each criterion with reversible logic
                (equality test, constant comparators built from a carry chain);
  3. PHASE      flips the sign when every criterion qubit is 1 (multi-controlled Z);
  4. UNCOMPUTE  runs PREDICATE^-1 and LOOKUP^-1, so every helper qubit returns
                to |0>.

Net effect on the index register:  O|i> = (-1)^f(i) |i>,  helpers unchanged.

Qubit layout (registers are created only when the query needs them):

    idx      n = log2(N)  record index (the search register)
    dept     2            department code          (data)
    gpa      2            GPA band                 (data)
    age      3            age - 18                 (data)
    elig     1            eligibility flag         (data)
    anc      1-2          scratch: lookup "select" qubit and comparator carries
    c_*      1 each       one result qubit per comparison criterion
"""

from __future__ import annotations

from dataclasses import dataclass, field

from qiskit import QuantumCircuit, QuantumRegister

from .database import AGE_MIN, DEPARTMENTS, FIELD_BITS, StudentDatabase
from .query import Query

_REG_NAMES = {"department": "dept", "gpa_band": "gpa", "age": "age", "eligible": "elig"}


@dataclass
class OracleLayout:
    """Registers of an oracle circuit and what each one is for."""

    index: QuantumRegister
    data: dict[str, QuantumRegister]          # field name -> register
    anc: QuantumRegister                      # anc[0] = select qubit, rest = carries
    results: dict[str, QuantumRegister] = field(default_factory=dict)  # criterion -> 1-qubit register

    def registers(self) -> list[QuantumRegister]:
        regs = [self.index, *self.data.values(), self.anc, *self.results.values()]
        return regs

    @property
    def num_qubits(self) -> int:
        return sum(r.size for r in self.registers())


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def _gray_code_order(n_records: int) -> list[int]:
    """Record visiting order where consecutive indices differ in one bit, so the
    lookup needs only one X gate between records."""
    return [g ^ (g >> 1) for g in range(n_records)]


def append_lookup(qc: QuantumCircuit, db: StudentDatabase, layout: OracleLayout) -> None:
    """QROM lookup:  |i>|0...0>  ->  |i>|attributes of record i>.

    For each record i: flip the index qubits where i has a 0 bit (so |i> looks
    like |11..1>), compute select = [index == i] with a multi-controlled X,
    copy the record's 1-bits into the data register with CNOTs, then
    uncompute select. Records whose loaded bits are all zero need no gates.
    A record with a single 1-bit is written with one multi-controlled X directly.
    """
    idx = list(layout.index)
    n = len(idx)
    select = layout.anc[0]
    flipped = 0  # bitmask: index qubits currently inverted by X gates
    all_ones = (1 << n) - 1

    for i in _gray_code_order(db.size):
        targets = []
        for name, reg in layout.data.items():
            value = db[i].field_value(name)
            for b in range(reg.size):
                if (value >> b) & 1:
                    targets.append(reg[b])
        if not targets:
            continue
        want = (~i) & all_ones           # qubits that must be inverted for record i
        for j in range(n):
            if ((flipped ^ want) >> j) & 1:
                qc.x(idx[j])
        flipped = want
        if len(targets) == 1:
            qc.mcx(idx, targets[0])
        else:
            qc.mcx(idx, select)
            for t in targets:
                qc.cx(select, t)
            qc.mcx(idx, select)
    for j in range(n):                   # undo the last inversion
        if (flipped >> j) & 1:
            qc.x(idx[j])


def append_equals(qc: QuantumCircuit, bits, value: int, out) -> None:
    """out ^= [bits == value]   (bits listed least significant first)."""
    zeros = [bits[b] for b in range(len(bits)) if not (value >> b) & 1]
    for q in zeros:
        qc.x(q)
    if len(bits) == 1:
        qc.cx(bits[0], out)
    else:
        qc.mcx(list(bits), out)
    for q in zeros:
        qc.x(q)


def _apply_ops(qc: QuantumCircuit, ops) -> None:
    for name, qubits in ops:
        if name == "x":
            qc.x(*qubits)
        elif name == "cx":
            qc.cx(*qubits)
        elif name == "ccx":
            qc.ccx(*qubits)
        elif name == "const0":
            pass
        else:  # pragma: no cover
            raise ValueError(name)


def append_geq_const(qc: QuantumCircuit, x_bits, c: int, out, scratch) -> None:
    """out ^= [x >= c]  for a k-bit register x and classical constant c.

    x >= c  <=>  x + (2^k - c) produces a carry out of the top bit.
    The carry chain needs k-1 intermediate carries (taken from `scratch`); they
    are uncomputed right after the final carry is written to `out`, so the
    scratch qubits can be reused by the next criterion.
    """
    k = len(x_bits)
    if c <= 0:                     # always true
        qc.x(out)
        return
    if c >= (1 << k):              # always false: leave out = 0
        return
    if len(scratch) < k - 1:
        raise ValueError(f"comparator on {k} bits needs {k - 1} scratch qubits")
    addend = (1 << k) - c
    carries = [*scratch[: k - 1], out]

    # Compute bit by bit, remembering each step's gates.
    step_ops: list[list[tuple]] = []
    carry_in = None
    for i, x in enumerate(x_bits):
        a_i = (addend >> i) & 1
        t = carries[i]
        ops: list[tuple] = []
        if carry_in is None:
            if a_i:
                ops.append(("cx", (x, t)))
                carry_in = t
        elif a_i:
            ops += [("x", (x,)), ("x", (carry_in,)), ("ccx", (x, carry_in, t)),
                    ("x", (t,)), ("x", (x,)), ("x", (carry_in,))]
            carry_in = t
        else:
            ops.append(("ccx", (x, carry_in, t)))
            carry_in = t
        step_ops.append(ops)
        _apply_ops(qc, ops)
    # The final carry always comes from a real qubit: addend >= 1 has a 1-bit at
    # some position <= k-1, and from that position on the carry is a qubit.
    # Uncompute the intermediate carries (steps 0..k-2) in reverse order.
    for ops in reversed(step_ops[:-1]):
        _apply_ops(qc, list(reversed(ops)))


def append_leq_const(qc: QuantumCircuit, x_bits, c: int, out, scratch) -> None:
    """out ^= [x <= c]  using  x <= c  <=>  NOT (x >= c + 1)."""
    append_geq_const(qc, x_bits, c + 1, out, scratch)
    qc.x(out)


def append_diffusion(qc: QuantumCircuit, qubits) -> None:
    """Grover diffusion  D = H X (MCZ) X H  =  I - 2|s><s|  on `qubits`.

    (This equals the textbook 2|s><s| - I up to a global phase of -1, which is
    physically irrelevant.)
    """
    qubits = list(qubits)
    for q in qubits:
        qc.h(q)
    for q in qubits:
        qc.x(q)
    append_mcz(qc, qubits)
    for q in qubits:
        qc.x(q)
    for q in qubits:
        qc.h(q)


def append_mcz(qc: QuantumCircuit, qubits) -> None:
    """Multi-controlled Z: phase -1 on |11...1>. Symmetric in its qubits."""
    qubits = list(qubits)
    if len(qubits) == 1:
        qc.z(qubits[0])
        return
    target = qubits[-1]
    qc.h(target)
    if len(qubits) == 2:
        qc.cx(qubits[0], target)
    else:
        qc.mcx(qubits[:-1], target)
    qc.h(target)


# ---------------------------------------------------------------------------
# The oracle
# ---------------------------------------------------------------------------
def make_layout(db: StudentDatabase, query: Query) -> OracleLayout:
    index = QuantumRegister(db.num_index_qubits, "idx")
    data = {f: QuantumRegister(FIELD_BITS[f], _REG_NAMES[f]) for f in query.required_fields()}

    # scratch: the lookup select qubit, which comparators reuse for their carries
    comparator_widths = []
    if query.min_gpa is not None:
        comparator_widths.append(FIELD_BITS["gpa_band"])
    if query.min_age is not None:
        comparator_widths.append(FIELD_BITS["age"])
    if query.max_age is not None:
        comparator_widths.append(FIELD_BITS["age"])
    n_scratch = max([1] + [w - 1 for w in comparator_widths])
    anc = QuantumRegister(n_scratch, "anc")

    results = {}
    for crit in ("department", "min_gpa", "min_age", "max_age"):
        if getattr(query, crit) is not None:
            results[crit] = QuantumRegister(1, f"c_{crit}")
    return OracleLayout(index, data, anc, results)


def predicate_circuit(query: Query, layout: OracleLayout) -> tuple[QuantumCircuit, list]:
    """Reversible evaluation of every criterion. Returns the circuit and the
    list of qubits that hold a 1 exactly when their criterion is satisfied."""
    qc = QuantumCircuit(*layout.registers(), name="predicate")
    criterion_qubits = []

    if query.department is not None:
        out = layout.results["department"][0]
        append_equals(qc, list(layout.data["department"]), DEPARTMENTS.index(query.department), out)
        criterion_qubits.append(out)

    if query.min_gpa is not None:
        out = layout.results["min_gpa"][0]
        append_geq_const(qc, list(layout.data["gpa_band"]), query.min_gpa_band(), out, list(layout.anc))
        criterion_qubits.append(out)

    if query.min_age is not None:
        out = layout.results["min_age"][0]
        append_geq_const(qc, list(layout.data["age"]), query.min_age - AGE_MIN, out, list(layout.anc))
        criterion_qubits.append(out)

    if query.max_age is not None:
        out = layout.results["max_age"][0]
        append_leq_const(qc, list(layout.data["age"]), query.max_age - AGE_MIN, out, list(layout.anc))
        criterion_qubits.append(out)

    if query.eligible is not None:
        bit = layout.data["eligible"][0]
        if not query.eligible:
            qc.x(bit)              # criterion "not eligible": invert, use the bit itself
        criterion_qubits.append(bit)

    return qc, criterion_qubits


def lookup_circuit(db: StudentDatabase, layout: OracleLayout) -> QuantumCircuit:
    qc = QuantumCircuit(*layout.registers(), name="lookup")
    append_lookup(qc, db, layout)
    return qc


def build_oracle(db: StudentDatabase, query: Query, barriers: bool = False) -> tuple[QuantumCircuit, OracleLayout]:
    """Phase oracle  O|i>|0> = (-1)^f(i) |i>|0>  for the given query.

    Set barriers=True only for drawing; a circuit with barriers cannot be
    turned into a gate.
    """
    layout = make_layout(db, query)
    lookup = lookup_circuit(db, layout)
    predicate, criterion_qubits = predicate_circuit(query, layout)

    qc = QuantumCircuit(*layout.registers(), name="oracle")
    qc.compose(lookup, inplace=True)
    if barriers:
        qc.barrier()
    qc.compose(predicate, inplace=True)
    if barriers:
        qc.barrier()
    append_mcz(qc, criterion_qubits)
    if barriers:
        qc.barrier()
    qc.compose(predicate.inverse(), inplace=True)
    if barriers:
        qc.barrier()
    qc.compose(lookup.inverse(), inplace=True)
    return qc, layout
