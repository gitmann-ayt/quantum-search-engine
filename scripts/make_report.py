"""Build the technical report (report/CS420_Grover_Search_Report.docx) from the
saved results and figures. Run scripts/run_experiments.py and
scripts/draw_circuits.py first (run_all.py does everything in order).

    python scripts/make_report.py
"""

from __future__ import annotations

import csv
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from grover_search.database import FIELD_BITS, load_database  # noqa: E402
from grover_search.scenarios import SCENARIOS  # noqa: E402

RESULTS, FIGURES, CIRCUITS = ROOT / "results", ROOT / "figures", ROOT / "figures" / "circuits"
OUT = ROOT / "report" / "CS420_Grover_Search_Report.docx"
ACCENT = RGBColor(0x1F, 0x3A, 0x5F)


# ----------------------------------------------------------------------------- data
def read_csv(name: str) -> list[dict]:
    path = RESULTS / name
    if not path.exists():
        raise SystemExit(f"missing {path}: run scripts/run_experiments.py first")
    with path.open() as f:
        return list(csv.DictReader(f))


def test_summary() -> str | None:
    path = RESULTS / "test_report.txt"
    if not path.exists():
        return None
    text = path.read_text()
    m = re.findall(r"(\d+ passed[^\n=]*)", text)
    return m[-1].strip() if m else None


# ----------------------------------------------------------------------------- schematic
def draw_oracle_schematic(path: Path) -> None:
    """Block diagram of the oracle: compute, phase, uncompute."""
    fig, ax = plt.subplots(figsize=(10, 3.1))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.1)
    ax.axis("off")
    blocks = [
        (0.2, "LOOKUP\n(QROM)", "|i⟩|0⟩ → |i⟩|record i⟩", "#dbe8f6"),
        (2.15, "PREDICATE", "criterion qubits\n= 1 if satisfied", "#e3f1e3"),
        (4.1, "PHASE", "MCZ: −1 if all\ncriteria are 1", "#f8e1d6"),
        (6.05, "PREDICATE⁻¹", "criterion qubits\nback to 0", "#e3f1e3"),
        (8.0, "LOOKUP⁻¹", "data qubits\nback to 0", "#dbe8f6"),
    ]
    for x, title, sub, color in blocks:
        ax.add_patch(FancyBboxPatch((x, 1.05), 1.75, 1.35, boxstyle="round,pad=0.03,rounding_size=0.08",
                                    fc=color, ec="#2d3748", lw=0.9))
        ax.text(x + 0.875, 2.05, title, ha="center", va="center", fontsize=9.5, weight="bold")
        ax.text(x + 0.875, 1.45, sub, ha="center", va="center", fontsize=7.6)
    for x in (1.95, 3.9, 5.85, 7.8):
        ax.add_patch(FancyArrowPatch((x, 1.72), (x + 0.2, 1.72), arrowstyle="-|>", mutation_scale=10, color="#2d3748"))
    ax.text(5.0, 2.8, r"$O\,|i\rangle|0\ldots0\rangle \;=\; (-1)^{f(i)}\,|i\rangle|0\ldots0\rangle$", ha="center", fontsize=12)
    ax.text(5.0, 0.55, "Compute  →  kick back the phase  →  uncompute: every helper qubit ends in |0⟩, "
            "so the oracle acts only on the index register.", ha="center", fontsize=8.3, color="#4a5568")
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- docx helpers
def set_cell_bg(cell, hex_color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


class Report:
    def __init__(self):
        self.doc = Document()
        sec = self.doc.sections[0]
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        for side in ("left_margin", "right_margin"):
            setattr(sec, side, Cm(2.2))
        sec.top_margin = sec.bottom_margin = Cm(2.0)
        normal = self.doc.styles["Normal"]
        normal.font.name = "Calibri"
        normal.font.size = Pt(11)
        normal.paragraph_format.space_after = Pt(6)
        normal.paragraph_format.line_spacing = 1.12
        for lvl, size in ((1, 15), (2, 12.5), (3, 11.5)):
            st = self.doc.styles[f"Heading {lvl}"]
            st.font.name = "Calibri"
            st.font.size = Pt(size)
            st.font.bold = True
            st.font.color.rgb = ACCENT
            st.paragraph_format.space_before = Pt(14 if lvl == 1 else 10)
            st.paragraph_format.space_after = Pt(5)
            st.paragraph_format.keep_with_next = True
        self.fig_no = 0
        self.tab_no = 0

    def h(self, text, level=1):
        self.doc.add_heading(text, level=level)

    def p(self, text="", bold_prefix: str | None = None, italic=False, size=None, align=None):
        para = self.doc.add_paragraph()
        if bold_prefix:
            r = para.add_run(bold_prefix)
            r.bold = True
        self._rich(para, text, italic=italic, size=size)
        if align == "center":
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        return para

    @staticmethod
    def _rich(para, text, italic=False, size=None):
        """Supports **bold** spans inside text."""
        for i, part in enumerate(re.split(r"\*\*", text)):
            if not part:
                continue
            r = para.add_run(part)
            r.bold = i % 2 == 1
            r.italic = italic
            if size:
                r.font.size = Pt(size)

    def bullets(self, items):
        for it in items:
            para = self.doc.add_paragraph(style="List Bullet")
            self._rich(para, it)

    def numbered(self, items):
        for it in items:
            para = self.doc.add_paragraph(style="List Number")
            self._rich(para, it)

    def eq(self, text):
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = para.add_run(text)
        r.font.name = "Cambria"
        r.font.size = Pt(11.5)
        para.paragraph_format.space_before = Pt(2)
        para.paragraph_format.space_after = Pt(8)

    def code(self, text):
        for line in text.strip("\n").split("\n"):
            para = self.doc.add_paragraph()
            para.paragraph_format.space_after = Pt(0)
            para.paragraph_format.left_indent = Cm(0.6)
            r = para.add_run(line if line else " ")
            r.font.name = "Courier New"
            r.font.size = Pt(9)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    def figure(self, path: Path, caption: str, width_cm=16.0):
        self.fig_no += 1
        if path.exists():
            self.doc.add_picture(str(path), width=Cm(width_cm))
            self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        else:
            self.p(f"[Figure missing: {path.relative_to(ROOT)}. Run run_all.py with Qiskit installed.]", italic=True)
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(f"Figure {self.fig_no}. ")
        r.bold = True
        r.font.size = Pt(9.5)
        r2 = cap.add_run(caption)
        r2.font.size = Pt(9.5)
        r2.italic = True
        return self.fig_no

    def table(self, header, rows, caption=None, widths=None, font=9):
        if caption:
            self.tab_no += 1
            cap = self.doc.add_paragraph()
            r = cap.add_run(f"Table {self.tab_no}. ")
            r.bold = True
            r.font.size = Pt(9.5)
            r2 = cap.add_run(caption)
            r2.font.size = Pt(9.5)
            r2.italic = True
            cap.paragraph_format.keep_with_next = True
        t = self.doc.add_table(rows=1, cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, text in enumerate(header):
            cell = t.rows[0].cells[i]
            cell.text = ""
            run = cell.paragraphs[0].add_run(str(text))
            run.bold = True
            run.font.size = Pt(font)
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            set_cell_bg(cell, "1F3A5F")
        for ri, row in enumerate(rows):
            cells = t.add_row().cells
            for i, text in enumerate(row):
                cells[i].text = ""
                run = cells[i].paragraphs[0].add_run(str(text))
                run.font.size = Pt(font)
                if ri % 2 == 1:
                    set_cell_bg(cells[i], "EEF2F7")
        if widths:
            t.autofit = False
            for i, w in enumerate(widths):
                t.columns[i].width = Cm(w)
            for row in t.rows:
                for i, w in enumerate(widths):
                    row.cells[i].width = Cm(w)
        for ri, row in enumerate(t.rows):
            tr_pr = row._tr.get_or_add_trPr()
            tr_pr.append(OxmlElement("w:cantSplit"))
            if ri == 0:
                tr_pr.append(OxmlElement("w:tblHeader"))
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)
        return t

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(path))


# ----------------------------------------------------------------------------- content
def build():
    e1 = read_csv("success_vs_iterations.csv")
    e3 = read_csv("success_vs_size.csv")
    e4 = read_csv("query_comparison.csv")
    e5 = read_csv("resources.csv")
    e6 = read_csv("oracle_scaling.csv")
    draw_oracle_schematic(FIGURES / "oracle_schematic.png")
    tests = test_summary()
    env_path = RESULTS / "environment.txt"
    env = env_path.read_text().strip().replace("\n", ", ") if env_path.exists() else "unknown"
    preview = "devshim" in env
    transpiled_ok = all(r["transpiled_depth"] != "n/a" for r in e5)

    R = Report()
    d = R.doc

    # ---------------------------------------------------------------- title
    t = d.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t.paragraph_format.space_before = Pt(60)
    r = t.add_run("Quantum Search Engine for a Multi-Criteria Database")
    r.bold = True
    r.font.size = Pt(22)
    r.font.color.rgb = ACCENT
    R.p("Grover's algorithm with a criterion-driven phase oracle", align="center", italic=True, size=13)
    R.p("CS 420 Introduction to Quantum Computing, Design Project 1", align="center", size=11.5)
    R.p("")
    R.p("Group members: ______________________   ______________________", align="center")
    R.p("______________________   ______________________", align="center")
    R.p("Platform: Python, Qiskit, Qiskit Aer (statevector and shot-based simulation)", align="center", size=10)
    R.p(f"Results generated with: {env}", align="center", size=9, italic=True)
    if preview:
        warn = R.p("PREVIEW: these results were produced by a NumPy verification simulator, not by Qiskit. "
                   "Run  python run_all.py  with Qiskit installed to regenerate every result, figure and table "
                   "before submitting.", align="center", size=10)
        for run in warn.runs:
            run.bold = True
            run.font.color.rgb = RGBColor(0xC0, 0x1E, 0x1E)
    d.add_page_break()

    # ---------------------------------------------------------------- abstract
    R.h("Abstract")
    one = next(r for r in e4 if r["N"] == "32" and r["M"] == "1")
    R.p(
        "We built a quantum search engine that finds students who satisfy several conditions at once "
        "(department, GPA, age range and eligibility) in a database of 16 or 32 records. The oracle does not "
        "compare the index with a known answer: it loads each record's attributes with a reversible lookup "
        "circuit (QROM), evaluates every criterion with reversible logic (an equality test and carry-chain "
        "comparators against constants), flips the phase of records that satisfy all criteria, and then "
        "uncomputes every helper qubit. The phase oracle and the diffusion operator are written gate by gate; "
        "no built-in Grover solver is used. Simulated success probabilities agree with the theory "
        "sin²((2k+1)θ) for every tested case, and every helper qubit returns to |0⟩. For one match among 32 "
        f"records, {one['grover_k_opt']} Grover iterations give a success probability of "
        f"{float(one['grover_P_success']):.4f}, against {one['classical_expected']} expected checks for a "
        "classical scan. Because the number of matches is unknown in practice, the engine uses the "
        "randomized BBHT schedule and verifies every candidate classically, so it never reports a record that "
        "does not match; with zero matches it correctly answers that nothing was found. We also show where the "
        "speed-up lives: Grover reduces the number of oracle queries, but loading classical data costs O(N) "
        "gates per query, so the total gate count does not beat a classical scan at this size."
    )

    # ---------------------------------------------------------------- 1 formulation
    R.h("1. Problem formulation and mathematics")
    R.h("1.1 The database", 2)
    R.p(
        "The database holds N = 2ⁿ student records (N = 16 or 32, so n = 4 or 5 index qubits). It is generated "
        "with a fixed random seed (420) and saved to data/students_16.csv and data/students_32.csv, so every run "
        "uses the same records; the 16-record database is the first 16 records of the 32-record one. Each "
        "attribute is stored in a fixed number of qubits:"
    )
    R.table(
        ["Attribute", "Values", "Qubits", "Encoding"],
        [
            ["department", "CS, EE, Math, Physics", FIELD_BITS["department"], "index 0..3"],
            ["GPA", "2.00 to 4.00", FIELD_BITS["gpa_band"], "band 0: <2.5, 1: 2.5–2.99, 2: 3.0–3.49, 3: ≥3.5"],
            ["age", "18 to 25", FIELD_BITS["age"], "age − 18 (0..7)"],
            ["eligible", "yes / no", FIELD_BITS["eligible"], "1 = eligible"],
        ],
        caption="Attribute encoding.",
        widths=[2.6, 3.6, 1.6, 8.0],
    )
    R.p(
        "GPA thresholds in a query are restricted to 2.5, 3.0 and 3.5, the band edges, so the quantum test "
        "“band ≥ b” is exactly equivalent to the classical test “GPA ≥ threshold” (this equivalence is checked "
        "by a unit test)."
    )
    R.h("1.2 The search function", 2)
    R.p("A query is a conjunction of up to five criteria (at least three in every experiment):")
    R.eq("f(x) = [dept = d] ∧ [GPA ≥ g] ∧ [age ≥ aₘᵢₙ] ∧ [age ≤ aₘₐₓ] ∧ [eligible = e]")
    R.p("f(x) = 1 if record x satisfies all active criteria, otherwise f(x) = 0. M = |{x : f(x) = 1}| is the "
        "number of matching records.")
    R.h("1.3 Grover's algorithm", 2)
    R.p("Start from the uniform superposition over all record indices and repeat the Grover operator G = D·O:")
    R.eq("|s⟩ = (H ⊗ H ⊗ … ⊗ H) |00…0⟩ = (1/√N) Σₓ |x⟩")
    R.eq("O |x⟩ = (−1)ᶠ⁽ˣ⁾ |x⟩          D = 2|s⟩⟨s| − I")
    R.p(
        "Write |s⟩ = cos θ |β⟩ + sin θ |α⟩, where |α⟩ is the uniform superposition of the M matches, |β⟩ that of "
        "the N − M non-matches, and sin θ = √(M/N). Each application of G rotates the state by 2θ towards |α⟩, so "
        "after k iterations"
    )
    R.eq("P(k) = sin²((2k + 1)θ),        k_opt ≈ π/(4θ) − 1/2 ≈ (π/4)·√(N/M)")
    R.p(
        "We take k_opt as the best integer k in 0 ≤ k ≤ π/(4θ), the first peak. Iterating past it overshoots and "
        "the success probability falls again (Figure 4). A classical scan of records in random order needs on "
        "average (N + 1)/(M + 1) checks and N − M + 1 in the worst case; Grover needs about (π/4)√(N/M) oracle "
        "queries."
    )
    R.h("1.4 Special cases", 2)
    R.bullets([
        "**M = 0.** The oracle is the identity, so G only reflects the state about |s⟩ and the measurement stays "
        "uniform for every k. Grover cannot identify a record that does not exist. Our engine therefore checks "
        "every measured candidate classically and, when the query budget is used up without a verified match, "
        "reports that no record matches.",
        "**Unknown M.** k_opt depends on M, which a real search engine does not know. We use the randomized "
        "exponential schedule of Boyer, Brassard, Høyer and Tapp (BBHT): choose j uniformly from {0, …, ⌈m⌉ − 1}, "
        "run j Grover iterations, measure and verify; if the candidate fails, set m ← min(6m/5, √N). Its expected "
        "cost is O(√(N/M)) oracle queries. We stop after a budget of ⌈9√N⌉ queries, twice the BBHT bound of "
        "(9/2)√(N/M) for M = 1.",
        "**M > N/2.** Then θ > π/4 and one iteration already overshoots; measuring the uniform state (k = 0) "
        "succeeds with probability M/N > 1/2, so k_opt = 0.",
    ])

    # ---------------------------------------------------------------- 2 design
    R.h("2. Quantum circuit and oracle design")
    R.p(
        "The phase oracle computes f(x) from the record's attributes. It has five stages (Figure 1): load the "
        "attributes, evaluate the criteria, apply the phase, then undo the evaluation and the load. Running "
        "the first two stages in reverse at the end is essential: if any helper qubit were left entangled "
        "with the index register, the interference that Grover relies on would be destroyed."
    )
    R.figure(FIGURES / "oracle_schematic.png", "Oracle architecture: compute, phase kick-back, uncompute.")

    R.h("2.1 Qubit layout", 2)
    sc1 = next(s for s in SCENARIOS if s.size == 32 and s.num_matches == 1)
    R.p(f"For the main query ({sc1.query.describe()}) with N = 32 the circuit uses:")
    R.table(
        ["Register", "Qubits", "Role"],
        [
            ["idx", "5", "record index: the search register"],
            ["dept, gpa, age, elig", "2 + 2 + 3 + 1", "attributes of the record being looked up (data)"],
            ["anc", "1–2", "anc[0]: lookup select qubit; reused by the comparators as carry qubits"],
            ["c_department, c_min_gpa, c_max_age", "1 each", "result of each comparison criterion"],
        ],
        caption="Registers. Only attributes used by the query are loaded; eligibility needs no result qubit.",
        widths=[5.0, 2.5, 8.5],
    )
    R.p(
        "Helper qubits are shared wherever their lifetimes do not overlap: the lookup's select qubit is free "
        "again before the predicate starts, so the comparators reuse it as a carry qubit, and each comparator "
        "uncomputes its own carries so the next one can reuse them. This keeps the main query at 18 qubits; a "
        "query using all five criteria needs 19."
    )

    R.h("2.2 Lookup (QROM)", 2)
    R.p(
        "For every record i whose loaded attribute bits are not all zero: invert the index qubits where i has a "
        "0 bit, so that |i⟩ looks like |11…1⟩; set the select qubit with a multi-controlled X; copy the record's "
        "1-bits into the data register with CNOTs; reset the select qubit; and restore the inversions. A record "
        "with only one 1-bit is written with a single multi-controlled X instead. Records are visited in Gray-code "
        "order (0, 1, 3, 2, 6, …), where consecutive indices differ in one bit, so only one X gate is needed "
        "between records. The data are the database itself: the same circuit serves any query on the same "
        "attributes."
    )
    R.figure(CIRCUITS / "toy_oracle.png",
             "Complete oracle for a 4-record toy database and the query department = CS AND eligible. "
             "Dashed lines separate lookup | predicate | phase (H–CX–H = CZ) | predicate⁻¹ | lookup⁻¹.")

    R.h("2.3 Predicate: equality test and constant comparators", 2)
    R.p(
        "**Equality** dept = d: X gates on the bits where d has a 0, a Toffoli onto the result qubit, then the "
        "same X gates again."
    )
    R.p(
        "**Comparator** x ≥ c for a k-bit register x and a classical constant c (used for GPA ≥ g and age ≥ a): "
        "x ≥ c exactly when x + (2ᵏ − c) carries out of the top bit. With a = 2ᵏ − c and cᵢ the carry into bit i:"
    )
    R.eq("c₀ = 0;     cᵢ₊₁ = xᵢ ∧ cᵢ  if aᵢ = 0;     cᵢ₊₁ = xᵢ ∨ cᵢ  if aᵢ = 1;     [x ≥ c] = cₖ")
    R.p(
        "AND is a Toffoli; OR is built by De Morgan (invert both inputs, Toffoli, invert the output and the "
        "inputs). Constant-zero carries are tracked classically and cost no gates. The last carry is written to "
        "the result qubit and the intermediate carries are uncomputed immediately. **x ≤ c** is computed as "
        "NOT(x ≥ c + 1). The edge cases c ≤ 0 (always true) and c ≥ 2ᵏ (always false) are handled explicitly. "
        "Every comparator was tested exhaustively for every input and every constant."
    )
    R.figure(CIRCUITS / "comparator_leq.png",
             "Comparator age ≤ 22, i.e. (age − 18) ≤ 4 on 3 qubits: carries of x + 3, top carry negated. "
             "Intermediate carries are uncomputed.", width_cm=11)
    R.figure(CIRCUITS / "predicate_N32.png", f"Predicate for the query {sc1.query.describe()}.")

    R.h("2.4 Phase and diffusion", 2)
    R.p(
        "The phase stage is a multi-controlled Z on the criterion qubits (H on the last one, multi-controlled X, "
        "H). It gives the phase −1 exactly when every criterion holds. The diffusion operator applies H and then X "
        "to every index qubit, a multi-controlled Z, and then X and H again. It equals I − 2|s⟩⟨s| = −(2|s⟩⟨s| − I): the textbook "
        "operator up to a global phase of −1, which has no observable effect. A unit test compares its "
        "unitary with I − 2|s⟩⟨s| for n = 2 to 5."
    )
    R.figure(CIRCUITS / "diffusion.png", "Diffusion operator on the 5 index qubits.", width_cm=12)
    R.figure(CIRCUITS / "grover_overview.png", "One Grover iteration for N = 32, with the oracle and diffusion as blocks.", width_cm=10)

    # ---------------------------------------------------------------- 3 implementation
    R.h("3. Implementation and verification")
    R.p("The code is a Python package (grover_search) plus scripts, a command-line tool and a Streamlit demo app.")
    R.table(
        ["File", "Contents"],
        [
            ["grover_search/database.py", "reproducible database generator, CSV I/O, attribute encoding"],
            ["grover_search/query.py", "Query class, classical predicate f(x) (the ground truth)"],
            ["grover_search/oracle.py", "QROM lookup, equality test, comparators, MCZ, phase oracle, diffusion"],
            ["grover_search/grover.py", "Grover circuit assembly, theory formulas, optimal k"],
            ["grover_search/simulate.py", "Aer statevector and shot-based execution"],
            ["grover_search/search.py", "BBHT search for unknown M with classical verification"],
            ["grover_search/classical.py", "classical linear-scan baseline"],
            ["grover_search/resources.py", "qubits, depth, gate counts (logical and transpiled)"],
            ["tests/", "pytest suite (gate-level and end-to-end checks)"],
            ["scripts/", "database generation, experiments, circuit drawings, this report"],
            ["app.py, python -m grover_search", "interactive demo and command-line search tool"],
        ],
        caption="Project structure.",
        widths=[5.5, 10.5],
    )
    R.p("Verification covers every layer:")
    R.bullets([
        "**Comparators and equality:** exhaustive over every input value and every constant (including the "
        "always-true and always-false edges) for 1-, 2- and 3-bit registers; input preserved, scratch qubits "
        "returned to |0⟩.",
        "**Lookup:** for each of the 16 and 32 records, the data register holds exactly that record's encoded "
        "attributes and the select qubit is clean.",
        "**Full oracle:** for every scenario, a superposition with a different random phase on every index state "
        "is passed through the oracle; the output must be the same state with −1 on exactly the matching "
        "records, and zero amplitude on any state with a helper qubit set. Distinct phases make the test detect "
        "permutations, not only sign errors. For N = 16 the oracle is also checked on all 16 basis states one "
        "by one.",
        "**No hard-coding:** four queries on the same database must flip four different sets of records, each "
        "equal to the classical answer. A test also checks that no Qiskit Grover class is used.",
        "**Diffusion:** its unitary is compared with I − 2|s⟩⟨s|.",
        "**Grover:** exact success probabilities match sin²((2k+1)θ) to 10⁻⁹; with M = 0 the output is uniform "
        "for every k; shot-based runs find the match.",
        "**Search engine:** BBHT always returns a verified match when one exists (15 seeds per scenario) and "
        "never reports a match when none exists.",
    ])
    if tests:
        R.p(f"Result of the test suite on the final code: **{tests}**.")
    else:
        R.p("Run pytest (or run_all.py) to record the test results here.", italic=True)

    # ---------------------------------------------------------------- 4 experiments
    R.h("4. Experimental analysis")
    R.h("4.1 Success probability vs iteration count", 2)
    R.figure(FIGURES / "success_vs_iterations.png",
             "Exact statevector simulation (dots) against sin²((2k+1)θ) (lines) for N = 16 and 32 with M = 1, 2, 4.")
    max_dev = max(abs(float(r["simulated"]) - float(r["theory"])) for r in e1)
    max_leak = max(float(r["helper_leakage"]) for r in e1)
    R.p(
        f"All {len(e1)} simulated points agree with the theory: the largest difference is {max_dev:.1e} and the "
        f"largest probability left on helper qubits is {max_leak:.1e}, both at floating-point precision. The "
        "curves show the characteristic overshoot: for N = 32 and M = 1 the probability peaks at k = 4 and has "
        "almost vanished again by k ≈ 8. More matches mean a larger θ, so fewer iterations and a faster "
        "oscillation."
    )
    R.h("4.2 Measured distributions: zero, one and multiple matches", 2)
    R.figure(FIGURES / "distributions_N32.png",
             "2048-shot histograms at k_opt for N = 32. Orange bars are matching records. With zero matches "
             "the histogram stays flat.")
    R.p(
        "With one, two or four matches the probability concentrates on the matching records, which are equally "
        "likely among themselves. With eight matches (M/N = 1/4, θ = π/6) one iteration gives probability "
        "sin²(π/2) = 1. With zero matches every record is measured about 1/32 of the time, as predicted. "
        "This is why the engine verifies before answering."
    )
    R.h("4.3 Success vs database size", 2)
    R.table(
        ["N", "Query (M = 1)", "Qubits", "k_opt", "P theory", "P simulated", "Classical expected"],
        [[r["N"], r["query"], r["qubits"], r["k_opt"], r["theory"], r["simulated"], r["classical_expected_queries"]] for r in e3],
        caption="Success at the optimal iteration count for growing N (one matching record).",
        widths=[1.0, 7.0, 1.4, 1.3, 1.8, 2.0, 2.1], font=8.5,
    )
    R.figure(FIGURES / "queries_vs_size.png", "Oracle queries needed: classical (N+1)/2 vs Grover k_opt.", width_cm=11)
    R.p(
        "k_opt grows like √N (2, 3, 4, 6 for N = 8 to 64) while the classical expectation grows like N/2. "
        "The success probability at k_opt stays above 0.94 because k must be an integer; it is not a decreasing "
        "trend."
    )

    # ---------------------------------------------------------------- 5 comparison
    R.h("5. Classical comparison and resources")
    R.h("5.1 Oracle queries", 2)
    rows = []
    for r in e4:
        rows.append([r["N"], r["M"], r["classical_expected"], r["classical_measured_avg"], r["classical_worst"],
                     r["grover_k_opt"], r["grover_P_success"], r["bbht_avg_oracle_calls"],
                     r["bbht_avg_classical_checks"], r["bbht_found_rate"]])
    R.table(
        ["N", "M", "Classical expected", "Classical measured", "Classical worst", "Grover k_opt", "P(k_opt)",
         "BBHT oracle calls", "BBHT checks", "BBHT found"],
        rows,
        caption=f"Queries to find one matching record. Classical figures are averaged over 4000 random orders; "
                f"BBHT figures over {e4[0]['trials']} runs per row.",
        font=8,
    )
    R.figure(FIGURES / "query_comparison.png", "Oracle queries: classical scan vs Grover with M known vs BBHT with M unknown.")
    known = [r for r in e4 if r["M"] in ("1", "2", "4")]
    kmin, kmax = min(int(r["grover_k_opt"]) for r in known), max(int(r["grover_k_opt"]) for r in known)
    cmin = min(float(r["classical_expected"]) for r in known)
    cmax = max(float(r["classical_expected"]) for r in known)
    b1 = next(r for r in e4 if r["N"] == "32" and r["M"] == "1")
    b0 = next(r for r in e4 if r["N"] == "32" and r["M"] == "0")
    b1_total = float(b1["bbht_avg_oracle_calls"]) + float(b1["bbht_avg_classical_checks"])
    b0_total = float(b0["bbht_avg_oracle_calls"]) + float(b0["bbht_avg_classical_checks"])
    fp = sum(int(r["bbht_false_positives"]) for r in e4)
    R.p(
        f"With M known (M = 1, 2, 4), Grover needs {kmin} to {kmax} oracle queries and succeeds with probability "
        f"0.95 to 1, where a classical scan expects {cmin:g} to {cmax:g} checks. When M is unknown, BBHT starts "
        "with short runs and lengthens them only after failures. For N = 32 and M = 1 it used on average "
        f"{float(b1['bbht_avg_oracle_calls']):.2f} oracle calls and {float(b1['bbht_avg_classical_checks']):.2f} "
        f"classical verifications, {b1_total:.1f} evaluations of f in total, against {b1['classical_expected']} for a "
        "classical scan. Its average number of oracle calls can fall below k_opt because many runs succeed early "
        "with a few iterations at moderate probability; the price is more measurements and verifications, which is "
        "why both columns are reported."
    )
    R.p(
        f"Proving that nothing matches is the expensive case. With M = 0 the engine must use its whole budget: for "
        f"N = 32 that was {float(b0['bbht_avg_oracle_calls']):.1f} oracle calls and "
        f"{float(b0['bbht_avg_classical_checks']):.1f} checks ({b0_total:.0f} in total), more than the 32 checks a "
        "classical scan needs to rule out every record. At N = 16 and 32 the constant factors are still comparable "
        "to the classical cost; the √N advantage only becomes decisive for larger databases. "
        f"Across all runs BBHT reported {fp} false positives: every returned record was verified, and every "
        "zero-match query ended with “no match”."
    )
    R.h("5.2 Circuit resources", 2)
    res_rows = []
    for r in e5:
        res_rows.append([r["N"], r["circuit"], r["qubits"], r["logical_depth"], r["logical_gates"],
                         r["transpiled_depth"], r["transpiled_cx"], r["statevector_runtime_s"] or "–",
                         r["shots_runtime_s"] or "–"])
    R.table(
        ["N", "Circuit", "Qubits", "Depth", "Gates", "Depth (transp.)", "CX (transp.)", "Statevector s", "2048 shots s"],
        res_rows,
        caption="Logical counts treat a multi-controlled X as one gate; transpiled counts decompose everything to "
                "{cx, rz, sx, x} (optimization level 1). Runtimes are wall-clock times on our machine "
                f"({env}).",
        font=8,
    )
    if not transpiled_ok:
        R.p("[Transpiled columns show n/a: they are filled in when run_all.py is run with Qiskit installed.]", italic=True)
    for r in e5:
        if r["circuit"] == "oracle" and r["N"] == "32":
            R.p(f"Logical gate mix of the N = 32 oracle: {r['logical_gate_counts']}.")
    R.h("5.3 Where the speed-up is, and where it is not", 2)
    R.figure(FIGURES / "oracle_scaling.png", "Gates per oracle call grow linearly with N (log–log scale).", width_cm=11)
    R.p(
        "Grover's advantage is in **query complexity**: O(√N) oracle calls instead of O(N). Our oracle must load "
        "classical data, and the QROM visits every record, so one oracle call costs O(N) gates (Figure "
        f"{R.fig_no}, Table {R.tab_no + 1}). The total gate count is therefore O(N√N), more than the O(N) record "
        "checks of a classical scan. A practical quantum advantage needs an oracle that is cheap to evaluate "
        "(a predicate computed from x rather than looked up) or quantum-accessible memory (QRAM) with "
        "polylogarithmic access. Our design isolates the data-loading cost in one module, which makes this "
        "trade-off easy to measure."
    )
    R.table(
        ["N", "Qubits", "Oracle gates (logical)", "Multi-qubit gates", "CX per oracle (transp.)", "k_opt (M=1)", "Total CX for k_opt"],
        [[r["N"], r["qubits"], r["oracle_logical_gates"], r["oracle_mcx_like"], r["oracle_transpiled_cx"],
          r["k_opt_M1"], r["grover_total_cx_k_opt"]] for r in e6],
        caption="Oracle cost for the query department = CS AND GPA ≥ 3.0 AND age ≤ 22 AND eligible.",
        font=8.5,
    )

    # ---------------------------------------------------------------- 6 assumptions
    R.h("6. Assumptions and simulator limitations")
    R.bullets([
        "All results come from noiseless simulation (Qiskit Aer). Real hardware would add gate errors; the "
        "transpiled oracle contains hundreds of CX gates, far beyond what current devices execute reliably.",
        "Statevector simulation needs 2^q complex amplitudes for q qubits: at most 2¹⁹ here, which is easy on a "
        "laptop. Practical limits are about 30 qubits.",
        "The database must have N = 2ⁿ records. Smaller databases could be padded with records that never match.",
        "Attributes are discretised (GPA bands, ages 18–25), and GPA thresholds are band edges.",
        "In BBHT, a measurement for j iterations is drawn from the exact simulated output distribution, which "
        "is statistically identical to a one-shot run; histograms use real shot-based runs.",
        "“M known” results use the classical ground truth only to pick k for analysis; the search engine itself "
        "never uses it.",
        "A query budget can only bound, not exclude, the chance of missing an existing match; "
        + (f"empirically BBHT found a match in every one of its runs with M ≥ 1 (Table 5)."
           if all(float(r["bbht_found_rate"]) == 1.0 for r in e4 if r["M"] != "0")
           else "Table 5 lists the measured success rate of BBHT for every query."),
    ])

    # ---------------------------------------------------------------- 7 demo
    R.h("7. Running the project and the live demo")
    R.code(
        """
pip install -r requirements.txt
python run_all.py                  # tests, experiments, diagrams, this report
streamlit run app.py               # live demo in the browser
python -m grover_search --dept CS --min-gpa 3.0 --max-age 22 --eligible yes
"""
    )
    R.p(
        "In the demo app the user picks the criteria, presses Run, and sees the verified record (or “no student "
        "matches”), the BBHT rounds, the shot histogram, the database with matches marked, the success-vs-"
        "iterations curve, the circuits and the resource table. Suggested sequence: one match, four matches, "
        "zero matches, then a query chosen by the examiner."
    )

    # ---------------------------------------------------------------- 8 conclusion
    R.h("8. Conclusion")
    R.p(
        "The project delivers a working criterion-driven quantum search engine. Its oracle reads the "
        "attributes of each record through a reversible lookup and evaluates up to five simultaneous "
        "criteria with original comparator circuits. Its Grover iteration is built explicitly. The "
        "simulations reproduce the theory exactly, the zero-match case is handled honestly, and the comparison "
        "separates the quadratic reduction in oracle queries from the linear data-loading cost that dominates "
        "the gate count for classical databases."
    )
    R.h("References")
    R.numbered([
        "L. K. Grover, “A fast quantum mechanical algorithm for database search,” Proc. 28th ACM STOC, 1996.",
        "M. Boyer, G. Brassard, P. Høyer, A. Tapp, “Tight bounds on quantum searching,” Fortschritte der Physik 46, 1998.",
        "M. A. Nielsen, I. L. Chuang, Quantum Computation and Quantum Information, Cambridge University Press, 2010, ch. 6.",
        "V. Giovannetti, S. Lloyd, L. Maccone, “Quantum random access memory,” Phys. Rev. Lett. 100, 2008.",
        "Qiskit and Qiskit Aer documentation, https://docs.quantum.ibm.com.",
    ])
    R.save(OUT)
    print(f"saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    build()
