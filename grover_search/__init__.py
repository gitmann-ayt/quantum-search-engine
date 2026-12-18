"""CS 420 project: a quantum search engine for a multi-criteria student database,
built on Grover's algorithm with an explicit, criterion-driven phase oracle.

Modules
-------
database    reproducible student records and their bit encoding
query       search criteria and the classical predicate f(x)
oracle      lookup (QROM), comparators, phase oracle, diffusion operator
grover      Grover circuit assembly and closed-form theory
simulate    Qiskit Aer statevector / shot execution
search      BBHT search for an unknown number of matches, with verification
classical   classical linear-scan baseline
resources   qubit, depth, gate-count analysis
scenarios   fixed test/demo queries with known answers
"""

from .database import StudentDatabase, Student, generate_database, load_database
from .query import Query
from .scenarios import SCENARIOS, scenario

__all__ = [
    "Student",
    "StudentDatabase",
    "generate_database",
    "load_database",
    "Query",
    "SCENARIOS",
    "scenario",
]
