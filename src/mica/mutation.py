"""Runtime mutation testing for behavioural test suites.

A mutation is a small, deliberate corruption of the system under test. A test
suite is strong when it *kills* the mutant: at least one test fails. Surviving
mutants show behaviour the suite does not constrain.

This module injects mutants at runtime with context managers (usually
``unittest.mock.patch``) rather than rewriting source files. That keeps the
experiment fast and fully reproducible, and it avoids leaving a mutated working
tree behind if the process stops. It measures a supplied test suite, not source
line coverage.

The helpers are deliberately dependency-free: standard library only.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Callable, Sequence


@dataclass(frozen=True)
class TestCase:
    """One independent behavioural check.

    ``check`` must raise on failure and return normally on success.
    """

    name: str
    description: str
    check: Callable[[], None]
    __test__ = False  # keep pytest from collecting this as a test class

    def __post_init__(self) -> None:
        if not self.name or not callable(self.check):
            raise ValueError("a test case needs a name and a callable check")


@dataclass(frozen=True)
class Mutation:
    """A named corruption applied for one evaluation."""

    name: str
    description: str
    apply: Callable[[], AbstractContextManager]

    def __post_init__(self) -> None:
        if not self.name or not callable(self.apply):
            raise ValueError("a mutation needs a name and a context-manager factory")

    def context(self) -> AbstractContextManager:
        manager = self.apply()
        if not hasattr(manager, "__enter__"):
            raise TypeError(
                f"mutation {self.name!r} did not return a context manager"
            )
        return manager


def run_suite(tests: Sequence[TestCase]) -> list[dict]:
    """Run every test and record pass/fail with the failure message."""
    if not tests:
        raise ValueError("at least one test is required")
    rows = []
    for case in tests:
        try:
            case.check()
        except Exception as error:  # noqa: BLE001 - failures are the measurement
            rows.append(
                {
                    "test": case.name,
                    "description": case.description,
                    "passed": 0,
                    "error": f"{type(error).__name__}: {error}",
                }
            )
        else:
            rows.append(
                {
                    "test": case.name,
                    "description": case.description,
                    "passed": 1,
                    "error": None,
                }
            )
    return rows


def evaluate(
    tests: Sequence[TestCase],
    mutations: Sequence[Mutation],
) -> dict:
    """Run the baseline and every mutant, returning a mutation-testing report.

    The baseline must pass completely. If it does not, the experiment is
    comparing mutants against a broken suite and the result would be
    meaningless, so a ``RuntimeError`` is raised.
    """
    baseline = run_suite(tests)
    failures = [row for row in baseline if not row["passed"]]
    if failures:
        names = ", ".join(row["test"] for row in failures)
        raise RuntimeError(f"baseline test suite does not pass: {names}")

    rows = []
    for mutation in mutations:
        with mutation.context():
            outcome = run_suite(tests)
        failed = [row["test"] for row in outcome if not row["passed"]]
        rows.append(
            {
                "mutant": mutation.name,
                "description": mutation.description,
                "killed": int(bool(failed)),
                "killed_by": ",".join(failed),
                "first_error": next(
                    (row["error"] for row in outcome if not row["passed"]), None
                ),
            }
        )

    killed = sum(row["killed"] for row in rows)
    total = len(rows)
    killed_by: dict[str, int] = {}
    for row in rows:
        for test_name in row["killed_by"].split(","):
            if test_name:
                killed_by[test_name] = killed_by.get(test_name, 0) + 1

    return {
        "baseline": baseline,
        "rows": rows,
        "total_mutants": total,
        "killed_mutants": killed,
        "survived_mutants": total - killed,
        "mutation_score": killed / total if total else 0.0,
        "kills_by_test": killed_by,
    }
