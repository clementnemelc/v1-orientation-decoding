"""Diagnostic: replay V1's verified artifacts and print what the engine does.

This is an operator tool, not a test. It answers one question quickly - "has the
engine drifted away from V1?" - by rebuilding the vendored V1 full-adder artifact
and the hand-wired half adder and printing their truth tables:

    python -m biointegrator.tests.smoke_engine_equivalence

The assertions live in ``test_engine.py`` (which compares the engine against V1's
``functions.py`` tick by tick) and ``test_regression_v1.py`` (which pins the
artifact); this script exists so that a human can *look* at the result without
reading pytest output.
"""

from __future__ import annotations

import sys

from biointegrator.baselines.handwired import build_full_adder, build_half_adder
from biointegrator.bench.tasks import full_adder_task, half_adder_task


def _report(title: str, task, network, *, ticks: int) -> int:
    """Print one circuit's per-pattern result and return the number of failures."""
    evaluation = task.evaluate(network, ticks=ticks)
    print(f"\n{title}")
    print(f"  structure: {network.n_neurons} neurons ({network.n_hidden} hidden), "
          f"{network.n_synapses} synapses, {network.n_layers} layers, "
          f"learnable ratio {network.learnable_synapse_ratio:.3f}")
    print(f"  ticks: {ticks}")
    failures = 0
    for index, pattern in enumerate(evaluation.patterns):
        inputs = task.inputs[index]
        expected = pattern.targets
        got = pattern.decisions
        ok = got == expected
        failures += 0 if ok else 1
        flag = "ok  " if ok else "FAIL"
        print(f"    {flag} inputs={inputs} expected={expected} got={got}")
    print(f"  per-bit accuracy: "
          f"{ {k: round(v, 3) for k, v in evaluation.per_bit_accuracy.items()} }")
    print(f"  case accuracy: {evaluation.case_accuracy:.3f}")
    return failures


def main() -> int:
    """Print the truth tables of the two verified V1 circuits."""
    print("BioIntegrator V2 engine diagnostic")
    print("=" * 60)
    failures = 0
    failures += _report(
        "V1 full-adder artifact (evolution_model.json), 2 hidden units",
        full_adder_task(),
        build_full_adder(),
        ticks=8,
    )
    failures += _report(
        "V1 manual half adder (done/half_adder.py), 1 inhibitory hidden unit",
        half_adder_task(),
        build_half_adder(),
        ticks=6,
    )
    print()
    if failures:
        print(f"RESULT: {failures} pattern(s) incorrect - the engine has drifted")
        return 1
    print("RESULT: every pattern correct; the engine still reproduces V1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
