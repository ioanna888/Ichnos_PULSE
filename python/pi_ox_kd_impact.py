"""
ICHNOS — OX physics-informed Kd robustness propagation.

Purpose
-------
Test whether conclusions about Kd_TIP_TetR remain robust when the
effective-input assumption is changed.

Scenarios:
    frozen
    ox_pi_reference
    ox_pi_systematic

The experiment varies:

    Kd_TIP_TetR x OX effective-input scenario

while keeping the canonical OX kinetic parameterisation unchanged.

Important:
- no source SBML is modified
- no sensitivity code is modified
- no ichnos_core code is modified
- OX PI scenarios come only from pi_scenarios.py
- k_clear describes effective sensor drive, not necessarily physical
  extracellular H2O2 clearance
"""

from pathlib import Path
import sys

import numpy as np


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PYTHON_DIR = Path(__file__).resolve().parent
REPO_ROOT = PYTHON_DIR.parent

SENSITIVITY_DIR = (
    PYTHON_DIR
    / "sensitivity_analysis"
    / "sensitivity"
)

KD_MODELING_DIR = (
    REPO_ROOT
    / "kd_analysis"
    / "modeling"
)

for directory in (
    PYTHON_DIR,
    SENSITIVITY_DIR,
    KD_MODELING_DIR,
):
    path = str(directory)

    if path not in sys.path:
        sys.path.insert(0, path)


# ---------------------------------------------------------------------------
# Existing validated infrastructure
# ---------------------------------------------------------------------------

from run_sensitivity_v4 import (  # noqa: E402
    Variant,
    STRESS,
    READOUT_TIMES,
    T_END,
    curve_metrics,
    resolve,
)

from kd_config import (  # noqa: E402
    KD_GRID_NM,
    KD_PARAMETER,
    KD_SBML_REFERENCE_NM,
    FOLD_THRESHOLD_DEFAULT,
    RATIO_THRESHOLD_DEFAULT,
)

from pi_scenarios import (  # noqa: E402
    clearance_rate,
    parameter_overrides,
    validate_scenario_for_variant,
)


VARIANT = "ox"

SCENARIOS = (
    "frozen",
    "ox_pi_reference",
    "ox_pi_systematic",
)

PRIMARY_READOUT = 3.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def scenario_curve(
    variant,
    kd_nM,
    scenario_name,
):
    """
    Calculate the same Kd-response metrics as the established Kd
    workflow, while allowing an explicit registered OX PI scenario.

    Canonical OX kinetic parameters must remain unchanged for the
    current OX PI scenario family.
    """

    validate_scenario_for_variant(
        scenario_name,
        VARIANT,
    )

    overrides = parameter_overrides(
        scenario_name,
        VARIANT,
    )

    # ---------------------------------------------------------------
    # Scientific invariant for the current OX PI experiment.
    # ---------------------------------------------------------------

    if scenario_name in (
        "ox_pi_reference",
        "ox_pi_systematic",
    ):
        if overrides:
            raise RuntimeError(
                f"{scenario_name} unexpectedly contains "
                "OX kinetic parameter overrides."
            )

    kd_id = resolve(
        variant.sbml,
        KD_PARAMETER,
    )

    override_ids = {
        name: resolve(
            variant.sbml,
            name,
        )
        for name in overrides
    }

    stress_grid = STRESS[
        VARIANT
    ]

    observed_green = {
        t: []
        for t in READOUT_TIMES
    }

    ratio = {
        t: []
        for t in READOUT_TIMES
    }

    peak_times = []
    adaptation = []

    k_clear = clearance_rate(
        scenario_name,
        VARIANT,
    )

    for stress in stress_grid:

        variant.r.resetToOrigin()

        # -----------------------------------------------------------
        # Kd sweep.
        # -----------------------------------------------------------

        variant.r[
            kd_id
        ] = float(
            kd_nM
        )

        # -----------------------------------------------------------
        # Current OX scenarios have no kinetic overrides, but retain
        # generic support and fail above if that invariant changes.
        # -----------------------------------------------------------

        for name, value in overrides.items():

            variant.r[
                override_ids[name]
            ] = float(
                value
            )

        # -----------------------------------------------------------
        # Effective-input assumption.
        #
        # Variant already contains the runtime:
        #
        #     dS_ox/dt = -k_clear * S_ox
        #
        # added in memory by the existing sensitivity infrastructure.
        # -----------------------------------------------------------

        variant.r[
            "k_clear"
        ] = float(
            k_clear
        )

        # Initial stress dose.
        variant.r[
            variant.S_id
        ] = float(
            stress
        )

        result = np.asarray(
            variant.r.simulate(
                0.0,
                T_END,
                variant.n_points,
            ),
            dtype=float,
        )

        if not np.all(
            np.isfinite(result)
        ):
            raise RuntimeError(
                f"Non-finite simulation values for "
                f"{scenario_name}, Kd={kd_nM:g} nM, "
                f"S0={stress:g}."
            )

        t = result[:, 0]

        for readout_time in READOUT_TIMES:

            index = int(
                np.argmin(
                    np.abs(
                        t - readout_time
                    )
                )
            )

            # Variant selections:
            # time, Observed_Green, Measured_Ratio_RG, A_ox, TIP
            observed_green[
                readout_time
            ].append(
                result[
                    index,
                    1,
                ]
            )

            ratio[
                readout_time
            ].append(
                result[
                    index,
                    2,
                ]
            )

        A = result[
            :,
            3,
        ]

        peak_index = int(
            np.argmax(A)
        )

        peak_value = float(
            A[peak_index]
        )

        peak_times.append(
            float(
                t[peak_index]
            )
            * 60.0
        )

        adaptation.append(
            float(
                A[-1]
                / peak_value
            )
            if peak_value > 0.0
            else float("nan")
        )

    # ---------------------------------------------------------------
    # Same metrics as the established Kd workflow.
    # ---------------------------------------------------------------

    row = {}

    for readout_time in READOUT_TIMES:

        y = np.asarray(
            observed_green[
                readout_time
            ],
            dtype=float,
        )

        n_eff, r2, fold = curve_metrics(
            stress_grid,
            y,
        )

        tag = (
            f"{readout_time:g}h"
        )

        row[
            f"n_eff@{tag}"
        ] = n_eff

        row[
            f"R2@{tag}"
        ] = r2

        row[
            f"fold@{tag}"
        ] = fold

        ratio_values = np.asarray(
            ratio[
                readout_time
            ],
            dtype=float,
        )

        mean_ratio = float(
            ratio_values.mean()
        )

        row[
            f"ratio_spread@{tag}"
        ] = (
            float(
                (
                    ratio_values.max()
                    - ratio_values.min()
                )
                / mean_ratio
            )
            if mean_ratio > 0.0
            else float("nan")
        )

    row["t_peak_lo"] = min(
        peak_times
    )

    row["t_peak_hi"] = max(
        peak_times
    )

    row["adapt_lo"] = min(
        adaptation
    )

    row["adapt_hi"] = max(
        adaptation
    )

    return row


# ---------------------------------------------------------------------------
# TEST 0 — Registry sanity
# ---------------------------------------------------------------------------

def test_registry():
    print()
    print("=" * 72)
    print("TEST 0 — OX PI SCENARIO REGISTRY")
    print("=" * 72)

    expected = {
        "frozen": 0.0,
        "ox_pi_reference": 1.95,
        "ox_pi_systematic": 3.30,
    }

    for scenario_name in SCENARIOS:

        validate_scenario_for_variant(
            scenario_name,
            VARIANT,
        )

        k_clear = clearance_rate(
            scenario_name,
            VARIANT,
        )

        overrides = parameter_overrides(
            scenario_name,
            VARIANT,
        )

        print(
            f"{scenario_name:20s} "
            f"k_clear={k_clear:g} h^-1  "
            f"overrides={len(overrides)}"
        )

        if abs(
            k_clear
            - expected[scenario_name]
        ) > 1e-12:
            raise RuntimeError(
                f"Unexpected k_clear for "
                f"{scenario_name}."
            )

        if (
            scenario_name
            != "frozen"
            and overrides
        ):
            raise RuntimeError(
                f"{scenario_name} must not contain "
                "OX kinetic overrides."
            )

    print()
    print("TEST 0 PASS")


# ---------------------------------------------------------------------------
# TEST 1 — Frozen regression
# ---------------------------------------------------------------------------

def test_frozen_regression(
    variant,
):
    """
    Compare the new scenario-aware implementation against the existing
    Variant.curve() implementation for selected Kd values.

    They should agree to numerical precision because both represent
    frozen k_clear=0 behaviour.
    """

    print()
    print("=" * 72)
    print("TEST 1 — FROZEN Kd REGRESSION")
    print("=" * 72)

    regression_kd = (
        KD_GRID_NM[0],
        KD_SBML_REFERENCE_NM,
        5.0,
        KD_GRID_NM[-1],
    )

    keys = []

    for readout_time in READOUT_TIMES:

        tag = (
            f"{readout_time:g}h"
        )

        keys.extend(
            (
                f"n_eff@{tag}",
                f"R2@{tag}",
                f"fold@{tag}",
                f"ratio_spread@{tag}",
            )
        )

    keys.extend(
        (
            "t_peak_lo",
            "t_peak_hi",
            "adapt_lo",
            "adapt_hi",
        )
    )

    max_difference = 0.0

    for kd_nM in regression_kd:

        legacy = variant.curve(
            pname=KD_PARAMETER,
            value=kd_nM,
        )

        new = scenario_curve(
            variant,
            kd_nM,
            "frozen",
        )

        kd_max_difference = 0.0

        for key in keys:

            old_value = float(
                legacy[key]
            )

            new_value = float(
                new[key]
            )

            if (
                np.isnan(old_value)
                and np.isnan(new_value)
            ):
                continue

            difference = abs(
                old_value
                - new_value
            )

            kd_max_difference = max(
                kd_max_difference,
                difference,
            )

            max_difference = max(
                max_difference,
                difference,
            )

        print(
            f"Kd={kd_nM:10.4g} nM  "
            f"max metric difference="
            f"{kd_max_difference:.3e}"
        )

    print()
    print(
        "Overall maximum frozen-regression "
        f"difference = {max_difference:.3e}"
    )

    if max_difference > 1e-10:
        raise RuntimeError(
            "Frozen scenario-aware Kd calculation does "
            "not reproduce Variant.curve()."
        )

    print()
    print("TEST 1 PASS")


# ---------------------------------------------------------------------------
# TEST 2 — Kd sweeps
# ---------------------------------------------------------------------------

def run_sweeps(
    variant,
):
    print()
    print("=" * 72)
    print("TEST 2 — OX Kd × INPUT-SCENARIO SWEEP")
    print("=" * 72)

    fold_key = (
        f"fold@{PRIMARY_READOUT:g}h"
    )

    ratio_key = (
        f"ratio_spread@{PRIMARY_READOUT:g}h"
    )

    results = {
        scenario: []
        for scenario in SCENARIOS
    }

    for scenario_name in SCENARIOS:

        print()
        print("-" * 72)

        print(
            f"{scenario_name} "
            f"(k_clear="
            f"{clearance_rate(scenario_name, VARIANT):g} h^-1)"
        )

        print("-" * 72)

        print(
            f"{'Kd (nM)':>11}"
            f"{'fold@3h':>13}"
            f"{'ratio@3h':>13}"
        )

        for kd_nM in KD_GRID_NM:

            row = scenario_curve(
                variant,
                kd_nM,
                scenario_name,
            )

            row[
                "kd_nM"
            ] = float(
                kd_nM
            )

            results[
                scenario_name
            ].append(
                row
            )

            print(
                f"{kd_nM:11.4f}"
                f"{row[fold_key]:13.5f}"
                f"{row[ratio_key]:13.5f}"
            )

    print()
    print("TEST 2 PASS")

    return results


# ---------------------------------------------------------------------------
# Functional-window interpolation
# ---------------------------------------------------------------------------

def log_crossing(
    points,
    threshold,
):
    """
    Find the first threshold crossing using linear interpolation
    in log(Kd).

    points:
        sequence of (Kd, metric) pairs sorted by Kd.
    """

    for (
        kd0,
        value0,
    ), (
        kd1,
        value1,
    ) in zip(
        points,
        points[1:],
    ):

        d0 = (
            value0
            - threshold
        )

        d1 = (
            value1
            - threshold
        )

        if d0 == 0.0:
            return float(
                kd0
            )

        if d1 == 0.0:
            return float(
                kd1
            )

        if d0 * d1 > 0.0:
            continue

        if value0 == value1:
            return float(
                np.sqrt(
                    kd0
                    * kd1
                )
            )

        fraction = (
            threshold
            - value0
        ) / (
            value1
            - value0
        )

        log_kd = (
            np.log(kd0)
            +
            fraction
            * (
                np.log(kd1)
                - np.log(kd0)
            )
        )

        return float(
            np.exp(
                log_kd
            )
        )

    return None


def functional_window(
    rows,
    fold_threshold,
    ratio_threshold,
):
    """
    Determine the operational Kd window at the primary 3 h readout.

    Existing ICHNOS criteria:
        fold >= fold_threshold
        ratio_spread <= ratio_threshold
    """

    fold_key = (
        f"fold@{PRIMARY_READOUT:g}h"
    )

    ratio_key = (
        f"ratio_spread@{PRIMARY_READOUT:g}h"
    )

    ordered = sorted(
        rows,
        key=lambda row: row["kd_nM"],
    )

    fold_points = [
        (
            row["kd_nM"],
            row[fold_key],
        )
        for row in ordered
    ]

    ratio_points = [
        (
            row["kd_nM"],
            row[ratio_key],
        )
        for row in ordered
    ]

    upper = log_crossing(
        fold_points,
        fold_threshold,
    )

    lower = log_crossing(
        ratio_points,
        ratio_threshold,
    )

    timer_ok_at_minimum = (
        ordered[0][ratio_key]
        <= ratio_threshold
    )

    return {
        "lower": lower,
        "upper": upper,
        "timer_ok_at_minimum": timer_ok_at_minimum,
    }


# ---------------------------------------------------------------------------
# TEST 3 — Functional windows
# ---------------------------------------------------------------------------

def analyse_windows(
    results,
):
    print()
    print("=" * 72)
    print("TEST 3 — OX FUNCTIONAL Kd WINDOWS")
    print("=" * 72)

    print(
        f"\nCriteria at {PRIMARY_READOUT:g} h:"
    )

    print(
        f"  fold >= "
        f"{FOLD_THRESHOLD_DEFAULT:g}"
    )

    print(
        f"  ratio_spread <= "
        f"{RATIO_THRESHOLD_DEFAULT:g}"
    )

    windows = {}

    for scenario_name in SCENARIOS:

        window = functional_window(
            results[
                scenario_name
            ],
            FOLD_THRESHOLD_DEFAULT,
            RATIO_THRESHOLD_DEFAULT,
        )

        windows[
            scenario_name
        ] = window

        lower = window[
            "lower"
        ]

        upper = window[
            "upper"
        ]

        print()
        print(
            scenario_name
        )

        if (
            lower is not None
            and upper is not None
            and lower < upper
        ):
            print(
                "  FUNCTIONAL WINDOW: "
                f"{lower:.3f} – "
                f"{upper:.3f} nM"
            )

        elif (
            lower is not None
            and upper is not None
        ):
            print(
                "  NO OVERLAP"
            )

            print(
                f"  timer requires approximately "
                f"Kd > {lower:.3f} nM"
            )

            print(
                f"  detectability requires approximately "
                f"Kd < {upper:.3f} nM"
            )

        elif (
            lower is None
            and window[
                "timer_ok_at_minimum"
            ]
            and upper is not None
        ):
            print(
                "  FUNCTIONAL WINDOW: "
                f"Kd < {upper:.3f} nM "
                "(timer criterion already satisfied "
                "at grid minimum)"
            )

        else:
            print(
                "  Functional boundaries are not both "
                "resolved within the simulated grid."
            )

    print()
    print("TEST 3 PASS")

    return windows


# ---------------------------------------------------------------------------
# TEST 4 — Scenario robustness
# ---------------------------------------------------------------------------

def compare_windows(
    windows,
):
    print()
    print("=" * 72)
    print("TEST 4 — Kd-WINDOW ROBUSTNESS TO OX INPUT MODEL")
    print("=" * 72)

    for scenario_name in SCENARIOS:

        window = windows[
            scenario_name
        ]

        lower = window[
            "lower"
        ]

        upper = window[
            "upper"
        ]

        timer_ok_at_minimum = window[
            "timer_ok_at_minimum"
        ]

        lower_text = (
            f"{lower:.3f}"
            if lower is not None
            else "grid-limited"
            if timer_ok_at_minimum
            else "unresolved"
        )

        upper_text = (
            f"{upper:.3f}"
            if upper is not None
            else "unresolved"
        )

        # A functional region exists in either of two cases:
        #
        # 1. Both boundaries are resolved and lower < upper.
        #
        # 2. The timer criterion is already satisfied at the
        #    minimum Kd in the grid, so there is no resolved
        #    lower crossing, but an upper detectability boundary
        #    exists.
        functional = (
            (
                lower is not None
                and upper is not None
                and lower < upper
            )
            or
            (
                lower is None
                and timer_ok_at_minimum
                and upper is not None
            )
        )

        print(
            f"{scenario_name:20s} "
            f"lower={lower_text:>12s}  "
            f"upper={upper_text:>10s} nM  "
            f"functional={'YES' if functional else 'NO'}"
        )

    print()
    print(
        "Interpretation must be scenario-based:"
    )

    print(
        "  If the functional window changes materially "
        "between frozen/reference/systematic, the Kd "
        "engineering conclusion is conditional on the "
        "OX effective-input assumption."
    )

    print(
        "  If the windows remain similar, the Kd "
        "conclusion is comparatively robust to this "
        "particular mechanistic uncertainty."
    )

    print()
    print("TEST 4 PASS")
    


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():

    print("=" * 72)
    print("ICHNOS — OX PI Kd ROBUSTNESS PROPAGATION")
    print("=" * 72)

    print()
    print(
        "Experiment:"
    )

    print(
        "  Kd_TIP_TetR x OX effective-input scenario"
    )

    print()
    print(
        "Canonical OX kinetic parameters remain unchanged."
    )

    print(
        "No source SBML or sensitivity code is modified."
    )

    # ---------------------------------------------------------------
    # Registry
    # ---------------------------------------------------------------

    test_registry()

    # ---------------------------------------------------------------
    # Build the existing OX Variant once.
    # ---------------------------------------------------------------

    print()
    print(
        "Building OX circuit through existing "
        "Variant infrastructure..."
    )

    variant = Variant(
        VARIANT,
        quick=False,
    )

    sbml_reference = variant.baseline_of(
        KD_PARAMETER
    )

    print(
        f"\nFrozen SBML {KD_PARAMETER} = "
        f"{sbml_reference:g} nM"
    )

    if abs(
        sbml_reference
        - KD_SBML_REFERENCE_NM
    ) > 1e-12:
        raise RuntimeError(
            "Frozen SBML Kd does not match the "
            "registered Kd reference."
        )

    # ---------------------------------------------------------------
    # Frozen regression.
    # ---------------------------------------------------------------

    test_frozen_regression(
        variant
    )

    # ---------------------------------------------------------------
    # Full scenario sweeps.
    # ---------------------------------------------------------------

    results = run_sweeps(
        variant
    )

    # ---------------------------------------------------------------
    # Functional windows.
    # ---------------------------------------------------------------

    windows = analyse_windows(
        results
    )

    # ---------------------------------------------------------------
    # Robustness comparison.
    # ---------------------------------------------------------------

    compare_windows(
        windows
    )

    print()
    print("=" * 72)
    print("OX PI Kd ROBUSTNESS PROPAGATION PASSED")
    print("=" * 72)

    print()
    print(
        "Scientific caveat:"
    )

    print(
        "  k_clear represents effective OX sensor-drive "
        "decay, not necessarily extracellular H2O2 "
        "clearance."
    )

    print(
        "  The resulting Kd windows are conditional "
        "scenario-based engineering conclusions."
    )


if __name__ == "__main__":
    main()