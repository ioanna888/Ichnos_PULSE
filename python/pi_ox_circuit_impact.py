"""
ICHNOS — OX physics-informed full-circuit impact.

Compares:

    frozen
    ox_pi_reference
    ox_pi_systematic

in the FULL merged OX circuit.

Scientific purpose
------------------
Propagate the validated OX dynamic-effective-input scenario family
through the complete ICHNOS circuit and determine how much of the
sensor-level difference survives downstream.

Important:
- no source SBML is modified
- no sensitivity code is modified
- ichnos_core is not modified
- the circuit is built with the existing ichnos_core infrastructure
- PI scenario definitions come only from pi_scenarios.py
- canonical OX kinetic parameters remain unchanged
- pi_k_clear represents effective-input decay, not necessarily
  physical extracellular H2O2 clearance
"""

import libsbml
import numpy as np
import tellurium as te

from ichnos_core import build_variant_sbml_string
from pi_scenarios import (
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

READOUT_TIMES = (
    0.25,
    0.5,
    1.0,
    2.0,
    3.0,
    6.0,
)

T_END = 6.0
N_POINTS = 1201


# ---------------------------------------------------------------------------
# Name-based lookup
# ---------------------------------------------------------------------------

def find_element_id(model, name):
    """
    Find an SBML species or global parameter by human-readable name.

    Exact SBML id is accepted as a fallback.
    """

    for species in model.getListOfSpecies():
        if (
            species.getName() == name
            or species.getId() == name
        ):
            return species.getId()

    for parameter in model.getListOfParameters():
        if (
            parameter.getName() == name
            or parameter.getId() == name
        ):
            return parameter.getId()

    raise KeyError(
        f"Could not find SBML element named {name!r}."
    )


# ---------------------------------------------------------------------------
# Runtime effective-input dynamics
# ---------------------------------------------------------------------------

def add_clearance(sbml_text):
    """
    Add the runtime PI effective-input law:

        dS_ox/dt = -pi_k_clear * S_ox

    to the merged OX model IN MEMORY.

    The source SBML files are not modified.
    """

    doc = libsbml.readSBMLFromString(sbml_text)

    model = doc.getModel()

    if model is None:
        raise RuntimeError(
            "Could not parse merged OX SBML."
        )

    s_id = find_element_id(
        model,
        "S_ox",
    )

    s_parameter = model.getParameter(
        s_id
    )

    if s_parameter is None:
        raise RuntimeError(
            "S_ox exists in the merged model but is not "
            "a global parameter."
        )

    # ---------------------------------------------------------------
    # Protect against an unexpected pre-existing rule.
    # ---------------------------------------------------------------

    for rule in model.getListOfRules():
        if (
            rule.isSetVariable()
            and rule.getVariable() == s_id
        ):
            raise RuntimeError(
                "S_ox already has an SBML rule in the "
                "merged model."
            )

    # ---------------------------------------------------------------
    # Protect against duplicate runtime PI parameter.
    # ---------------------------------------------------------------

    if model.getParameter(
        "pi_k_clear"
    ) is not None:
        raise RuntimeError(
            "Merged OX model already contains a parameter "
            "named 'pi_k_clear'."
        )

    # S_ox must become dynamic before it can be the target
    # of a rate rule.
    s_parameter.setConstant(
        False
    )

    # Runtime-only PI parameter.
    kclear = model.createParameter()

    kclear.setId(
        "pi_k_clear"
    )

    kclear.setName(
        "pi_k_clear"
    )

    kclear.setConstant(
        True
    )

    kclear.setValue(
        0.0
    )

    # dS_ox/dt = -pi_k_clear * S_ox
    rate_rule = model.createRateRule()

    rate_rule.setVariable(
        s_id
    )

    math = libsbml.parseL3Formula(
        f"-pi_k_clear * {s_id}"
    )

    if math is None:
        raise RuntimeError(
            "Could not construct OX effective-input "
            "decay rule."
        )

    rate_rule.setMath(
        math
    )

    # ---------------------------------------------------------------
    # Basic SBML validation.
    # ---------------------------------------------------------------

    if doc.getNumErrors() > 0:
        fatal_messages = []

        for i in range(
            doc.getNumErrors()
        ):
            err = doc.getError(i)

            if err.getSeverity() >= libsbml.LIBSBML_SEV_ERROR:
                fatal_messages.append(
                    err.getMessage()
                )

        if fatal_messages:
            raise RuntimeError(
                "Runtime OX SBML transformation produced "
                "SBML errors:\n"
                + "\n".join(fatal_messages)
            )

    return libsbml.writeSBMLToString(
        doc
    )


# ---------------------------------------------------------------------------
# Build full OX circuit
# ---------------------------------------------------------------------------

def load_circuit():
    """
    Build the complete OX ICHNOS circuit using the existing
    merge infrastructure, then add runtime effective-input
    dynamics in memory.
    """

    sbml = build_variant_sbml_string(
        VARIANT,
        save_sbml=False,
    )

    sbml = add_clearance(
        sbml
    )

    return te.loadSBMLModel(
        sbml
    )


# ---------------------------------------------------------------------------
# Resolve merged-model IDs
# ---------------------------------------------------------------------------

def resolve_ids(rr):
    """
    Resolve the biological names needed by this analysis to
    their actual IDs in the merged SBML model.
    """

    doc = libsbml.readSBMLFromString(
        rr.getCurrentSBML()
    )

    model = doc.getModel()

    if model is None:
        raise RuntimeError(
            "Could not inspect merged OX model."
        )

    wanted = (
        "S_ox",
        "A_ox",
        "X_ox",
        "TIP",
        "K_act_ox",
        "n_ox",
        "k_on_ox",
        "k_off_ox",
        "k_x_ox",
        "d_x_ox",
    )

    ids = {}

    for name in wanted:
        ids[name] = find_element_id(
            model,
            name,
        )

    return ids


# ---------------------------------------------------------------------------
# Reporter outputs
# ---------------------------------------------------------------------------

def find_reporter_outputs(rr):
    """
    Discover known tandem-timer reporter outputs already present
    in the merged circuit.

    These are downstream observables rather than new PI variables.
    """

    doc = libsbml.readSBMLFromString(
        rr.getCurrentSBML()
    )

    model = doc.getModel()

    if model is None:
        raise RuntimeError(
            "Could not inspect reporter outputs."
        )

    preferred = (
        "Measured_Ratio_RG",
        "Ratio_RG_FRET",
        "Observed_Green",
        "Total_red_pool",
    )

    found = []

    for name in preferred:

        try:
            sid = find_element_id(
                model,
                name,
            )

        except KeyError:
            continue

        if sid not in found:
            found.append(
                sid
            )

    if not found:
        raise RuntimeError(
            "Could not find any known tandem-timer "
            "reporter outputs in the merged OX circuit."
        )

    return found


# ---------------------------------------------------------------------------
# Scenario configuration
# ---------------------------------------------------------------------------

def configure(
    rr,
    scenario_name,
    ids,
):
    """
    Reset the merged circuit to its original state and apply
    one registered OX PI scenario.
    """

    validate_scenario_for_variant(
        scenario_name,
        VARIANT,
    )

    rr.resetToOrigin()

    overrides = parameter_overrides(
        scenario_name,
        VARIANT,
    )

    # The current OX PI family is intentionally expected to
    # contain NO kinetic overrides.
    if (
        scenario_name
        in (
            "ox_pi_reference",
            "ox_pi_systematic",
        )
        and overrides
    ):
        raise RuntimeError(
            f"{scenario_name} unexpectedly contains OX "
            "kinetic parameter overrides."
        )

    for name, value in overrides.items():

        if name not in ids:
            raise KeyError(
                f"Scenario override {name!r} has no "
                "resolved merged-model ID."
            )

        rr[
            ids[name]
        ] = float(
            value
        )

    rr[
        "pi_k_clear"
    ] = clearance_rate(
        scenario_name,
        VARIANT,
    )


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def simulate(
    rr,
    scenario_name,
    ids,
    reporter_ids,
):
    """
    Simulate one full-circuit OX scenario.
    """

    configure(
        rr,
        scenario_name,
        ids,
    )

    selections = [
        "time",
        ids["S_ox"],
        ids["A_ox"],
        ids["X_ox"],
        ids["TIP"],
        *reporter_ids,
    ]

    result = rr.simulate(
        0.0,
        T_END,
        N_POINTS,
        selections=selections,
    )

    array = np.asarray(
        result,
        dtype=float,
    )

    if not np.all(
        np.isfinite(array)
    ):
        raise RuntimeError(
            f"Non-finite simulation values produced for "
            f"{scenario_name!r}."
        )

    return (
        array,
        selections,
    )


# ---------------------------------------------------------------------------
# Checkpoint reporting
# ---------------------------------------------------------------------------

def nearest_time_index(
    result,
    target,
):
    return int(
        np.argmin(
            np.abs(
                result[:, 0]
                - target
            )
        )
    )


def percent_change(
    value,
    reference,
):
    """
    Percentage change relative to the frozen trajectory.

    Returns None when the frozen value is effectively zero.
    """

    if abs(reference) <= 1e-12:
        return None

    return 100.0 * (
        value / reference
        - 1.0
    )


def print_checkpoints(
    results,
    selections,
):
    """
    Print frozen/reference/systematic values at biologically useful
    time points.
    """

    print(
        "\n"
        + "=" * 72
    )

    print(
        "FULL-CIRCUIT CHECKPOINTS"
    )

    print(
        "=" * 72
    )

    frozen = results[
        "frozen"
    ]

    for target in READOUT_TIMES:

        idx = nearest_time_index(
            frozen,
            target,
        )

        actual_time = frozen[
            idx,
            0,
        ]

        print(
            f"\n  t = {actual_time:g} h"
        )

        for column, name in enumerate(
            selections[1:],
            start=1,
        ):

            frozen_value = results[
                "frozen"
            ][
                idx,
                column,
            ]

            reference_value = results[
                "ox_pi_reference"
            ][
                idx,
                column,
            ]

            systematic_value = results[
                "ox_pi_systematic"
            ][
                idx,
                column,
            ]

            reference_change = percent_change(
                reference_value,
                frozen_value,
            )

            systematic_change = percent_change(
                systematic_value,
                frozen_value,
            )

            if reference_change is None:
                reference_text = "n/a"
            else:
                reference_text = (
                    f"{reference_change:+.2f}%"
                )

            if systematic_change is None:
                systematic_text = "n/a"
            else:
                systematic_text = (
                    f"{systematic_change:+.2f}%"
                )

            print(
                f"    {name:25s}"
                f" frozen={frozen_value:11.5g}"
                f"  ref={reference_value:11.5g}"
                f" ({reference_text:>9s})"
                f"  syst={systematic_value:11.5g}"
                f" ({systematic_text:>9s})"
            )


# ---------------------------------------------------------------------------
# Peak / trajectory summaries
# ---------------------------------------------------------------------------

def peak_summary(
    result,
    column,
):
    values = result[
        :,
        column,
    ]

    index = int(
        np.argmax(values)
    )

    return (
        float(values[index]),
        float(result[index, 0]),
    )


def print_sensor_summary(
    results,
    selections,
    ids,
):
    """
    Print descriptive A_ox and X_ox peak summaries after the
    full-circuit merge.
    """

    a_column = selections.index(
        ids["A_ox"]
    )

    x_column = selections.index(
        ids["X_ox"]
    )

    print(
        "\n"
        + "=" * 72
    )

    print(
        "SENSOR SUMMARY IN FULL CIRCUIT"
    )

    print(
        "=" * 72
    )

    print(
        "\n"
        "  scenario              "
        "A_peak   t_A_peak[h]   "
        "X_peak   t_X_peak[h]"
    )

    for scenario_name in SCENARIOS:

        result = results[
            scenario_name
        ]

        a_peak, a_time = peak_summary(
            result,
            a_column,
        )

        x_peak, x_time = peak_summary(
            result,
            x_column,
        )

        print(
            f"  {scenario_name:20s}"
            f"{a_peak:9.6f}"
            f"{a_time:14.4f}"
            f"{x_peak:10.6f}"
            f"{x_time:14.4f}"
        )


# ---------------------------------------------------------------------------
# Downstream impact summary
# ---------------------------------------------------------------------------

def max_scaled_difference(
    candidate,
    frozen,
):
    """
    Maximum absolute trajectory difference scaled to the maximum
    absolute frozen trajectory magnitude.

    This is a descriptive propagation metric, not a statistical test.
    """

    max_abs_difference = float(
        np.max(
            np.abs(
                candidate
                - frozen
            )
        )
    )

    scale = max(
        1.0,
        float(
            np.max(
                np.abs(
                    frozen
                )
            )
        ),
    )

    return (
        max_abs_difference,
        max_abs_difference / scale,
    )


def print_propagation_summary(
    results,
    selections,
):
    """
    Quantify how strongly each PI scenario differs from frozen
    at every selected circuit level.
    """

    print(
        "\n"
        + "=" * 72
    )

    print(
        "MAXIMUM TRAJECTORY DIFFERENCE FROM FROZEN"
    )

    print(
        "=" * 72
    )

    frozen = results[
        "frozen"
    ]

    for scenario_name in (
        "ox_pi_reference",
        "ox_pi_systematic",
    ):

        candidate = results[
            scenario_name
        ]

        print(
            f"\n  {scenario_name}"
        )

        for column, name in enumerate(
            selections[1:],
            start=1,
        ):

            max_abs, scaled = (
                max_scaled_difference(
                    candidate[
                        :,
                        column,
                    ],
                    frozen[
                        :,
                        column,
                    ],
                )
            )

            print(
                f"    {name:25s}"
                f" max_abs={max_abs:11.4e}"
                f"  scaled={scaled:11.4e}"
            )


# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------

def validate_results(
    results,
    selections,
    ids,
):
    """
    Validate the essential invariants of the full-circuit experiment.
    """

    frozen = results[
        "frozen"
    ]

    reference = results[
        "ox_pi_reference"
    ]

    systematic = results[
        "ox_pi_systematic"
    ]

    s_column = selections.index(
        ids["S_ox"]
    )

    a_column = selections.index(
        ids["A_ox"]
    )

    # ---------------------------------------------------------------
    # Frozen input must remain constant.
    # ---------------------------------------------------------------

    frozen_s = frozen[
        :,
        s_column,
    ]

    max_frozen_s_drift = float(
        np.max(
            np.abs(
                frozen_s
                - frozen_s[0]
            )
        )
    )

    print(
        "\nFrozen S_ox drift:"
        f" {max_frozen_s_drift:.3e}"
    )

    if max_frozen_s_drift > 1e-9:
        raise RuntimeError(
            "Frozen full-circuit S_ox is not constant."
        )

    # ---------------------------------------------------------------
    # PI inputs must decrease.
    # ---------------------------------------------------------------

    for scenario_name, result in (
        (
            "ox_pi_reference",
            reference,
        ),
        (
            "ox_pi_systematic",
            systematic,
        ),
    ):

        s_values = result[
            :,
            s_column,
        ]

        if not (
            s_values[-1]
            < s_values[0]
        ):
            raise RuntimeError(
                f"{scenario_name} did not produce "
                "decaying effective OX input."
            )

    # ---------------------------------------------------------------
    # Sensor trajectories must actually differ.
    # ---------------------------------------------------------------

    if np.allclose(
        frozen[
            :,
            a_column,
        ],
        reference[
            :,
            a_column,
        ],
        rtol=1e-8,
        atol=1e-10,
    ):
        raise RuntimeError(
            "Frozen and OX reference sensor trajectories "
            "are unexpectedly identical."
        )

    if np.allclose(
        frozen[
            :,
            a_column,
        ],
        systematic[
            :,
            a_column,
        ],
        rtol=1e-8,
        atol=1e-10,
    ):
        raise RuntimeError(
            "Frozen and OX systematic sensor trajectories "
            "are unexpectedly identical."
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():

    print(
        "=" * 72
    )

    print(
        "ICHNOS — OX PI FULL-CIRCUIT IMPACT"
    )

    print(
        "=" * 72
    )

    print(
        "\nScenarios:"
    )

    for scenario_name in SCENARIOS:

        k_clear = clearance_rate(
            scenario_name,
            VARIANT,
        )

        print(
            f"  {scenario_name:20s}"
            f" k_clear = {k_clear:g} h^-1"
        )

    print(
        "\nBuilding full OX circuit with "
        "existing ichnos_core..."
    )

    rr = load_circuit()

    ids = resolve_ids(
        rr
    )

    print(
        "\nResolved merged-model IDs:"
    )

    for name, sid in ids.items():
        print(
            f"  {name:12s} -> {sid}"
        )

    reporter_ids = find_reporter_outputs(
        rr
    )

    print(
        "\nReporter outputs:"
    )

    for sid in reporter_ids:
        print(
            f"  {sid}"
        )

    results = {}
    selections = None

    for scenario_name in SCENARIOS:

        print(
            f"\nSimulating {scenario_name}..."
        )

        result, scenario_selections = simulate(
            rr,
            scenario_name,
            ids,
            reporter_ids,
        )

        if selections is None:
            selections = scenario_selections

        elif selections != scenario_selections:
            raise RuntimeError(
                "Simulation selections differ between "
                "OX PI scenarios."
            )

        results[
            scenario_name
        ] = result

    validate_results(
        results,
        selections,
        ids,
    )

    print_checkpoints(
        results,
        selections,
    )

    print_sensor_summary(
        results,
        selections,
        ids,
    )

    print_propagation_summary(
        results,
        selections,
    )

    print(
        "\n"
        + "=" * 72
    )

    print(
        "OX PI FULL-CIRCUIT PROPAGATION PASSED"
    )

    print(
        "=" * 72
    )

    print(
        "\nThe registered OX PI scenario family propagates "
        "through the merged ICHNOS circuit."
    )

    print(
        "\nCanonical OX kinetic parameters were not "
        "overridden."
    )

    print(
        "No source SBML file was modified."
    )

    print(
        "\nScientific caveat:"
    )

    print(
        "  pi_k_clear describes decay of effective sensor "
        "drive."
    )

    print(
        "  This simulation does not establish physical "
        "extracellular H2O2 clearance."
    )

    print(
        "\nThe downstream differences reported here are "
        "scenario-based consequences of the validated "
        "effective-input assumptions, not evidence that "
        "either non-zero k_clear is a unique biological "
        "parameter."
    )


if __name__ == "__main__":
    main()
    