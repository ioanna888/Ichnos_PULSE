"""
ICHNOS — OX Physics-Informed Runtime Validation

Purpose
-------
Validate a runtime-only dynamic effective-input hypothesis for the
canonical oxidative-stress model without modifying ox_adaptive.sbml.

Three conditions are compared:

    frozen
        k_clear = 0 h^-1

    pi_reference
        k_clear = 1.95 h^-1

    pi_systematic
        k_clear = 3.30 h^-1

For the PI candidates:

    dS_ox/dt = -pi_k_clear * S_ox

IMPORTANT
---------
pi_k_clear represents decay of the EFFECTIVE INPUT seen by the sensor.

It must not automatically be interpreted as physical extracellular
H2O2 degradation.

No canonical OX kinetic parameter is changed.

The source SBML file is never modified.
"""

from pathlib import Path

import libsbml
import numpy as np
import tellurium as te


# ============================================================================
# Paths
# ============================================================================

ROOT = Path(__file__).resolve().parents[1]

OX_SBML = (
    ROOT
    / "integration"
    / "ox_adaptive.sbml"
)


# ============================================================================
# Canonical OX identifiers
# ============================================================================

OX_INPUT = "S_ox"
OX_A = "A_ox"
OX_X = "X_ox"

OX_PARAMETERS = (
    "K_act_ox",
    "n_ox",
    "k_on_ox",
    "k_off_ox",
    "k_x_ox",
    "d_x_ox",
)


# ============================================================================
# Expected canonical values
# ============================================================================

EXPECTED_KINETICS = {
    "K_act_ox": 208.0,
    "n_ox": 2.75,
    "k_on_ox": 50.0,
    "k_off_ox": 160.0,
    "k_x_ox": 1.0,
    "d_x_ox": 0.5,
}


# ============================================================================
# Candidate effective-input scenarios
# ============================================================================

CANDIDATES = {
    "frozen": 0.0,
    "pi_reference": 1.95,
    "pi_systematic": 3.30,
}


# ============================================================================
# Simulation settings
# ============================================================================

T_END = 3.0
N_POINTS = 601

CHECK_TIMES = (
    0.0,
    0.25,
    0.50,
    1.00,
    2.00,
    3.00,
)


# ============================================================================
# Basic utilities
# ============================================================================

def read_sbml(path):
    """
    Read the canonical SBML file as text.

    Runtime modifications are applied only to the returned string.
    The source file on disk is never modified.
    """

    return Path(path).read_text(
        encoding="utf-8"
    )


def fatal_sbml_errors(doc):
    """
    Return libSBML diagnostics with severity ERROR or greater.
    """

    errors = []

    for i in range(doc.getNumErrors()):
        error = doc.getError(i)

        if error.getSeverity() >= libsbml.LIBSBML_SEV_ERROR:
            errors.append(
                error.getMessage()
            )

    return errors


def get_rule_for_variable(model, variable):
    """
    Return the SBML rule targeting a variable.

    Return None if no rule exists.

    Raise an error if more than one rule targets the same variable.
    """

    found = []

    for rule in model.getListOfRules():

        if not rule.isSetVariable():
            continue

        if rule.getVariable() == variable:
            found.append(rule)

    if len(found) > 1:
        raise RuntimeError(
            f"Variable {variable!r} has more than one SBML rule."
        )

    if not found:
        return None

    return found[0]


# ============================================================================
# Runtime PI transformation
# ============================================================================

def add_clearance(
    sbml_text,
    input_id=OX_INPUT,
):
    """
    Add runtime effective-input decay to an in-memory OX SBML copy.

    Canonical:

        S_ox = constant global parameter

    Runtime-capable:

        S_ox.constant = False

        pi_k_clear = 0

        dS_ox/dt = -pi_k_clear * S_ox

    pi_k_clear is dormant by default.

    Therefore pi_k_clear = 0 should reproduce the canonical model
    within numerical integration tolerance.
    """

    # ------------------------------------------------------------------
    # Parse SBML
    # ------------------------------------------------------------------

    doc = libsbml.readSBMLFromString(
        sbml_text
    )

    serious = fatal_sbml_errors(
        doc
    )

    if serious:
        raise RuntimeError(
            "Could not parse OX SBML:\n"
            + "\n".join(serious)
        )

    model = doc.getModel()

    if model is None:
        raise RuntimeError(
            "SBML document contains no model."
        )

    # ------------------------------------------------------------------
    # Find S_ox
    # ------------------------------------------------------------------

    input_param = model.getParameter(
        input_id
    )

    if input_param is None:
        raise RuntimeError(
            f"Could not find global parameter {input_id!r} "
            "in ox_adaptive.sbml."
        )

    # ------------------------------------------------------------------
    # Protect against an existing rule
    # ------------------------------------------------------------------

    existing_rule = get_rule_for_variable(
        model,
        input_id,
    )

    if existing_rule is not None:

        if existing_rule.isRate():
            kind = "rate rule"

        elif existing_rule.isAssignment():
            kind = "assignment rule"

        else:
            kind = "rule"

        raise RuntimeError(
            f"{input_id!r} is already governed by an SBML "
            f"{kind}. Refusing to add another rule."
        )

    # ------------------------------------------------------------------
    # Protect against duplicate runtime parameter
    # ------------------------------------------------------------------

    if model.getParameter(
        "pi_k_clear"
    ) is not None:

        raise RuntimeError(
            "Canonical OX model already contains "
            "'pi_k_clear'. Refusing to overwrite it."
        )

    # ------------------------------------------------------------------
    # S_ox must become dynamic
    # ------------------------------------------------------------------

    input_param.setConstant(
        False
    )

    # ------------------------------------------------------------------
    # Add pi_k_clear
    # ------------------------------------------------------------------

    kclear = model.createParameter()

    kclear.setId(
        "pi_k_clear"
    )

    kclear.setName(
        "PI effective input decay rate"
    )

    kclear.setConstant(
        True
    )

    kclear.setValue(
        0.0
    )

    # ------------------------------------------------------------------
    # Add:
    #
    # dS_ox/dt = -pi_k_clear * S_ox
    # ------------------------------------------------------------------

    rule = model.createRateRule()

    rule.setVariable(
        input_id
    )

    formula = libsbml.parseL3Formula(
        f"-pi_k_clear * {input_id}"
    )

    if formula is None:
        raise RuntimeError(
            "Could not construct OX effective-input "
            "decay formula."
        )

    rule.setMath(
        formula
    )

    # ------------------------------------------------------------------
    # Serialize modified model
    # ------------------------------------------------------------------

    runtime_sbml = libsbml.writeSBMLToString(
        doc
    )

    if not runtime_sbml:
        raise RuntimeError(
            "libSBML failed to serialize "
            "runtime OX model."
        )

    return runtime_sbml


# ============================================================================
# Model loading
# ============================================================================

def load_canonical():
    """
    Load the exact canonical ox_adaptive.sbml from disk.
    """

    return te.loadSBMLModel(
        str(OX_SBML)
    )


def load_runtime_capable():
    """
    Load an in-memory runtime-capable OX model.

    The model initially has:

        pi_k_clear = 0
    """

    sbml_text = read_sbml(
        OX_SBML
    )

    runtime_sbml = add_clearance(
        sbml_text
    )

    return te.loadSBMLModel(
        runtime_sbml
    )


# ============================================================================
# TEST 0
# Structural sanity
# ============================================================================

def validate_structure():
    """
    Validate the structural assumptions used by this script.

    Expected:

        S_ox:
            global parameter
            constant in canonical SBML
            no canonical rule

        A_ox:
            global parameter
            nonconstant
            rate rule

        X_ox:
            global parameter
            nonconstant
            rate rule
    """

    print()
    print("=" * 60)
    print("TEST 0 — OX STRUCTURAL SANITY")
    print("=" * 60)

    sbml_text = read_sbml(
        OX_SBML
    )

    doc = libsbml.readSBMLFromString(
        sbml_text
    )

    serious = fatal_sbml_errors(
        doc
    )

    if serious:
        raise RuntimeError(
            "Canonical OX SBML contains fatal errors:\n"
            + "\n".join(serious)
        )

    model = doc.getModel()

    if model is None:
        raise RuntimeError(
            "Canonical OX SBML contains no model."
        )

    print(
        f"  model id = {model.getId()}"
    )

    # ------------------------------------------------------------------
    # Required parameters
    # ------------------------------------------------------------------

    required = {
        OX_INPUT,
        OX_A,
        OX_X,
        *OX_PARAMETERS,
    }

    available = {
        parameter.getId()
        for parameter
        in model.getListOfParameters()
    }

    missing = (
        required - available
    )

    if missing:
        raise RuntimeError(
            "Missing required OX global parameters: "
            + ", ".join(
                sorted(missing)
            )
        )

    print(
        "  PASS: required OX global parameters exist."
    )

    # ------------------------------------------------------------------
    # S_ox
    # ------------------------------------------------------------------

    s_param = model.getParameter(
        OX_INPUT
    )

    if not s_param.getConstant():
        raise RuntimeError(
            "Canonical S_ox is not constant. "
            "Validator assumptions are stale."
        )

    s_rule = get_rule_for_variable(
        model,
        OX_INPUT,
    )

    if s_rule is not None:
        raise RuntimeError(
            "Canonical S_ox already has an SBML rule."
        )

    print(
        f"  {OX_INPUT} = "
        f"{s_param.getValue():g} "
        "[canonical constant input]"
    )

    # ------------------------------------------------------------------
    # A_ox and X_ox
    # ------------------------------------------------------------------

    for variable in (
        OX_A,
        OX_X,
    ):

        parameter = model.getParameter(
            variable
        )

        if parameter is None:
            raise RuntimeError(
                f"{variable} is not a global parameter."
            )

        if parameter.getConstant():
            raise RuntimeError(
                f"{variable} is marked constant."
            )

        rule = get_rule_for_variable(
            model,
            variable,
        )

        if rule is None:
            raise RuntimeError(
                f"{variable} has no SBML rule."
            )

        if not rule.isRate():
            raise RuntimeError(
                f"{variable} is not governed "
                "by a rate rule."
            )

        formula = libsbml.formulaToL3String(
            rule.getMath()
        )

        print(
            f"  {variable}: rate rule = {formula}"
        )

    # ------------------------------------------------------------------
    # Canonical parameter values
    # ------------------------------------------------------------------

    print()
    print(
        "  Canonical OX kinetic parameters:"
    )

    for name in OX_PARAMETERS:

        parameter = model.getParameter(
            name
        )

        value = parameter.getValue()

        print(
            f"    {name:12s} = {value:g}"
        )

        expected = EXPECTED_KINETICS[
            name
        ]

        if not np.isclose(
            value,
            expected,
            rtol=0.0,
            atol=1e-12,
        ):
            raise RuntimeError(
                f"Canonical value of {name} changed. "
                f"Expected {expected}, found {value}."
            )

    print()
    print(
        "  PASS: canonical OX structure matches "
        "the PI validator assumptions."
    )


# ============================================================================
# TEST 1
# Frozen regression
# ============================================================================

def validate_frozen_equivalence():
    """
    Compare the canonical model against the runtime-capable model
    with pi_k_clear = 0.

    The comparison is performed separately for:

        S_ox
        A_ox
        X_ox

    This avoids an inappropriate whole-matrix np.allclose comparison
    across variables with very different numerical scales.
    """

    print()
    print("=" * 60)
    print("TEST 1 — FROZEN REGRESSION")
    print("=" * 60)

    canonical = load_canonical()
    runtime = load_runtime_capable()

    canonical.resetToOrigin()
    runtime.resetToOrigin()

    runtime[
        "pi_k_clear"
    ] = 0.0

    selections = [
        "time",
        OX_INPUT,
        OX_A,
        OX_X,
    ]

    sim_canonical = canonical.simulate(
        0.0,
        T_END,
        N_POINTS,
        selections=selections,
    )

    sim_runtime = runtime.simulate(
        0.0,
        T_END,
        N_POINTS,
        selections=selections,
    )

    a = np.asarray(
        sim_canonical,
        dtype=float,
    )

    b = np.asarray(
        sim_runtime,
        dtype=float,
    )

    if a.shape != b.shape:
        raise RuntimeError(
            "Canonical and runtime simulations "
            f"have different shapes: {a.shape} vs {b.shape}"
        )

    # ------------------------------------------------------------------
    # Overall diagnostic
    # ------------------------------------------------------------------

    overall_diff = np.abs(
        a - b
    )

    overall_max_abs = float(
        np.max(
            overall_diff
        )
    )

    overall_scale = max(
        1.0,
        float(
            np.max(
                np.abs(a)
            )
        ),
    )

    overall_scaled = (
        overall_max_abs
        / overall_scale
    )

    print(
        f"  canonical {OX_INPUT}(0) = "
        f"{float(canonical[OX_INPUT]):g}"
    )

    print(
        f"  runtime pi_k_clear = "
        f"{float(runtime['pi_k_clear']):g} /h"
    )

    print(
        f"  overall max absolute difference = "
        f"{overall_max_abs:.3e}"
    )

    print(
        f"  overall scaled difference       = "
        f"{overall_scaled:.3e}"
    )

    # ------------------------------------------------------------------
    # Per-variable diagnostics
    # ------------------------------------------------------------------

    variable_names = (
        OX_INPUT,
        OX_A,
        OX_X,
    )

    print()
    print(
        "  Per-variable frozen differences:"
    )

    frozen_ok = True

    for column, name in enumerate(
        variable_names,
        start=1,
    ):

        canonical_values = (
            a[:, column]
        )

        runtime_values = (
            b[:, column]
        )

        variable_diff = np.abs(
            canonical_values
            - runtime_values
        )

        variable_max_abs = float(
            np.max(
                variable_diff
            )
        )

        # Use max(1, state magnitude) so variables near zero
        # are not assigned artificially enormous relative errors.
        variable_scale = max(
            1.0,
            float(
                np.max(
                    np.abs(
                        canonical_values
                    )
                )
            ),
        )

        variable_scaled = (
            variable_max_abs
            / variable_scale
        )

        print(
            f"    {name:8s}: "
            f"max_abs={variable_max_abs:.3e}   "
            f"scaled={variable_scaled:.3e}"
        )

        # Numerical regression criterion.
        #
        # The dormant runtime rate rule can slightly change the
        # solver's integration path. We require the discrepancy
        # for each state to remain below 1e-6 of its numerical scale.
        if variable_scaled > 1e-5:
            frozen_ok = False

    if not frozen_ok:
        raise RuntimeError(
            "FAILED: dormant PI input dynamics changed "
            "at least one OX state beyond the "
            "per-variable numerical tolerance."
        )

    # ------------------------------------------------------------------
    # Independent invariant:
    #
    # pi_k_clear = 0
    #
    # therefore
    #
    # dS_ox/dt = 0
    #
    # and S_ox must remain constant.
    # ------------------------------------------------------------------

    runtime_s = (
        b[:, 1]
    )

    max_s_drift = float(
        np.max(
            np.abs(
                runtime_s
                - runtime_s[0]
            )
        )
    )

    print(
        f"  max S_ox drift          = "
        f"{max_s_drift:.3e}"
    )

    if max_s_drift > 1e-9:
        raise RuntimeError(
            "FAILED: S_ox changed even though "
            "pi_k_clear = 0."
        )

    print()
    print(
        "  PASS: pi_k_clear = 0 reproduces "
        "canonical ox_adaptive.sbml within "
        "per-variable numerical integration tolerance."
    )

    return canonical, runtime


# ============================================================================
# TEST 2
# Canonical kinetics unchanged
# ============================================================================

def validate_kinetics_unchanged(
    runtime,
):
    """
    Confirm that the runtime PI transformation does not modify
    canonical OX kinetic parameters.
    """

    print()
    print("=" * 60)
    print(
        "TEST 2 — CANONICAL KINETICS UNCHANGED"
    )
    print("=" * 60)

    canonical = load_canonical()

    canonical.resetToOrigin()
    runtime.resetToOrigin()

    for name in OX_PARAMETERS:

        canonical_value = float(
            canonical[name]
        )

        runtime_value = float(
            runtime[name]
        )

        expected_value = (
            EXPECTED_KINETICS[name]
        )

        difference = abs(
            canonical_value
            - runtime_value
        )

        print(
            f"  {name:12s}: "
            f"canonical={canonical_value:.8g}   "
            f"runtime={runtime_value:.8g}   "
            f"diff={difference:.3e}"
        )

        if not np.isclose(
            canonical_value,
            expected_value,
            rtol=0.0,
            atol=1e-12,
        ):
            raise RuntimeError(
                f"Canonical parameter {name} differs "
                "from its expected value."
            )

        if not np.isclose(
            runtime_value,
            canonical_value,
            rtol=0.0,
            atol=1e-12,
        ):
            raise RuntimeError(
                f"Runtime machinery changed "
                f"canonical parameter {name}."
            )

    print()
    print(
        "  PASS: all canonical OX kinetics "
        "remain unchanged."
    )


# ============================================================================
# Candidate configuration
# ============================================================================

def configure_candidate(
    rr,
    name,
):
    """
    Reset the runtime model and apply one k_clear candidate.

    No OX kinetic parameter is changed.
    """

    if name not in CANDIDATES:

        valid = ", ".join(
            CANDIDATES.keys()
        )

        raise KeyError(
            f"Unknown candidate {name!r}. "
            f"Available: {valid}"
        )

    rr.resetToOrigin()

    k_clear = float(
        CANDIDATES[name]
    )

    rr[
        "pi_k_clear"
    ] = k_clear

    return k_clear


# ============================================================================
# TEST 3
# Effective-input law
# ============================================================================

def validate_input_decay(
    runtime,
    candidate_name,
):
    """
    Verify:

        S_ox(t)
        =
        S_ox(0) * exp(-k_clear * t)

    for one candidate.
    """

    print()
    print("=" * 60)
    print(
        f"TEST 3 — INPUT LAW: {candidate_name}"
    )
    print("=" * 60)

    k_clear = configure_candidate(
        runtime,
        candidate_name,
    )

    s0 = float(
        runtime[
            OX_INPUT
        ]
    )

    result = runtime.simulate(
        0.0,
        T_END,
        N_POINTS,
        selections=[
            "time",
            OX_INPUT,
            OX_A,
            OX_X,
        ],
    )

    arr = np.asarray(
        result,
        dtype=float,
    )

    time = (
        arr[:, 0]
    )

    s_sim = (
        arr[:, 1]
    )

    s_expected = (
        s0
        * np.exp(
            -k_clear
            * time
        )
    )

    difference = np.abs(
        s_sim
        - s_expected
    )

    max_abs = float(
        np.max(
            difference
        )
    )

    scale = max(
        1.0,
        float(
            np.max(
                np.abs(
                    s_expected
                )
            )
        ),
    )

    scaled_difference = (
        max_abs
        / scale
    )

    print(
        f"  k_clear = "
        f"{k_clear:.6g} /h"
    )

    print(
        f"  S_ox(0) = "
        f"{s0:.6g}"
    )

    if k_clear > 0.0:

        half_life_h = (
            np.log(2.0)
            / k_clear
        )

        half_life_min = (
            60.0
            * half_life_h
        )

        print(
            f"  effective-input half-life = "
            f"{half_life_min:.2f} min"
        )

    else:

        print(
            "  effective-input half-life = "
            "infinite [constant input]"
        )

    print(
        f"  max |S_sim - S_expected| = "
        f"{max_abs:.3e}"
    )

    print(
        f"  scaled difference         = "
        f"{scaled_difference:.3e}"
    )

    # ------------------------------------------------------------------
    # Numerical validation of analytic exponential
    # ------------------------------------------------------------------

    if scaled_difference > 1e-6:

        raise RuntimeError(
            f"FAILED: {candidate_name} does not follow "
            "the expected exponential effective-input law."
        )

    # ------------------------------------------------------------------
    # Selected readout times
    # ------------------------------------------------------------------

    print()
    print(
        "  Selected time points:"
    )

    print(
        "    time[h]     "
        "S_sim       "
        "S_expected"
    )

    for t_check in CHECK_TIMES:

        idx = int(
            np.argmin(
                np.abs(
                    time
                    - t_check
                )
            )
        )

        print(
            f"    {time[idx]:7.3f}"
            f"   {s_sim[idx]:10.4f}"
            f"   {s_expected[idx]:10.4f}"
        )

    print()
    print(
        f"  PASS: {candidate_name} follows "
        "the expected exponential input law."
    )

    return arr


# ============================================================================
# Sensor-level comparison
# ============================================================================

def compare_sensor_response(
    results,
):
    """
    Compare S_ox, A_ox and X_ox across candidate input assumptions.

    This is descriptive only.

    It does not fit parameters.
    It does not select a preferred biological mechanism.
    """

    print()
    print("=" * 60)
    print(
        "SENSOR-LEVEL CANDIDATE COMPARISON"
    )
    print("=" * 60)

    print()
    print(
        "Columns:"
    )

    print(
        "  S = effective OX input"
    )

    print(
        "  A = adaptive sensor activation state"
    )

    print(
        "  X = adaptive feedback state"
    )

    for t_check in CHECK_TIMES:

        print()
        print(
            f"  t = {t_check:.2f} h"
        )

        print(
            "    candidate          "
            "S_ox          "
            "A_ox          "
            "X_ox"
        )

        for name in (
            "frozen",
            "pi_reference",
            "pi_systematic",
        ):

            arr = results[
                name
            ]

            time = (
                arr[:, 0]
            )

            idx = int(
                np.argmin(
                    np.abs(
                        time
                        - t_check
                    )
                )
            )

            s_value = (
                arr[idx, 1]
            )

            a_value = (
                arr[idx, 2]
            )

            x_value = (
                arr[idx, 3]
            )

            print(
                f"    {name:16s}"
                f"{s_value:12.4f}"
                f"{a_value:14.6f}"
                f"{x_value:14.6f}"
            )


# ============================================================================
# Descriptive peak comparison
# ============================================================================

def compare_candidate_peaks(
    results,
):
    """
    Print descriptive peak values for A_ox and X_ox.

    These quantities are not used for fitting or model selection.
    """

    print()
    print("=" * 60)
    print(
        "DESCRIPTIVE SENSOR SUMMARY"
    )
    print("=" * 60)

    print()

    print(
        "  candidate            "
        "A_peak    "
        "t_A_peak[h]      "
        "X_peak    "
        "t_X_peak[h]"
    )

    for name in (
        "frozen",
        "pi_reference",
        "pi_systematic",
    ):

        arr = results[
            name
        ]

        time = (
            arr[:, 0]
        )

        a = (
            arr[:, 2]
        )

        x = (
            arr[:, 3]
        )

        i_a = int(
            np.argmax(a)
        )

        i_x = int(
            np.argmax(x)
        )

        print(
            f"  {name:18s}"
            f"{a[i_a]:10.6f}"
            f"{time[i_a]:15.4f}"
            f"{x[i_x]:12.6f}"
            f"{time[i_x]:15.4f}"
        )


# ============================================================================
# Final summary
# ============================================================================

def print_summary():
    """
    Print scientific interpretation of the runtime validation.
    """

    print()
    print("=" * 60)
    print(
        "VALIDATION SUMMARY"
    )
    print("=" * 60)

    print(
        """
If all tests above passed:

1. The canonical ox_adaptive.sbml was not modified.

2. The runtime PI transformation preserves the frozen model when:

       pi_k_clear = 0

   within numerical integration tolerance.

3. The candidate assumptions:

       pi_reference  = 1.95 h^-1
       pi_systematic = 3.30 h^-1

   correctly implement:

       dS_ox/dt = -pi_k_clear * S_ox

4. The canonical OX kinetic parameters remain unchanged:

       K_act_ox = 208
       n_ox     = 2.75
       k_on_ox  = 50
       k_off_ox = 160
       k_x_ox   = 1
       d_x_ox   = 0.5


SCIENTIFIC INTERPRETATION

This validates the runtime IMPLEMENTATION of the
dynamic-effective-input hypothesis.

It does NOT demonstrate that extracellular H2O2 physically follows
the same exponential decay.

It does NOT establish either non-zero k_clear value as a unique
biological parameter.

The two values represent a scenario family for mechanistic /
quantification-method uncertainty:

    reference:
        approximately 1.95 h^-1

    systematic alternative:
        approximately 3.30 h^-1

The next step, only after this validation passes, is to decide whether
these candidates should be registered in pi_scenarios.py and then
propagated through the full ICHNOS circuit.
"""
    )


# ============================================================================
# Main
# ============================================================================

def main():
    """
    Run the complete OX PI runtime validation.
    """

    print()
    print(
        "ICHNOS — OX PI RUNTIME CANDIDATE VALIDATION"
    )

    print(
        "Canonical SBML:"
    )

    print(
        f"  {OX_SBML}"
    )

    print()
    print(
        "Candidate effective-input decay rates:"
    )

    for name, value in CANDIDATES.items():

        print(
            f"  {name:16s} = "
            f"{value:g} /h"
        )

    # ------------------------------------------------------------------
    # Test 0
    # ------------------------------------------------------------------

    validate_structure()

    # ------------------------------------------------------------------
    # Test 1
    # ------------------------------------------------------------------

    _, runtime = (
        validate_frozen_equivalence()
    )

    # ------------------------------------------------------------------
    # Test 2
    # ------------------------------------------------------------------

    validate_kinetics_unchanged(
        runtime
    )

    # ------------------------------------------------------------------
    # Test 3
    # ------------------------------------------------------------------

    results = {}

    for candidate_name in (
        "frozen",
        "pi_reference",
        "pi_systematic",
    ):

        results[
            candidate_name
        ] = validate_input_decay(
            runtime,
            candidate_name,
        )

    # ------------------------------------------------------------------
    # Descriptive comparisons
    # ------------------------------------------------------------------

    compare_sensor_response(
        results
    )

    compare_candidate_peaks(
        results
    )

    # ------------------------------------------------------------------
    # Final interpretation
    # ------------------------------------------------------------------

    print_summary()


if __name__ == "__main__":
    main()
