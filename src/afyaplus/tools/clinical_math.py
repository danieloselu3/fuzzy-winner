"""Dynamic functional tooling: safe clinical/operational math for the agent.

Every function here is wrapped in ``@tool`` so the model can discover and
call it, is fully type-hinted so the model receives a precise JSON
schema, and never raises: a division-by-zero or an out-of-range value in
a dosage calculator must never crash the agent loop mid-conversation, so
every failure path returns a clean, descriptive error string instead.
"""

from __future__ import annotations

from langchain_core.tools import tool

# Clinical Triage Protocols (AP-CLIN-2026-01) section 3: pediatric dosing
# must be capped at the medication's published maximum single dose rather
# than silently returning an unsafe number.
_PEDIATRIC_MAX_AGE_YEARS = 12


@tool
def calculate_medication_volume(dose_mg: float, concentration_mg_per_ml: float) -> str:
    """Calculates the injection/oral volume (in mL) needed to deliver a
    target medication dose, given the medication's concentration.

    Use this tool when a clinician or patient asks how many millilitres
    of a liquid medication to draw up or administer for a known dose in
    milligrams. Do not use it for weight-based pediatric dosing; use
    calculate_pediatric_weight_dose for that instead.

    Args:
        dose_mg: The target dose in milligrams. Must be positive.
        concentration_mg_per_ml: The medication's concentration in
            milligrams per millilitre. Must be positive.
    """
    try:
        if dose_mg <= 0:
            return "Error: dose_mg must be greater than zero."
        if concentration_mg_per_ml <= 0:
            return "Error: concentration_mg_per_ml must be greater than zero."
        volume_ml = dose_mg / concentration_mg_per_ml
        return f"Administer {volume_ml:.2f} mL to deliver a {dose_mg:g} mg dose."
    except (TypeError, ValueError) as error:
        return f"Error computing medication volume: {error}"


@tool
def calculate_pediatric_weight_dose(
    weight_kg: float, mg_per_kg: float, max_dose_mg: float
) -> str:
    """Calculates a weight-based pediatric medication dose in milligrams,
    capped at the medication's maximum single dose.

    Use this tool for any dosing question involving a child, or whenever
    a dose must be computed per kilogram of body weight. Per AfyaPlus
    clinical protocol, the result is capped at max_dose_mg and the tool
    flags when the raw calculation would have exceeded that cap, rather
    than silently returning an unsafe number.

    Args:
        weight_kg: Patient body weight in kilograms. Must be positive
            and clinically plausible (<= 150 kg for a pediatric patient).
        mg_per_kg: Dose rate in milligrams per kilogram. Must be positive.
        max_dose_mg: The medication's published maximum single dose in
            milligrams. Must be positive.
    """
    try:
        if weight_kg <= 0 or weight_kg > 150:
            return "Error: weight_kg must be a plausible positive pediatric weight (<= 150 kg)."
        if mg_per_kg <= 0:
            return "Error: mg_per_kg must be greater than zero."
        if max_dose_mg <= 0:
            return "Error: max_dose_mg must be greater than zero."

        raw_dose_mg = weight_kg * mg_per_kg
        if raw_dose_mg > max_dose_mg:
            return (
                f"Calculated dose {raw_dose_mg:.1f} mg exceeds the maximum safe single "
                f"dose of {max_dose_mg:g} mg. Capped dose: {max_dose_mg:g} mg. "
                "Escalate to a licensed clinician before administering."
            )
        return f"Weight-based dose: {raw_dose_mg:.1f} mg (within the {max_dose_mg:g} mg safety cap)."
    except (TypeError, ValueError) as error:
        return f"Error computing pediatric dose: {error}"


@tool
def calculate_bmi(weight_kg: float, height_m: float) -> str:
    """Calculates Body Mass Index (BMI) from weight and height and reports
    the standard WHO weight category.

    Use this tool when the user provides a weight in kilograms and a
    height in metres and asks for BMI or a general weight-category
    assessment. This is an administrative metric, not a diagnosis.

    Args:
        weight_kg: Body weight in kilograms. Must be positive.
        height_m: Height in metres. Must be positive (e.g. 1.7, not 170).
    """
    try:
        if weight_kg <= 0:
            return "Error: weight_kg must be greater than zero."
        if height_m <= 0:
            return "Error: height_m must be greater than zero."
        if height_m > 3:
            return "Error: height_m looks like it was given in centimetres; provide height in metres."

        bmi = weight_kg / (height_m**2)
        if bmi < 18.5:
            category = "Underweight"
        elif bmi < 25:
            category = "Normal weight"
        elif bmi < 30:
            category = "Overweight"
        else:
            category = "Obese"
        return f"BMI: {bmi:.1f} ({category})."
    except (TypeError, ValueError, ZeroDivisionError) as error:
        return f"Error computing BMI: {error}"


@tool
def calculate_facility_utilization(active_beds: int, total_beds: int) -> str:
    """Calculates ward bed-capacity utilisation as a percentage and flags
    wards operating above the 90% surge-staffing threshold.

    Use this tool for operational/administrative capacity questions
    about a clinic ward, not for patient-level clinical questions.

    Args:
        active_beds: Number of currently occupied beds. Must be
            non-negative and no greater than total_beds.
        total_beds: Total bed capacity of the ward. Must be greater
            than zero.
    """
    try:
        if total_beds <= 0:
            return "Error: total_beds must be greater than zero."
        if active_beds < 0:
            return "Error: active_beds must be non-negative."
        if active_beds > total_beds:
            return "Error: active_beds cannot exceed total_beds."

        utilization_pct = (active_beds / total_beds) * 100
        flag = (
            " Above the 90% surge-staffing threshold - flag to the regional operations director."
            if utilization_pct > 90
            else ""
        )
        return f"Utilisation: {utilization_pct:.1f}%.{flag}"
    except (TypeError, ValueError, ZeroDivisionError) as error:
        return f"Error computing facility utilisation: {error}"
