"""Unit tests for the clinical math tool suite.

Every tool must return a clean string on both happy and error paths, and
must never raise - these tests assert both properties for each tool.
"""

from __future__ import annotations

from afyaplus.tools.clinical_math import (
    calculate_bmi,
    calculate_facility_utilization,
    calculate_medication_volume,
    calculate_pediatric_weight_dose,
)


def test_medication_volume_happy_path() -> None:
    result = calculate_medication_volume.invoke(
        {"dose_mg": 500, "concentration_mg_per_ml": 250}
    )
    assert "2.00 mL" in result


def test_medication_volume_rejects_zero_concentration() -> None:
    result = calculate_medication_volume.invoke(
        {"dose_mg": 500, "concentration_mg_per_ml": 0}
    )
    assert result.startswith("Error")


def test_medication_volume_rejects_negative_dose() -> None:
    result = calculate_medication_volume.invoke(
        {"dose_mg": -10, "concentration_mg_per_ml": 250}
    )
    assert result.startswith("Error")


def test_pediatric_dose_within_safety_cap() -> None:
    result = calculate_pediatric_weight_dose.invoke(
        {"weight_kg": 20, "mg_per_kg": 10, "max_dose_mg": 500}
    )
    assert "200.0 mg" in result
    assert "exceeds" not in result


def test_pediatric_dose_flags_when_exceeding_safety_cap() -> None:
    result = calculate_pediatric_weight_dose.invoke(
        {"weight_kg": 40, "mg_per_kg": 15, "max_dose_mg": 400}
    )
    assert "exceeds" in result
    assert "Escalate" in result


def test_pediatric_dose_rejects_implausible_weight() -> None:
    result = calculate_pediatric_weight_dose.invoke(
        {"weight_kg": -5, "mg_per_kg": 10, "max_dose_mg": 500}
    )
    assert result.startswith("Error")


def test_bmi_happy_path() -> None:
    result = calculate_bmi.invoke({"weight_kg": 70, "height_m": 1.75})
    assert "22.9" in result
    assert "Normal weight" in result


def test_bmi_rejects_zero_height() -> None:
    result = calculate_bmi.invoke({"weight_kg": 70, "height_m": 0})
    assert result.startswith("Error")


def test_bmi_rejects_height_given_in_centimetres() -> None:
    result = calculate_bmi.invoke({"weight_kg": 70, "height_m": 175})
    assert result.startswith("Error")


def test_facility_utilization_happy_path() -> None:
    result = calculate_facility_utilization.invoke(
        {"active_beds": 84, "total_beds": 100}
    )
    assert "84.0%" in result


def test_facility_utilization_flags_surge_threshold() -> None:
    result = calculate_facility_utilization.invoke(
        {"active_beds": 95, "total_beds": 100}
    )
    assert "surge-staffing" in result


def test_facility_utilization_rejects_zero_total_beds() -> None:
    result = calculate_facility_utilization.invoke(
        {"active_beds": 5, "total_beds": 0}
    )
    assert result.startswith("Error")


def test_facility_utilization_rejects_active_beds_exceeding_total() -> None:
    result = calculate_facility_utilization.invoke(
        {"active_beds": 120, "total_beds": 100}
    )
    assert result.startswith("Error")
