import pandas as pd
import pytest
from src.metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)


@pytest.fixture
def base_df():
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
            "overtime": ["Yes", "No", "Yes", "No"],
            "monthly_income": [3000, 5000, 4000, 6000],
            "job_satisfaction": [1, 3, 2, 4],
        }
    )


# --- attrition_rate ---

def test_attrition_rate_returns_expected_percent(base_df):
    assert attrition_rate(base_df) == 50.0


def test_attrition_rate_all_left():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["Yes", "Yes"]})
    assert attrition_rate(df) == 100.0


def test_attrition_rate_none_left():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["No", "No"]})
    assert attrition_rate(df) == 0.0


# --- attrition_by_department ---

def test_attrition_by_department_returns_expected_columns(base_df):
    result = attrition_by_department(base_df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_values(base_df):
    result = attrition_by_department(base_df).set_index("department")
    assert result.loc["Sales", "employees"] == 2
    assert result.loc["Sales", "leavers"] == 1
    assert result.loc["Sales", "attrition_rate"] == 50.0
    assert result.loc["HR", "employees"] == 2
    assert result.loc["HR", "leavers"] == 1
    assert result.loc["HR", "attrition_rate"] == 50.0


def test_attrition_by_department_sorted_descending():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5],
            "department": ["Sales", "Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "Yes", "No", "No", "No"],
        }
    )
    result = attrition_by_department(df)
    rates = list(result["attrition_rate"])
    assert rates == sorted(rates, reverse=True)


# --- attrition_by_overtime ---

def test_attrition_by_overtime_returns_expected_columns(base_df):
    result = attrition_by_overtime(base_df)
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]


def test_attrition_by_overtime_values(base_df):
    # overtime=Yes: employees 1 (left) and 3 (stayed) → 50%
    # overtime=No:  employees 2 (stayed) and 4 (left)  → 50%
    result = attrition_by_overtime(base_df).set_index("overtime")
    assert result.loc["Yes", "employees"] == 2
    assert result.loc["Yes", "leavers"] == 1
    assert result.loc["Yes", "attrition_rate"] == 50.0


def test_attrition_by_overtime_high_overtime_rate():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "overtime": ["Yes", "Yes", "No", "No"],
            "attrition": ["Yes", "Yes", "No", "No"],
        }
    )
    result = attrition_by_overtime(df).set_index("overtime")
    assert result.loc["Yes", "attrition_rate"] == 100.0
    assert result.loc["No", "attrition_rate"] == 0.0


# --- average_income_by_attrition ---

def test_average_income_by_attrition_returns_expected_columns(base_df):
    result = average_income_by_attrition(base_df)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]


def test_average_income_by_attrition_values(base_df):
    # leavers: employees 1 (3000) and 4 (6000) → avg 4500
    # stayers: employees 2 (5000) and 3 (4000) → avg 4500
    result = average_income_by_attrition(base_df).set_index("attrition")
    assert result.loc["Yes", "avg_monthly_income"] == 4500.0
    assert result.loc["No", "avg_monthly_income"] == 4500.0


def test_average_income_leavers_earn_less():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "attrition": ["Yes", "Yes", "No", "No"],
            "monthly_income": [2000, 3000, 6000, 8000],
        }
    )
    result = average_income_by_attrition(df).set_index("attrition")
    assert result.loc["Yes", "avg_monthly_income"] < result.loc["No", "avg_monthly_income"]


# --- satisfaction_summary ---

def test_satisfaction_summary_returns_expected_columns(base_df):
    result = satisfaction_summary(base_df)
    assert list(result.columns) == ["job_satisfaction", "total_employees", "leavers", "attrition_rate"]


def test_satisfaction_summary_rates_are_per_group_not_global():
    # 4 employees, all in satisfaction group 1, all left → rate should be 100%, not 400%
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "job_satisfaction": [1, 1, 1, 1],
            "attrition": ["Yes", "Yes", "Yes", "Yes"],
        }
    )
    result = satisfaction_summary(df)
    assert result.iloc[0]["attrition_rate"] == 100.0


def test_satisfaction_summary_rates_do_not_sum_to_100(base_df):
    # Each group rate should reflect per-group risk, so the sum is not meaningful as ~100
    result = satisfaction_summary(base_df)
    total = result["attrition_rate"].sum()
    assert total != pytest.approx(100.0)


def test_satisfaction_summary_sorted_by_satisfaction(base_df):
    result = satisfaction_summary(base_df)
    scores = list(result["job_satisfaction"])
    assert scores == sorted(scores)


def test_satisfaction_summary_values():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "job_satisfaction": [1, 1, 2, 2],
            "attrition": ["Yes", "No", "Yes", "Yes"],
        }
    )
    result = satisfaction_summary(df).set_index("job_satisfaction")
    assert result.loc[1, "attrition_rate"] == 50.0   # 1 of 2 left
    assert result.loc[2, "attrition_rate"] == 100.0  # 2 of 2 left
