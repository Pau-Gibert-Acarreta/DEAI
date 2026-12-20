"""Audit Home Credit preprocessing and generate the DAG viewer."""

from _trajectory_check import run_checks


if __name__ == "__main__":
    run_checks("home_credit_students")
