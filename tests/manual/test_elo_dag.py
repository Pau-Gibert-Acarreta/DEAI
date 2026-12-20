"""Audit the Elo DAG and open the HTML file printed by this check."""

from _trajectory_check import run_checks


if __name__ == "__main__":
    run_checks("elo_students")
