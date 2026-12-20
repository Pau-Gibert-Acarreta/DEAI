"""Check the NYC Housing DAG and generate its HTML viewer."""

from _trajectory_check import run_checks


if __name__ == "__main__":
    run_checks("nyc_housing_students")
