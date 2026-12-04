"""Check the UK House Prices DAG and generate its HTML viewer."""

from _trajectory_check import run_checks


if __name__ == "__main__":
    run_checks("house_price_students")
