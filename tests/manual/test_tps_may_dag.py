"""Check the TPS May 2022 DAG and generate its HTML viewer."""

from _trajectory_check import run_checks


if __name__ == "__main__":
    run_checks("tps_may_students")
