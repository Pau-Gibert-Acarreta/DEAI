"""Check the TPS December 2021 DAG and generate its HTML viewer."""

from _trajectory_check import run_checks


if __name__ == "__main__":
    run_checks("tps_dec_students")
