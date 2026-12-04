"""Check all six trajectory DAGs and generate one HTML viewer per trajectory."""

from _trajectory_check import TRAJECTORIES, run_checks


if __name__ == "__main__":
    run_checks(*TRAJECTORIES)
