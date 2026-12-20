# Trajectory DAGs and performance

[Download the performance PDF](performance.pdf). It includes the completed CPU
comparisons, the separate TPS May Kaggle T4 result, and verification status for
every trajectory. The PDF identifies the workloads still missing a complete
real-data comparison.

The DAG snapshots were generated from `main` at commit `5a897c6`. Open a
downloaded HTML file in a browser to inspect shared nodes, source lines, and
dependencies. Each file is self-contained.

| Trajectory | Pipelines | DAG |
| --- | ---: | --- |
| Elo | 21 | [Open](dags/elo_students.html) |
| Home Credit | 21 | [Open](dags/home_credit_students.html) |
| UK House Prices | 19 | [Open](dags/house_price_students.html) |
| NYC Housing | 20 | [Open](dags/nyc_housing_students.html) |
| NYC Taxi | 20 | [Open](dags/nyc_taxi_students.html) |
| Spaceship Titanic | 25 | [Open](dags/spaceship_titanic_students.html) |
| TPS December | 22 | [Open](dags/tps_dec_students.html) |
| TPS May | 20 | [Open](dags/tps_may_students.html) |

Regenerate the DAGs and run preprocessing checks from the repository root.

```bash
python check_dag.py --all-trajectories
```

With competition data installed, use the [benchmark runner](../../README.md#run-the-optimizer-on-competition-data)
to reproduce the timing procedure and generate runtime DAGs.
