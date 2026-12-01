"""Toy callables used by the DAG contract test (stand-ins for DAG planner sub-tasks)."""

import numpy as np


def load(n):
    return np.arange(n)


def square(x):
    return x**2


def cube(x):
    return x**3


def total(a, b):
    print(f"Final Validation Score: {float((a + b).sum())}")


def boom():
    raise RuntimeError("intentional failure")
