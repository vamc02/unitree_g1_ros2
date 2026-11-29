import os

# as g1_manipulation/__init__.py, but before the test module imports numpy
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
