import os

# The IK and the gravity model do thousands of tiny (20 x 20) matrix operations. OpenBLAS with one thread
# per core is about 10 times slower on those than with a single thread, so pin it before numpy is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
