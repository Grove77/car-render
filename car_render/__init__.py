"""Chase-view renderer: six car cameras -> 3D splats -> one-step diffusion repaint.

All code in this package must stay importable on Python 3.8, because both cloud
environments are Python 3.8 (DrivingForward pins torch 1.12).
"""
import os

# NumPy work here is small arrays handled on several Python threads at once (camera
# feed, view, scene build). Extra BLAS worker threads only add contention, and some
# NumPy builds crash or hang when two threads enter multi-threaded OpenBLAS together
# (seen with NumPy 1.26.4 on Windows: access violation inside matmul). This only takes
# effect if it runs before NumPy is first imported, so import car_render first.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
