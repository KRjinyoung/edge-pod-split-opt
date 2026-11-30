import os

# llvmlite 0.50 aborts compiling for the laptop's host CPU (oryon-1): "DefIdx 1 exceeds machine model
# writes ... UNREACHABLE executed at TargetSchedule.cpp:226". A generic aarch64 target works.
# Must be set before numba is imported.
os.environ.setdefault("NUMBA_CPU_NAME", "generic")
