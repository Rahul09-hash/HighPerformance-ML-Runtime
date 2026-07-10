# High-Performance ML Runtime: v2.0 (OS Multithreading)

This directory contains the v2.0 architecture. It upgrades the baseline SIMD engine by introducing Task-Level Parallelism (TLP) via operating system threads.

## Architectural Focus: OS Scheduler Delegation
While v1.0 maximized the throughput of a single physical core, v2.0 divides the mathematical workload to saturate the entire CPU die.

1. **Matrix Row Partitioning:** The forward and backward propagation matrices are mathematically sliced into independent, non-overlapping horizontal chunks ($M / 8$).
2. **Dynamic Thread Spawning:** The engine uses `<thread>` to issue system calls to the OS kernel, requesting dynamic execution contexts for every single forward and backward pass.
3. **Physical Core Mapping:** The thread count is strictly locked to `8` to perfectly align with the physical core count of the host hardware. This explicitly avoids Simultaneous Multithreading (SMT) or hyper-threading clashes, preventing logical cores from fighting over physical AVX2 execution lanes.

## Build & Execution (Windows)
This project requires a custom Windows-compliant `Makefile`.

```powershell
# 1. Generate the training datasets
python generate_data.py

# 2. Compile the engine 
mingw32-make

# 3. Execute the runtime
.\ml_engine.exe

# 4. Clean workspace
mingw32-make clean