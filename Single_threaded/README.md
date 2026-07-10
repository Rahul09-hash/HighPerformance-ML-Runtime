# High-Performance ML Runtime: v1.0 (Single-Threaded SIMD)

This directory contains the foundational v1.0 architecture of a custom machine learning runtime built entirely in C++ from scratch. It bypasses high-level frameworks to demonstrate direct hardware control and mathematical execution at the silicon level.

## Architectural Focus: Data-Level Parallelism (DLP)
The primary bottleneck in standard matrix multiplication is scalar execution and cache starvation. This engine solves both through microarchitectural optimization:

1. **Contiguous 1D Memory Mapping:** Matrices are flattened from `std::vector<std::vector<double>>` into contiguous 1D buffers. This guarantees sequential memory access, allowing the CPU hardware prefetcher to perfectly saturate the L1/L2 cache lines without pipeline stalling.
2. **AVX2 Vectorization:** The core mathematical loops utilize Intel AVX2 intrinsics (`__m256d`). Instead of processing one `double` per clock cycle, the CPU uses 256-bit wide registers to process 4 double-precision floats simultaneously.
3. **Fused Multiply-Add (FMA):** Compiled with the `-mfma` flag to route mathematical operations through physical hardware gates that execute multiplication and addition in a single clock cycle, bypassing intermediate register storage.

## Build & Execution (Windows)
This project uses a custom Windows-compliant `Makefile`. The data generator must be run prior to compilation to stage the datasets.

```powershell
# 1. Generate the training datasets
python generate_data.py

# 2. Compile the engine (g++ with -O3, -mavx2, -mfma)
mingw32-make

# 3. Execute the runtime
.\ml_engine.exe

# 4. Clean workspace
mingw32-make clean