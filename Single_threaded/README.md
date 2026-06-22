# High-Performance ML Runtime Engine (C++ / AVX2)

A custom-built, hardware-accelerated machine learning training engine written entirely in C++. This project bypasses high-level framework overhead (like PyTorch/TensorFlow) to directly manage memory hierarchies and CPU execution units, demonstrating deep mechanical sympathy and systems-level optimization.

## Systems Architecture & Optimizations

* **Memory Flattening & Cache Locality:** Eliminated 2D/3D heap fragmentation by mapping multi-dimensional tensor allocations into contiguous 1D arrays, enforcing a memory stride of 1 to maximize L1/L2 spatial cache utilization.
* **SIMD Hardware Vectorization:** Replaced scalar C++ loops with explicit Intel AVX2 intrinsics (`<immintrin.h>`). Utilized 256-bit `__m256d` registers and Fused Multiply-Add (`_mm256_fmadd_pd`) to execute 4 concurrent floating-point operations per clock cycle.
* **Bare-Metal Sequential Execution:** The engine currently operates strictly on a single physical core, maximizing intra-core register throughput without incurring OS-level thread-spawning overhead or context-switching latency.

## Empirical Hardware Benchmarks

Performance testing executed on synthetic datasets to evaluate raw computational throughput natively on the CPU.

| Task Type | Workload Size | Epochs | Execution Latency | Operation Count |
| :--- | :--- | :--- | :--- | :--- |
| **Multivariate Regression** | 25,000 samples x 20 features | 100 | **~202 ms** | ~100 Million Ops |
| **Softmax Classification** | 10,000 samples x 784 features | 20 | **~2173 ms** | ~1.56 Billion Ops |

*Mathematical Validation:* The untrained classification network perfectly outputs the theoretical Categorical Cross-Entropy baseline of `-ln(0.1) ≈ 2.30259` on Epoch 1, verifying exact 64-bit floating-point register precision before gradient descent begins.

## Build Instructions

Requires a compiler configured for native instruction sets (`-mavx2`, `-mfma`). No external libraries or threading packages are required for this v1.0 build.

### Using GCC / G++
```bash
g++ -O3 -mavx2 -mfma src/dataloader.cpp src/model.cpp src/main.cpp -o ml_engine
./ml_engine