# High-Performance ML Runtime: v3.0 (Static Thread Pool)

This directory contains the production-grade v3.0 architecture. It permanently eliminates the severe microsecond latency of OS thread context-switching by utilizing a statically allocated asynchronous thread pool and mathematical synchronization barriers.

## Architectural Focus: Hardware Concurrency & Memory Safety
Creating and destroying OS threads during every epoch of a machine learning loop destroys computational throughput. This version isolates the matrix math from the operating system scheduler entirely.

1. **Static Hardware Bootstrapping:** 8 worker threads are spawned exactly once at runtime initialization. They are locked in an idle state at 0% CPU utilization using `std::condition_variable` and a `std::mutex` queue.
2. **Asynchronous Task Dispatch:** The main thread pushes lambda functions containing the AVX2 SIMD instructions directly into the memory queue. The sleeping hardware threads instantly wake up, execute their partitioned data chunks, and return to sleep.
3. **Mathematical Synchronization Barriers (`std::future`):** To preserve the Markov chain dependency of neural network training, the main thread halts via `future.get()` until all matrix chunks are verified as mathematically complete. This prevents the loss function from executing on partial gradients.
4. **Thread-Local Gradient Reduction:** The backward pass utilizes independent, thread-local gradient matrices mapped to the L1 cache. This eliminates race conditions during simultaneous weight updates. A final global mathematical reduction is performed strictly after the synchronization barrier clears.

## Build & Execution (Windows)
This project uses a custom Windows-compliant `Makefile` to maintain a consistent build pipeline with previous architectures.

```powershell
# 1. Generate the training datasets
python generate_data.py

# 2. Compile the engine (g++ with -O3, -mavx2, -mfma, -pthread)
mingw32-make

# 3. Execute the runtime
.\ml_engine.exe

# 4. Clean workspace
mingw32-make clean