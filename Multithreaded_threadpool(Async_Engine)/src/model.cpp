#include "../include/model.hpp"
#include "../include/thread_pool.hpp"
#include <iostream>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <immintrin.h>

void UniversalLinearModel::compute_forward_v3(ThreadPool& pool, const std::vector<double>& X, std::vector<double>& Z, int M, int N, int K) {
    std::fill(Z.begin(), Z.end(), 0.0);
    int num_threads = 8;
    int chunk_size = M / num_threads;
    std::vector<std::future<void>> futures;

    for (int t = 0; t < num_threads; ++t) {
        int start_row = t * chunk_size;
        int end_row = (t == num_threads - 1) ? M : start_row + chunk_size;

        futures.emplace_back(pool.enqueue([&, start_row, end_row]() {
            for (int i = start_row; i < end_row; ++i) {
                for (int k = 0; k < N; ++k) {
                    __m256d x_vec = _mm256_set1_pd(X[i * N + k]);
                    int j = 0;
                    for (; j <= K - 4; j += 4) {
                        __m256d w_vec = _mm256_loadu_pd(&W[k * K + j]);
                        __m256d z_vec = _mm256_loadu_pd(&Z[i * K + j]);
                        z_vec = _mm256_fmadd_pd(x_vec, w_vec, z_vec);
                        _mm256_storeu_pd(&Z[i * K + j], z_vec);
                    }
                    for (; j < K; ++j) {
                        Z[i * K + j] += X[i * N + k] * W[k * K + j];
                    }
                }
            }
        }));
    }

    for (auto& f : futures) {
        f.get(); 
    }
}

void UniversalLinearModel::compute_backward_v3(ThreadPool& pool, const std::vector<double>& X, const std::vector<double>& error, std::vector<double>& grad, int M, int N, int K) {
    std::fill(grad.begin(), grad.end(), 0.0);
    int num_threads = 8;
    int chunk_size = M / num_threads;
    
    std::vector<std::vector<double>> local_grads(num_threads, std::vector<double>(N * K, 0.0));
    std::vector<std::future<void>> futures;

    for (int t = 0; t < num_threads; ++t) {
        int start_row = t * chunk_size;
        int end_row = (t == num_threads - 1) ? M : start_row + chunk_size;

        futures.emplace_back(pool.enqueue([&, t, start_row, end_row]() {
            for (int j = 0; j < K; ++j) {
                for (int i = start_row; i < end_row; ++i) {
                    double err = error[i * K + j];
                    for (int k = 0; k < N; ++k) {
                        local_grads[t][k * K + j] += X[i * N + k] * err;
                    }
                }
            }
        }));
    }

    for (auto& f : futures) f.get();

    for (int t = 0; t < num_threads; ++t) {
        for (int i = 0; i < N * K; ++i) {
            grad[i] += local_grads[t][i];
        }
    }
    for (double& g : grad) g /= M;
}

void UniversalLinearModel::train(const DataLoader& dataset, int epochs, double lr, bool is_classification) {
    int M = dataset.samples; int N = dataset.features; int K = dataset.targets;
    W.assign(N * K, 0.0);
    std::vector<double> Z(M * K, 0.0); std::vector<double> error(M * K, 0.0); std::vector<double> grad(N * K, 0.0);

    ThreadPool pool(8);

    auto start = std::chrono::high_resolution_clock::now();
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        
        compute_forward_v3(pool, dataset.X, Z, M, N, K);
        
        double epoch_loss = 0.0;

        if (is_classification) {
            for (int i = 0; i < M; ++i) {
                double max_logit = Z[i * K];
                for (int j = 1; j < K; ++j) if (Z[i * K + j] > max_logit) max_logit = Z[i * K + j];
                double sum_exp = 0.0;
                for (int j = 0; j < K; ++j) {
                    Z[i * K + j] = std::exp(Z[i * K + j] - max_logit);
                    sum_exp += Z[i * K + j];
                }
                for (int j = 0; j < K; ++j) {
                    double prob = Z[i * K + j] / sum_exp;
                    error[i * K + j] = prob - dataset.Y[i * K + j];
                    if (dataset.Y[i * K + j] == 1.0) epoch_loss -= std::log(std::max(prob, 1e-15));
                }
            }
            epoch_loss /= M;
        } else {
            for (int i = 0; i < M * K; ++i) {
                error[i] = Z[i] - dataset.Y[i];
                epoch_loss += error[i] * error[i];
            }
            epoch_loss /= (M * K);
        }

        compute_backward_v3(pool, dataset.X, error, grad, M, N, K);
        
        for (int i = 0; i < N * K; ++i) W[i] -= lr * grad[i];

        if (epoch == 1 || epoch % (epochs / 5) == 0 || epoch == epochs) {
            std::cout << "Epoch " << epoch << " / " << epochs << " -> Loss: " << epoch_loss << std::endl;
        }
    }
    auto end = std::chrono::high_resolution_clock::now();
    std::cout << "Optimization Completed in: " << std::chrono::duration<double, std::milli>(end - start).count() << " ms\n";
}