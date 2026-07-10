#ifndef MODEL_HPP
#define MODEL_HPP

#include <vector>
#include "thread_pool.hpp"
#include "dataloader.hpp"  // <-- Add this to link your existing dataloader

// DO NOT define struct DataLoader here. Let dataloader.hpp handle it.

class UniversalLinearModel {
private:
    std::vector<double> W;
    
    void compute_forward_v3(ThreadPool& pool, const std::vector<double>& X, std::vector<double>& Z, int M, int N, int K);
    void compute_backward_v3(ThreadPool& pool, const std::vector<double>& X, const std::vector<double>& error, std::vector<double>& grad, int M, int N, int K);

public:
    void train(const DataLoader& dataset, int epochs, double lr, bool is_classification);
};

#endif