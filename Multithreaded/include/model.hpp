#ifndef MODEL_HPP
#define MODEL_HPP

#include "dataloader.hpp"
#include <vector>

class UniversalLinearModel {
private:
    std::vector<double> W;
    void compute_forward_hybrid(const std::vector<double>& X, std::vector<double>& Z, int M, int N, int K);
    void compute_backward_implicit(const std::vector<double>& X, const std::vector<double>& error, std::vector<double>& grad, int M, int N, int K);
public:
    void train(const DataLoader& dataset, int epochs, double lr, bool is_classification);
};

#endif