#include "../include/dataloader.hpp"
#include "../include/model.hpp"
#include <iostream>

int main() {
    DataLoader my_data;
    UniversalLinearModel my_model;

    std::cout << "==================================================" << std::endl;
    std::cout << "LAUNCHING MODULAR UNIVERSAL ML ENGINE (AVX2)" << std::endl;
    std::cout << "==================================================" << std::endl;

    if (my_data.parse_csv("dataset.csv", 1)) {
        std::cout << "Loaded Regression Task: " << my_data.samples << " rows." << std::endl;
        my_model.train(my_data, 100, 0.05, false);
    }

    std::cout << "--------------------------------------------------" << std::endl;

    if (my_data.parse_csv("mnist_train.csv", 10)) {
        std::cout << "Loaded Classification Task: " << my_data.samples << " rows." << std::endl;
        my_model.train(my_data, 20, 0.1, true);
    }

    return 0;
}