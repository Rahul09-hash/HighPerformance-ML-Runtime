#include "../include/dataloader.hpp"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cmath>

bool DataLoader::parse_csv(const std::string& filename, int target_cols) {
    std::ifstream file(filename);
    if (!file.is_open()) return false;

    X.clear(); Y.clear();
    samples = 0; features = 0; targets = target_cols;
    std::string line;

    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string val;
        std::vector<double> row;

        while (std::getline(ss, val, ',')) {
            row.push_back(std::stod(val));
        }

        if (samples == 0) features = row.size() - target_cols;

        for (int i = 0; i < features; ++i) X.push_back(row[i]);
        for (int i = features; i < row.size(); ++i) Y.push_back(row[i]);
        samples++;
    }
    file.close();
    normalize();
    return true;
}

void DataLoader::normalize() {
    for (int j = 0; j < features; ++j) {
        double min_val = X[j], max_val = X[j];
        for (int i = 0; i < samples; ++i) {
            min_val = std::min(min_val, X[i * features + j]);
            max_val = std::max(max_val, X[i * features + j]);
        }
        double range = max_val - min_val;
        if (range == 0) range = 1.0;
        for (int i = 0; i < samples; ++i) {
            X[i * features + j] = (X[i * features + j] - min_val) / range;
        }
    }
}                                                                                                                                                                                                                                           