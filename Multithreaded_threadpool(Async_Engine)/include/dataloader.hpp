#ifndef DATALOADER_HPP
#define DATALOADER_HPP

#include <vector>
#include <string>

class DataLoader {
public:
    int samples = 0;
    int features = 0;
    int targets = 0;
    std::vector<double> X;
    std::vector<double> Y;

    bool parse_csv(const std::string& filename, int target_cols);
private:
    void normalize();
};

#endif