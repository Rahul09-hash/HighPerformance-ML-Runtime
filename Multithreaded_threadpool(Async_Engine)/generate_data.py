import random
import csv

print("Generating synthetic datasets for C++ Engine Benchmarking...")

# 1. Generate Regression Data (dataset.csv)
# 25,000 samples | 20 features | 1 target value at the end
print("Building dataset.csv (Regression)...")
with open('dataset.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    for _ in range(25000):
        # 20 random features + 1 random target price
        row = [round(random.uniform(0, 1), 4) for _ in range(20)]
        row.append(round(random.uniform(10000, 500000), 2))
        writer.writerow(row)

# 2. Generate Classification Data (mnist_train.csv)
# 10,000 samples | 784 features | 10 one-hot targets at the end
print("Building mnist_train.csv (Classification)...")
with open('mnist_train.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    for _ in range(10000):
        # 784 random pixel values
        features = [round(random.uniform(0, 255), 1) for _ in range(784)]
        # 10 one-hot encoded target columns
        targets = [0.0] * 10
        targets[random.randint(0, 9)] = 1.0
        
        writer.writerow(features + targets)

print("Data generation complete! You are ready to compile and run.")