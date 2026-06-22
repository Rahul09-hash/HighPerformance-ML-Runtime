CXX = g++
CXXFLAGS = -O3 -mavx2 -mfma -std=c++17

SRC = src/dataloader.cpp src/model.cpp src/main.cpp
OBJ = $(SRC:.cpp=.o)
TARGET = ml_engine.exe

all: data $(TARGET)

data:
	python generate_data.py

$(TARGET): $(OBJ)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(OBJ)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

run: all
	./$(TARGET)

clean:
	-del /f /q src\*.o $(TARGET) dataset.csv mnist_train.csv