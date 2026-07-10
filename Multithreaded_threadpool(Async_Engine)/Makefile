CXX = g++
CXXFLAGS = -O3 -mavx2 -mfma -pthread -std=c++17

SRC = src/dataloader.cpp src/model.cpp src/main.cpp
OBJ = $(SRC:.cpp=.o)
TARGET = ml_engine.exe

all: $(TARGET)

$(TARGET): $(OBJ)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(OBJ)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	-del /f /q src\*.o $(TARGET) dataset.csv mnist_train.csv