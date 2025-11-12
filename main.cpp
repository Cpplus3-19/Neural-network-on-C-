#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <functional>
#include <memory>
#include <chrono>
#include <thread>

class Neuron;

class Input {
private:
    double value;
    double weight;

public:
    Input(double val, double w) : value(val), weight(w) {}
    
    double getValue() const { return value; }
    double getWeight() const { return weight; }
    void setValue(double val) { value = val; }
    void setWeight(double w) { weight = w; }
    
    double getWeightedValue() const {
        return value * weight;
    }
};

class Neuron {
private:
    std::vector<Input> inputs;
    double bias;
    double output;
    double error;
    bool isFirstLayer;

public:
    Neuron(bool firstLayer = false) : bias(0.0), output(0.0), error(0.0), isFirstLayer(firstLayer) {
        // Initialize bias with random value
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(-1.0, 1.0);
        bias = dis(gen);
    }

    void addInput(double value, double weight) {
        inputs.emplace_back(value, weight);
    }

    void setInput(size_t index, double value) {
        if (index < inputs.size()) {
            inputs[index].setValue(value);
        }
    }

    void setInputValue(double value) {
        if (isFirstLayer && !inputs.empty()) {
            inputs[0].setValue(value);
        }
    }

    double calculateOutput(const std::function<double(double)>& activationFunction) {
        if (isFirstLayer && !inputs.empty()) {
            output = inputs[0].getValue();
            return output;
        }

        double sum = bias;
        for (const auto& input : inputs) {
            sum += input.getWeightedValue();
        }
        output = activationFunction(sum);
        return output;
    }

    double getOutput() const { return output; }
    double getError() const { return error; }
    void setError(double err) { error = err; }
    bool isFirstLayerNeuron() const { return isFirstLayer; }

    std::vector<Input>& getInputs() { return inputs; }
    double getBias() const { return bias; }
    void setBias(double b) { bias = b; }

    void updateWeights(double learningRate, const std::function<double(double)>& derivativeFunction) {
        if (isFirstLayer) return;

        double delta = error * derivativeFunction(output);
        
        // Update weights
        for (auto& input : inputs) {
            double currentWeight = input.getWeight();
            double newWeight = currentWeight - learningRate * delta * input.getValue();
            input.setWeight(newWeight);
        }
        
        // Update bias
        bias -= learningRate * delta;
    }
};

class Layer {
private:
    std::vector<Neuron> neurons;
    Layer* previousLayer;
    bool isFirstLayer;

public:
    Layer(size_t neuronsCount, Layer* prevLayer, bool firstLayer = false) 
        : previousLayer(prevLayer), isFirstLayer(firstLayer) {
        for (size_t i = 0; i < neuronsCount; ++i) {
            neurons.emplace_back(firstLayer);
        }

        // Connect to previous layer if it exists
        if (previousLayer && !isFirstLayer) {
            for (auto& neuron : neurons) {
                for (auto& prevNeuron : previousLayer->neurons) {
                    // Initialize with random weights
                    std::random_device rd;
                    std::mt19937 gen(rd());
                    std::uniform_real_distribution<> dis(-1.0, 1.0);
                    neuron.addInput(prevNeuron.getOutput(), dis(gen));
                }
            }
        }
    }

    bool getIsFirstLayer() const {
        return isFirstLayer;
    }

    void setInput(const std::vector<double>& values) {
        if (!isFirstLayer) return;
        if (values.size() != neurons.size()) return;

        for (size_t i = 0; i < neurons.size(); ++i) {
            neurons[i].setInputValue(values[i]);
        }
    }

    void calculateOutputs(const std::function<double(double)>& activationFunction) {
        for (auto& neuron : neurons) {
            neuron.calculateOutput(activationFunction);
        }
    }

    void calculateErrors(const std::vector<double>& expected = {}) {
        if (isFirstLayer) return;

        // Output layer
        if (!previousLayer) {
            for (size_t i = 0; i < neurons.size(); ++i) {
                double output = neurons[i].getOutput();
                double expectedVal = (i < expected.size()) ? expected[i] : 0.0;
                neurons[i].setError(output - expectedVal);
            }
        } else {
            // Hidden layers
            for (size_t i = 0; i < neurons.size(); ++i) {
                double errorSum = 0.0;
                // This would need access to next layer's errors and weights
                // Simplified version for structure
                neurons[i].setError(0.0); // Placeholder
            }
        }
    }

    void updateWeights(double learningRate, const std::function<double(double)>& derivativeFunction) {
        for (auto& neuron : neurons) {
            neuron.updateWeights(learningRate, derivativeFunction);
        }
    }

    std::vector<Neuron>& getNeurons() { return neurons; }
    const std::vector<Neuron>& getNeurons() const { return neurons; }

    std::vector<double> getOutputs() const {
        std::vector<double> outputs;
        for (const auto& neuron : neurons) {
            outputs.push_back(neuron.getOutput());
        }
        return outputs;
    }
};

class Network {
private:
    std::vector<std::unique_ptr<Layer>> layers;
    double learningRate;

    static double sigmoid(double x) {
        return 1.0 / (1.0 + std::exp(-x));
    }

    static double sigmoidDerivative(double x) {
        double s = sigmoid(x);
        return s * (1.0 - s);
    }

public:
    Network(size_t inputSize, size_t outputSize, size_t hiddenLayersCount = 1, double lr = 0.5) 
        : learningRate(lr) {
        
        // Input layer
        layers.push_back(std::make_unique<Layer>(inputSize, nullptr, true));
        
        // Hidden layers
        for (size_t i = 0; i < hiddenLayersCount; ++i) {
            size_t layerSize = std::min(inputSize * 2 - 1, 
                                      static_cast<size_t>(std::ceil((inputSize * 2.0 / 3.0) + outputSize)));
            layers.push_back(std::make_unique<Layer>(layerSize, layers.back().get(), false));
        }
        
        // Output layer
        layers.push_back(std::make_unique<Layer>(outputSize, layers.back().get(), false));
    }

    void setInput(const std::vector<double>& values) {
        if (!layers.empty()) {
            layers[0]->setInput(values);
        }
    }

    std::vector<double> getPrediction() {
        // Forward pass
        for (auto& layer : layers) {
            layer->calculateOutputs(sigmoid);
        }
        
        return layers.back()->getOutputs();
    }

    void trainOnce(const std::vector<std::pair<std::vector<double>, std::vector<double>>>& dataset) {
        for (const auto& dataCase : dataset) {
            const auto& input = dataCase.first;
            const auto& expected = dataCase.second;
            
            // Forward pass
            setInput(input);
            getPrediction();
            
            // Calculate errors (simplified backpropagation)
            if (!layers.empty()) {
                layers.back()->calculateErrors(expected);
                
                // Update weights (simplified)
                for (auto& layer : layers) {
                    layer->updateWeights(learningRate, sigmoidDerivative);
                }
            }
        }
    }

    void train(const std::vector<std::pair<std::vector<double>, std::vector<double>>>& dataset, 
               size_t epochs = 100000) {
        for (size_t i = 0; i < epochs; ++i) {
            trainOnce(dataset);
            
            // Progress reporting
            if (i % 10000 == 0) {
                std::cout << "Epoch: " << i << "/" << epochs << std::endl;
            }
        }
    }

    void test(const std::vector<std::vector<double>>& testData) {
        std::cout << "\n=== Testing Network ===" << std::endl;
        for (const auto& input : testData) {
            setInput(input);
            auto prediction = getPrediction();
            
            std::cout << input[0] << " XOR " << input[1] << " = ";
            std::cout << (prediction[0] > 0.5 ? "1" : "0");
            std::cout << " (confidence: " << prediction[0] << ")" << std::endl;
        }
    }
};

int main() {
    std::cout << "Neural Network Implementation in C++" << std::endl;
    std::cout << "XOR Problem Example" << std::endl;

    // Training data: [input1, input2] -> [output]
    std::vector<std::pair<std::vector<double>, std::vector<double>>> trainingData = {
        {{0, 0}, {0}},
        {{0, 1}, {1}},
        {{1, 0}, {1}},
        {{1, 1}, {0}}
    };

    // Create network: 2 inputs, 1 output, 1 hidden layer
    Network network(2, 1, 1, 0.5);

    std::cout << "Training network..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();
    
    network.train(trainingData, 50000); // Reduced epochs for demonstration
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "Training completed in " << duration.count() << "ms" << std::endl;

    // Test data
    std::vector<std::vector<double>> testData = {
        {0, 0},
        {0, 1},
        {1, 0},
        {1, 1}
    };

    network.test(testData);

    return 0;
}