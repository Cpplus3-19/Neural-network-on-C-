#include <iostream>
#include <cmath>
#include <fstream>

using namespace std;


class Network
{

public:

    // les poids pour  h1 et h2
    float w11,w12;
    float w21,w22;


   // poids pour z3
    float v1,v2;


    
    float b1,b2,b3;


    
    float z1,z2;
    float h1,h2;
    float z3;
    float y;


    float learningRate = 0.1;

    float target =1.0;



    float sigmoid(float x)
    {
        return 1.0/(1.0+exp(-x));
    }



    float sigmoidDerivative(float x)
    {
        float s = sigmoid(x);
        return s*(1-s);
    }



    void forward(float x1,float x2)
    {

       

        z1 = w11*x1 + w21*x2 + b1; 

        z2 = w12*x1 + w22*x2 + b2;



        

        h1 = sigmoid(z1);

        h2 = sigmoid(z2);



       

        z3 = v1*h1 + v2*h2 + b3;



        

        y = sigmoid(z3);

    }
    void backpropagation(float x1, float x2,float target){
       // float error =target-y;
       float error = (target - y) * (target - y);

       float dE_dy = -2 * (target - y); // comment l'erreur change si y(resultat final) change
       float dy_dz3 = sigmoidDerivative(z3); // comment va changer y(resultat final) si le resultat avant activation change

       float deltaOut = dE_dy * dy_dz3;// si je change z3(resultat final avant activation) comment va changer l'erreur
        
       float deltaH1 =         // commment change l'erreur si z1(h1 avant activation change)
        deltaOut               //∂E/∂z3
        * v1                  // ∂z3/∂h1
        * h1 * (1 - h1);     // ∂h1/∂z1

       float deltaH2 = deltaOut * v2 * h2 * (1 - h2);

       float deltaV1 =learningRate* deltaOut *h1;
       float deltaV2 =learningRate* deltaOut *h2;
       
       float deltaW11 = learningRate *deltaH1 *x1;
       float deltaW21 =learningRate* deltaH1*x2;

       float deltaW12 =learningRate *deltaH2*x1;      
       float deltaW22 = learningRate * deltaH2 * x2;

       w11 -= deltaW11;
       w12 -= deltaW12;
       w21 -= deltaW21;
       w22 -= deltaW22;

       v1 -= deltaV1;
       v2 -= deltaV2;

       b1 -= learningRate * deltaH1;
       b2 -= learningRate * deltaH2;
       b3 -= learningRate * deltaOut;
        
    };

    void saveWeights()
{
    ofstream file("weights.txt");

    file << w11 << " " << w12 << " "<< w21 << " " << w22 << endl;

    file << v1 << " " << v2 << endl;

    file << b1 << " " << b2 << " " << b3 << endl;

    file.close();
};



void loadWeights()
{
    ifstream file("weights.txt");

    file >> w11 >> w12>> w21 >> w22;

    file >> v1 >> v2;

    file >> b1 >> b2 >> b3;

    file.close();
}

    



};



int main()
{

    Network net;


   net.loadWeights();




    

   for(int epoch = 0; epoch < 10000; epoch++)
{
    net.forward(0,0);
    net.backpropagation(0,0,0);

    net.forward(0,1);
    net.backpropagation(0,1,1);

    net.forward(1,0);
    net.backpropagation(1,0,1);

    net.forward(1,1);
    net.backpropagation(1,1,0);
}


    for(int epoch = 0; epoch < 100000; epoch++)
{
    net.forward(0,0);
    net.backpropagation(0,0,0);

    net.forward(0,1);
    net.backpropagation(0,1,1);

    net.forward(1,0);
    net.backpropagation(1,0,1);

    net.forward(1,1);
    net.backpropagation(1,1,0);
}

net.saveWeights();





net.forward(0,0);
cout << "0 XOR 0 = " << net.y << endl;

net.forward(0,1);
cout << "0 XOR 1 = " << net.y << endl;

net.forward(1,0);
cout << "1 XOR 0 = " << net.y << endl;

net.forward(1,1);
cout << "1 XOR 1 = " << net.y << endl;
    return 0;

    
}
