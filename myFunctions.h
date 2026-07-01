#ifndef MY_FUNCTIONS_H
#define MY_FUNCTIONS_H

//Data Types
typedef struct {
    float* data;
    int len;
}Vector;

typedef struct{
    float* data;
    int rows;
    int cols;
}Matrix;

float Randomizer();
void VectorPrint(Vector* v);
void RandomVector(Vector*  v);
void ZerosVector(Vector* v);
void MatrixPrint(Matrix* m);
void RandomMatrix(Matrix* m);
void Neuron(Matrix* weight, Vector* Input, Vector* bias, Vector* output);
void Swish(Vector* v);
void SwishDerivative(Vector* v);
void Sigmoid(Vector* v);
void SigmoidDerivative(Vector* v);

#endif