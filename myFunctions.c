#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "myFunctions.h"


// Defining Pi in case its not in math.h library
#ifndef M_PI
#define M_PI 3.1415926535
#endif

//Radomizer
float Randomizer(){
    float u1 = ((float)rand())/(float)RAND_MAX;
    float u2 = ((float)rand())/(float)RAND_MAX;

    if(u1<1e-7f) u1 = 1e-7;

    float z0 = sqrtf(-2*logf(u1))*cosf(2*M_PI*u2);
    return z0*0.1f;
}


//Vector related functions
void VectorPrint(Vector* v){
    printf("[");
    for(int i =0; i< v->len; i++){
        printf("%.4f",v->data[i]);
        if(i<v->len-1){
            printf(", ");
        }
    }
    printf("]\n");
}

void RandomVector(Vector* v){
    for(int i =0; i<v->len;i++){
        v->data[i] = Randomizer();
    }
}

void ZerosVector(Vector* v){
    for(int i = 0;i<v->len;i++){
        v->data[i] = 0.0;
    }
}

Vector VectorSubtraction(Vector* v1, Vector* v2){
    Vector result;
    if (v1->len!=v2->len){
        printf("Shape Error: Vectors shape mismatch! they must be of same length!");
        result.data = NULL;
        result.len =0;
        return result;
    }
    result.len = v1->len;
    result.data = malloc(result.len*sizeof(float));
    for(int i = 0; i<v1->len;i++){
        result.data[i] = v1->data[i]-v2->data[i];
    }
    return result;
}

Vector VectorMultiply(Vector* v1,Vector* v2){
    Vector result;
    if(v1->len!=v2->len){
        printf("ShapeError : They must be of same length!");
        result.data = NULL;
        result.len =0;
        return result;
    }
    result.len = v1->len;
    result.data = malloc(result.len*sizeof(float));
    for(int i = 0; i<v1->len;i++){
        result.data[i] = v1->data[i]*v2->data[i];
    }
    return result;
}


//  Matrix related functions
void MatrixPrint(Matrix* m){
    printf("[\n");
    for(int r = 0; r<m->rows;r++){
        printf(" [");
        for(int c =0;c<m->cols;c++){
            int index = r*m->cols+c;
            printf("%.4f",m->data[index]);
            if(c<m->cols-1){
                printf(", ");
            }
        }
        printf("]");
        if(r<m->rows-1){
            printf(",\n");
        }
    }
    printf("\n]\n");
}
void RandomMatrix(Matrix* m){
    for(int r = 0; r<m->rows;r++){
        for(int c = 0; c<m->cols;c++){
            int index = r*m->cols+c;
            m->data[index] = Randomizer();
        }
    }
}
Matrix OuterProduct(Vector* v1,Vector*v2){
    Matrix result;
    result.rows = v1->len;
    result.cols = v2->len;
    result.data = malloc(result.rows*result.cols*sizeof(float));
    for(int i = 0;i<result.rows;i++){
        for (int j = 0; j < result.cols; j++)
        {
            int index = i*result.cols+j;
            result.data[index] = v1->data[i]*v2->data[j];
        }
        
    }
    return result;
}

//Vector-Matrix hybrid functions
Vector Vector_Matrix_multiply(Vector* v,Matrix* m){
    Vector error;
    if(v->len!=m->rows){
        printf("ShapeError: make sure the number of rows in matrix is equal to length of the vector!");
        error.data = NULL;
        error.len =0;
        return error;
    }
    error.len = m->cols;
    error.data = calloc(error.len,sizeof(float));
    for(int i = 0; i<m->cols;i++){
        for(int j =0;j<m->rows;j++){
            int index = j*m->cols+i;
            error.data[i] += v->data[j]*m->data[index];
        }
    }
    return error;
}

//Main AI functions

void Neuron(Matrix* weight, Vector* Input, Vector* bias, Vector* output){
    if(weight->cols!=Input->len){
        printf("Error: The shapes do not match!");
        return;
    }
    if(weight->rows!=bias->len || weight->rows != output->len){
        printf("Error: Shape mismatch! check your bias length, number of rows in your matrix and output array length");
        return;
    }
    for(int r = 0;r<weight->rows;r++){
        float sum = 0.0;
        for(int c = 0;c<weight->cols;c++){
            int index = r*weight->cols+c;
            sum+=weight->data[index] * Input->data[c];
        }
        output->data[r] = sum + bias->data[r];
    }
}

void Sigmoid(Vector* v){
    for(int i = 0;i<v->len;i++){
        float x = v->data[i];
        float a = 1.0/(1.0+expf(-x));
        v->data[i] = a;
    }
}

void SigmoidDerivative(Vector* v){
    for(int i = 0;i<v->len;i++){
        float x = v->data[i];
        float y = 1.0/(1.0+expf(-x));
        float z = y*(1-y);
        v->data[i] = z;
    }
}

void Swish(Vector* v){
    for(int i = 0; i<v->len;i++){
        float x = v->data[i];
        float a = 1.0/(1.0+expf(-x));
        float b = x*a;
        v->data[i] = b;
    }
}

void SwishDerivative(Vector* v){
    for(int i = 0;i<v->len;i++){
        float x = v->data[i];
        float y = 1.0/(1.0+expf(-x));
        float z = y+(x*y*(1-y));
        v->data[i] = z;
    }
}
//layer making function to cut short our work
Layer  layer(Vector* input, int num_neurons){
    int input_len = input->len;
    int c = input_len*num_neurons;
    float* weight = (float*)malloc(c*sizeof(float));
    float* bias = (float*)calloc(num_neurons,sizeof(float));

    Matrix weights = {.data = weight, .cols = input_len, .rows = num_neurons};
    Vector biases = {.data = bias,.len = num_neurons};
    Vector outputs;
    outputs.len = num_neurons;
    outputs.data = (float*)malloc(num_neurons*sizeof(float));

    RandomMatrix(&weights);
    ZerosVector(&biases);

    Neuron(&weights,input,&biases,&outputs);
    Swish(&outputs);
    
    Layer l;
    l.input = *input;
    l.weight = weights;
    l.bias = biases;
    l.output = outputs;
    return l;
}
