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