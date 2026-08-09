#include<stdio.h>
#include<stdlib.h>
#include<time.h>
#include<math.h>
#include "myFunctions.h"

int main(){
	//initializing stuff
	srand(time(NULL));
	float input[10];
	Vector inputs = {.data = input,.len = 10};
	RandomVector(&inputs);
	
	printf("Chosen input is:");
	VectorPrint(&inputs);
	printf("\n");
	//forward pass
	int layers[] = {20,20,20,20};
	int num_layers = sizeof(layers)/sizeof(layers[0]);
	Vector ci = inputs;
	Layer l[num_layers];
	float target[layers[num_layers-1]];
	Vector targets = {.data = target,.len = layers[num_layers-1]};
	RandomVector(&targets);
	for (int i = 0; i < num_layers; i++)
	{
		l[i] = layer(&ci,layers[i]);
		ci = l[i].output;
	}
	for(int epoch=0; epoch<=10;epoch++){
	
	printf("Set target is:\n");
	VectorPrint(&targets);
	//back propogation
	Vector error = VectorSubtraction(&l[num_layers-1].output,&targets);
	float lr = 0.01;
	
	for(int i = num_layers-1;i>=0;i--){
		printf("BACKPROP i = %d, error.len = %d\n", i, error.len);
		Vector derivative = l[i].output;
		SwishDerivative(&derivative);
		Vector gradient = VectorMultiply(&error,&derivative);
		Vector prev_error = Vector_Matrix_multiply(&gradient,&l[i].weight);
		Matrix weight_gradient = OuterProduct(&gradient, &l[i].input);
		for(int r =0;r<l[i].weight.rows;r++){
			for(int c=0;c<l[i].weight.cols;c++){
				int index = r*l[i].weight.cols+c;
				l[i].weight.data[index] -= lr*weight_gradient.data[index];
			}
		}
		for(int j = 0; j < l[i].bias.len; j++){
        	l[i].bias.data[j] -=lr * gradient.data[j];
		}
		free(error.data);
		free(gradient.data);
		free(weight_gradient.data);
		error = prev_error;
	}
	free(error.data);
	}
	return 0;	
}
