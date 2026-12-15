# Little-Fish
An attempt to implement machine unlearning as simple as possible. A fish that forgets, but it's little;)

## dataset: CIFAR-10
https://cave.cs.toronto.edu/kriz/cifar.html

## implementation resources:
https://github.com/Harry24k/machine-unlearning-pytorch

https://github.com/sangamesh-kodge/class_forgetting

## Up to now: 
Class forgetting implementation with ResNet-18.

results for wight modification of all layers: satisfactory. In detail:


Unlearned model (all 21 modules):

Retain accuracy: 87.48%

Forget accuracy: 8.80%


## Previous result:
results for wight modification of Conv1: not satisfactory. In detail: 

Original model:

Retain accuracy: 89.42%

Forget accuracy: 72.30%


Modified model (conv1 only):

Retain accuracy: 89.32%

Forget accuracy: 71.90%


Changes:

Retain accuracy change: -0.10 percentage points

Forget accuracy change: -0.40 percentage points
