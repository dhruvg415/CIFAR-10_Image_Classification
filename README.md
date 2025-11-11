CIFAR-10 Image Classification using PyTorch

A straightforward CNN image classifier trained on CIFAR-10 using PyTorch and Torchvision.
The script handles data loading, model training, evaluation, and basic visualizations (learning curves, confusion matrix, and sample predictions with probabilities).

Visualizes:

- Train vs Test loss curve
- Train vs Test accuracy curve
- Confusion matrix (via sklearn.metrics.confusion_matrix + seaborn heatmap)
- A small grid of sample test images with: true label, predicted label, and predicted probability.

Requirements:

- Python 3.9+ (any recent 3.x is fine)
- torch, torchvision
- numpy, matplotlib, seaborn, scikit-learn
