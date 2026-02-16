This project implements a deep learning model to classify handwritten digits (0–9) using the MNIST dataset. The model is built and trained using PyTorch and achieves high accuracy in digit recognition.
The goal of this project is to understand image classification, neural networks, and backpropagation using a real-world dataset.
________________________________________
🛠 Technologies Used
•	Python
•	PyTorch
•	Torchvision
•	NumPy
•	Matplotlib
________________________________________
📂 Dataset
•	Dataset: MNIST Handwritten Digit Dataset
•	60,000 training images
•	10,000 testing images
•	Image size: 28x28 grayscale
•	10 output classes (digits 0–9)
Each image is normalized before being fed into the neural network.
________________________________________
## 🧠 Model Architecture  

- Input Layer: 28×28 image flattened to 784 features  
- Hidden Layer 1: 128 neurons + ReLU  
- Hidden Layer 2: 64 neurons + ReLU  
- Output Layer: 10 neurons (Digit classes 0–9)  
- Loss Function: CrossEntropyLoss  
- Optimizer: Adam (learning rate = 0.001)  
- Epochs: 5  ________________________________________
📊 Model Evaluation
•	Evaluation Metric: Accuracy Score
•	Confusion Matrix (if implemented)
•	Model tested on unseen test dataset
Final Test Accuracy: 97.22%


