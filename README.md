# Natural Scene Classification Using Convolutional Neural Networks

## A Comparative Study of Data Augmentation

**Course:** CMPE 401 / ENGR 501  
**Project:** Self-Defined Individual Project  
**University:** University of British Columbia Okanagan

## 1. Project Overview

This project investigates the effectiveness of data augmentation in reducing overfitting and improving the generalization performance of convolutional neural networks (CNNs) for scene classification.

Two CNN models are developed and compared:

- Baseline CNN: trained without data augmentation.
- Augmented CNN: trained with random image transformations.

Both models use the same core network architecture and primary training hyperparameters to investigate the influence of data augmentation.

The models classify images into six scene categories:

- Buildings
- Forest
- Glacier
- Mountain
- Sea
- Street

## 2. Dataset

The Intel Image Classification dataset obtained from Kaggle is used in this project.

Dataset link:
https://www.kaggle.com/datasets/puneet6060/intel-image-classification

### Dataset Distribution

| Dataset | Number of Images |
|---|---:|
| Training | 11,228 |
| Validation | 2,806 |
| Testing | 3,000 |
| Total Labeled Images | 17,034 |

The original training dataset is divided into training and validation sets using an approximately 80:20 ratio with a random seed of 42.

### Data Preprocessing

- Image size: 150 × 150 pixels
- Color channels: RGB
- Pixel normalization: [0, 255] to [0, 1]
- Batch size: 32
- Number of classes: 6
- Random seed for dataset splitting: 42

The independent testing dataset is reserved for final model evaluation.

## 3. CNN Architecture

Both CNN models use the same core network architecture.

| Layer | Configuration | Output Shape |
|---|---|---|
| Input | RGB Image | 150 × 150 × 3 |
| Conv2D | 32 filters, 3 × 3, ReLU | 148 × 148 × 32 |
| MaxPooling | 2 × 2 | 74 × 74 × 32 |
| Conv2D | 64 filters, 3 × 3, ReLU | 72 × 72 × 64 |
| MaxPooling | 2 × 2 | 36 × 36 × 64 |
| Conv2D | 128 filters, 3 × 3, ReLU | 34 × 34 × 128 |
| MaxPooling | 2 × 2 | 17 × 17 × 128 |
| Flatten | Feature Vector | 36,992 |
| Dense | 128 neurons, ReLU | 128 |
| Dropout | Rate = 0.5 | 128 |
| Output | 6 neurons, Softmax | 6 |

The convolutional layers extract spatial features, while the max-pooling layers reduce the dimensions of the feature maps. The fully connected layer combines the extracted features for classification.

Dropout is applied to reduce overfitting, and Softmax generates classification probabilities for the six scene categories.

## 4. Experimental Design

The main experimental difference between the two CNN models is the application of data augmentation.

| Parameter | Baseline CNN | Augmented CNN |
|---|---|---|
| Input Size | 150 × 150 × 3 | 150 × 150 × 3 |
| Conv2D Filters | 32, 64, 128 | 32, 64, 128 |
| MaxPooling Layers | 3 | 3 |
| Dense Neurons | 128 | 128 |
| Dropout | 0.5 | 0.5 |
| Data Augmentation | No | Yes |
| Optimizer | Adam | Adam |
| Learning Rate | 0.001 | 0.001 |
| Batch Size | 32 | 32 |
| Maximum Epochs | 30 | 30 |
| Early Stopping Patience | 5 | 5 |
| Loss Function | Sparse Categorical Crossentropy | Sparse Categorical Crossentropy |

### Data Augmentation

The Augmented CNN applies the following image transformations:

- Random horizontal flipping
- Random rotation within ±18 degrees
- Random zooming within approximately ±10%

Data augmentation is applied only during training. Validation and testing images are not augmented.

### Early Stopping

Validation loss is monitored during training. If the validation loss does not improve for five consecutive epochs, training is terminated automatically.

The model weights corresponding to the lowest validation loss are restored.

## 5. Experimental Results

### 5.1 Training Performance Comparison

| Metric | Baseline CNN | Augmented CNN |
|---|---:|---:|
| Maximum Epochs | 30 | 30 |
| Actual Training Epochs | 11 | 15 |
| Best Epoch | 6 | 10 |
| Final Training Accuracy | 92.63% | 84.24% |
| Final Validation Accuracy | 82.00% | 80.68% |
| Final Training Loss | 0.2016 | 0.4342 |
| Final Validation Loss | 0.7305 | 0.5736 |
| Minimum Validation Loss | Approximately 0.56 | 0.4566 |
| Final Accuracy Gap | 10.63 pp | 3.56 pp |

The Augmented CNN achieved a lower minimum validation loss and a smaller gap between training and validation accuracy.

These results suggest that data augmentation helped reduce overfitting and improve generalization in this experiment.

The final-epoch metrics are obtained from the training history and do not represent the performance after restoring the best model weights.

### 5.2 Model Selection

The Augmented CNN was selected for final testing because it achieved the lowest validation loss.

- Best Epoch: 10
- Best Validation Loss: 0.4566
- Corresponding Validation Accuracy: 84.32%

### 5.3 Independent Testing Results

The selected Augmented CNN was evaluated using 3,000 independent testing images.

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 84.83% |
| Weighted Precision | 84.99% |
| Weighted Recall | 84.83% |
| Weighted F1-score | 84.81% |
| Macro F1-score | 84.93% |
| Correct Predictions | 2,545 |
| Incorrect Predictions | 455 |
| Total Testing Images | 3,000 |

### 5.4 Classification Report

| Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Buildings | 0.7826 | 0.8650 | 0.8217 | 437 |
| Forest | 0.9634 | 0.9451 | 0.9542 | 474 |
| Glacier | 0.8399 | 0.8156 | 0.8275 | 553 |
| Mountain | 0.8491 | 0.7505 | 0.7968 | 525 |
| Sea | 0.8237 | 0.8706 | 0.8465 | 510 |
| Street | 0.8398 | 0.8583 | 0.8490 | 501 |
| Macro Average | 0.8498 | 0.8508 | 0.8493 | 3,000 |
| Weighted Average | 0.8499 | 0.8483 | 0.8481 | 3,000 |

### 5.5 Confusion Matrix Analysis

The forest category achieved the highest F1-score of 95.42%, while the mountain category achieved the lowest F1-score of 79.68%.

The most noticeable classification errors occurred between visually similar categories:

- 63 mountain images were incorrectly classified as glaciers.
- 50 glacier images were incorrectly classified as mountains.
- 48 building images were incorrectly classified as streets.
- 58 street images were incorrectly classified as buildings.

These classification errors may be caused by similarities in visual features, textures, and environmental characteristics.

## 6. Technologies and Tools

The following programming language, frameworks, and libraries are used in this project:

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab
- Google Drive
- Kaggle
- GitHub

## 7. How to Run

### Step 1: Download the Dataset

Download the Intel Image Classification dataset from Kaggle:

https://www.kaggle.com/datasets/puneet6060/intel-image-classification

Upload the downloaded archive.zip file to Google Drive.

### Step 2: Install Dependencies

Install the required Python libraries if they are not already available:

```bash
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn
```

### Step 3: Prepare the Environment

Open the project notebook in Google Colab and enable GPU acceleration if available.

Mount Google Drive and extract the dataset.

The dataset should contain the following folders:

```text
intel_dataset/
├── seg_train/
│   └── seg_train/
├── seg_test/
│   └── seg_test/
└── seg_pred/
    └── seg_pred/
```

### Step 4: Train the Baseline CNN

Run the data preprocessing and Baseline CNN training code without data augmentation.

### Step 5: Train the Augmented CNN

Run the Augmented CNN training code with random flipping, rotation, and zooming.

### Step 6: Compare the Models

Compare the training accuracy, validation accuracy, training loss, and validation loss of both CNN models.

Select the model with the lowest validation loss.

### Step 7: Evaluate the Selected Model

Evaluate the selected model using the independent testing dataset.

Generate the following evaluation results:

- Test accuracy
- Precision
- Recall
- F1-score
- Classification report
- Confusion matrix

## 8. Conclusion

This project investigated the effectiveness of data augmentation in CNN-based scene classification using the Intel Image Classification dataset.

The experimental results showed that the Augmented CNN achieved a lower validation loss and a smaller training-validation accuracy gap than the Baseline CNN.

The selected Augmented CNN achieved a testing accuracy of 84.83% and a weighted-average F1-score of 84.81%.

These findings suggest that data augmentation can help reduce overfitting and improve model generalization in scene classification tasks.

## 9. Limitations and Future Work

Several limitations remain in this project:

- Each CNN model was trained only once.
- The initial network weights were not strictly matched.
- Only the Augmented CNN was evaluated on the independent testing dataset.
- Some scene categories share similar visual characteristics, resulting in classification errors.
- The CNN architecture is relatively simple compared with advanced deep learning models.

Future improvements may include:

- Evaluating both models using the same independent testing dataset.
- Repeating experiments with different controlled random seeds.
- Exploring additional data augmentation techniques.
- Applying transfer learning.
- Investigating advanced architectures such as ResNet and EfficientNet.
- Optimizing model hyperparameters.

## 10. References

[1] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, "Gradient-based learning applied to document recognition," Proceedings of the IEEE, vol. 86, no. 11, pp. 2278–2324, 1998.

https://doi.org/10.1109/5.726791

[2] A. Krizhevsky, I. Sutskever, and G. E. Hinton, "ImageNet classification with deep convolutional neural networks," Advances in Neural Information Processing Systems, vol. 25, 2012.

[3] B. Zhou, A. Lapedriza, A. Khosla, A. Oliva, and A. Torralba, "Places: A 10 million image database for scene recognition," IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 40, no. 6, pp. 1452–1464, 2018.

https://doi.org/10.1109/TPAMI.2017.2723009

[4] C. Shorten and T. M. Khoshgoftaar, "A survey on image data augmentation for deep learning," Journal of Big Data, vol. 6, Art. no. 60, 2019.

https://doi.org/10.1186/s40537-019-0197-0

[5] N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, "Dropout: A simple way to prevent neural networks from overfitting," Journal of Machine Learning Research, vol. 15, pp. 1929–1958, 2014.

https://jmlr.org/papers/v15/srivastava14a.html

[6] P. Bansal, "Intel Image Classification," Kaggle.

https://www.kaggle.com/datasets/puneet6060/intel-image-classification

[7] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," International Conference on Learning Representations, 2015.

https://arxiv.org/abs/1412.6980

---

This project was developed for the CMPE 401 / ENGR 501 Self-Defined Individual Project at the University of British Columbia Okanagan.
