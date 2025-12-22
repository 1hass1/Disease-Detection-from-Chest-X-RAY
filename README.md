# 🫁 Pneumonia Detection from Chest X-ray Images

## 📌 Project Overview
This project implements a **deep learning pipeline** to automatically detect **pneumonia from chest X-ray images** using **Convolutional Neural Networks (CNNs)**.

The goal is to demonstrate how computer vision and AI can support **medical decision-making** by acting as a **clinical decision-support system**, not a replacement for healthcare professionals.

The project explores:
- A CNN built **from scratch**
- A **Transfer Learning** approach using pretrained model using MobileNetV2
- Proper evaluation on **real-world, imbalanced medical data**

---

## 📂 Dataset

- **Source:** Kaggle – Chest X-ray Pneumonia Dataset
- **Type:** Medical image classification
- **Classes:**
  - `NORMAL`
  - `PNEUMONIA`

⚠️ The dataset is **highly imbalanced**, which reflects real-world medical scenarios and requires careful evaluation beyond simple accuracy.

---

## 🛠️ Project Pipeline

### 1️⃣ Data Exploration
- Inspect dataset structure
- Count images per class
- Visualize sample X-ray images
- Identify class imbalance

### 2️⃣ Data Preprocessing
- Resize images to a fixed size (e.g. 224×224)
- Normalize pixel values
- Apply **data augmentation**:
  - Rotation
  - Zoom
  - Width/height shifts
  - Horizontal flipping

This helps reduce overfitting and improves generalization.

### 3️⃣ Model Building

#### 🔹 CNN from Scratch
- Convolutional layers (Conv2D)
- MaxPooling layers
- Fully connected (Dense) layers
- Dropout for regularization

#### 🔹 Transfer Learning using MobileNetV2
- Pretrained CNN on ImageNet
- Frozen convolutional base
- Custom classification head

Transfer learning significantly improves performance and training speed on limited medical datasets.

### 4️⃣ Training
- Binary cross-entropy loss
- Adam optimizer
- Validation monitoring during training

### 5️⃣ Evaluation
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Training vs validation loss & accuracy curves

Special focus is placed on **recall**, as missing pneumonia cases can have serious clinical consequences.

---

## 🚀 Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib & Seaborn
- Scikit-learn

---

## 📊 Evaluation Metrics (Medical Context)

- **Precision:** How many predicted pneumonia cases were correct
- **Recall:** How many actual pneumonia cases were detected
- **F1-score:** Balance between precision and recall
- **Confusion Matrix:** Detailed breakdown of correct and incorrect predictions

In healthcare applications, **high recall is often more important than accuracy** to minimize false negatives.

---

## 📊 Results & Discussion

### - Model Performance Overview
The CNN model was evaluated on a held-out test set using multiple metrics to account for class imbalance. Performance was assessed using **precision, recall, F1-score, and a confusion matrix**, rather than relying solely on accuracy.

Overall, the model demonstrated strong capability in distinguishing between **NORMAL** and **PNEUMONIA** chest X-ray images.

### - Key Evaluation Results
- **Recall (PNEUMONIA)** was prioritized, as missing pneumonia cases (false negatives) poses a higher clinical risk.
- The model achieved a high recall score for pneumonia, indicating that most true pneumonia cases were successfully detected.
- Precision remained reasonably high, showing that the model did not excessively over-predict pneumonia.

This balance suggests the model is suitable as a **screening or decision-support tool**, where sensitivity is critical.

### - Confusion Matrix Analysis
The confusion matrix revealed:
- A high number of **true positives**, meaning pneumonia cases were correctly identified.
- Some **false positives**, which may lead to additional clinical review but are generally acceptable in medical screening.
- Fewer **false negatives**, which is essential in healthcare applications.

This error distribution aligns with real-world clinical priorities, where false positives are preferable to missed diagnoses.

### - Impact of Data Imbalance
The dataset was highly imbalanced, with more pneumonia cases than normal cases. This imbalance highlighted the importance of:
- Using **recall and F1-score** instead of accuracy
- Analyzing per-class performance
- Interpreting results in a clinical context

The model’s performance confirms that appropriate metrics can provide meaningful insights even in imbalanced medical datasets.

### - Practical and Ethical Considerations
While the model performs well, it is important to emphasize:
- This system is **not a diagnostic tool**
- Predictions should only be used to **assist medical professionals**
- Model errors, especially false negatives, carry real-world consequences

Ethical AI deployment in healthcare requires transparency, validation, and human oversight at all stages.

### - Summary
This project demonstrates that CNN-based image classification can effectively support pneumonia detection from chest X-rays. It also highlights the importance of careful evaluation, domain-specific metrics, and ethical awareness when applying AI in healthcare settings.

---

### 🔍 Model Comparison: CNN from Scratch vs Transfer Learning
---
#### - CNN Built from Scratch
- Learned all features directly from the chest X-ray dataset
- Required longer training time
- More susceptible to overfitting due to limited medical data
- Performance depended heavily on augmentation and regularization

This approach provided insight into how convolutional layers progressively learn visual features but was constrained by dataset size.

#### - Transfer Learning
- Leveraged a pretrained convolutional backbone
- Converged significantly faster
- Demonstrated improved generalization on validation and test data
- Required fewer trainable parameters and less computational effort

Transfer learning proved more effective for this medical imaging task, where labeled data is limited.

While training a CNN from scratch is valuable for understanding model internals, **transfer learning is better suited for real-world medical applications** due to improved efficiency, robustness, and performance.