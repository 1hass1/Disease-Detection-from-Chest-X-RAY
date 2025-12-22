import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import datasets, layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report
from pathlib import Path
import os 
print(tf.__version__)


# Directories for training, testing, and validation data
BASE_DIR = Path("data/chest_xray")
train_dir = BASE_DIR / "train"
test_dir = BASE_DIR / "test"
val_dir = BASE_DIR / "val"


# Data Exploration:
# count the images per class (Normal or Pneumonia) in each directory
# to understand the dataset distribution
for split in [train_dir, test_dir, val_dir]:
    print(f"\n{split.name.upper()}")
    for cls in os.listdir(split):
        print(f" {cls}: {len(os.listdir(split / cls))}")




plt.figure(figsize=(10, 5))
for i, cls in enumerate(["NORMAL", "PNEUMONIA"]):
    img_path = list((train_dir / cls).glob("*.jpeg"))[0] # first image
    img = tf.keras.preprocessing.image.load_img(img_path)
    plt.subplot(1, 2, i + 1)
    plt.imshow(img)
    plt.title(cls)
    plt.axis("off")
plt.show()

# Data Preprocessing and Augmentation


# load training images
# Augmentation (only for training dataset) to prevent overfitting
# we don't want our model to memorize, but to understand
# so we balance the dataset by creating diverse variations
train_datagen = ImageDataGenerator(
    rescale= 1.0 /255,           # normalize pixel values to [0,1]
    rotation_range=20,           # randomly rotate images
    width_shift_range=0.1,       # horizontal shift (helps model generalize to slightly misaligned X-rays)
    height_shift_range=0.1,      # vertical shift   
    horizontal_flip=True,        # flip images horizontally (important for augmentation (only if flipping doesn't change medical meaning))
    zoom_range=0.2)               # random zoom up tp 20% to simulate variations in image acquisition



# Val and Test data >> no augmentation >> only normalization
val_test_datagen = ImageDataGenerator(rescale=1.0/255)

# flow images from directory with labels (binary classification)
train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size = (224, 224),
    batch_size = 32,
    class_mode = 'binary')

test_gen = val_test_datagen.flow_from_directory(
    test_dir,
    target_size = (224, 224),
    batch_size = 32,
    class_mode = 'binary',
    shuffle=False)                  # keep order for evaluation

val_gen = val_test_datagen.flow_from_directory(
    val_dir,
    target_size = (224, 224),
    batch_size = 32,
    class_mode = 'binary',
    shuffle=False)                  # keep order for evaluation

# keeping the order is necessary when calculating metrics like confusion matrix
# otherwise, predictions could mismatch labels



# Build CNN model

model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),                            # randomly drops out 50% of neurons during training to prevent overfitting, forcing the network to learn robust features
    layers.Dense(1, activation='sigmoid')           # 1 output, binary classification, sigmoid outputs a probability [0,1]
])

# Compile CNN model
model.compile(
    optimizer = optimizers.Adam(learning_rate=1e-4),
    loss = 'binary_crossentropy',
    metrics = ['accuracy']
)
model.summary()


# Training CNN model
history=model.fit(
    train_gen,
    validation_data = val_gen, # evaluates model performance after each epoch on unseen data (val_gen)
    epochs = 10
)

# plot training curves (visualization)

# loss curve:
plt.figure(figsize=(12, 4))
plt.subplot(1,2,1)
plt.plot(history.history['loss'], label="train")
plt.plot(history.history['val_loss'], label="validation")
plt.title("Loss")
plt.legend()

# accuracy curve:
plt.subplot(1,2,2)
plt.plot(history.history['accuracy'], label="train")
plt.plot(history.history['val_accuracy'], label="validation")
plt.title("Accuracy")
plt.legend()
plt.show()

# Evaluation on test dataset
y_pred = (model.predict(test_gen) > 0.5).astype(int)
# classification report
print(f"Classification Report:\n {classification_report(test_gen.classes, y_pred)}")

# confusion matrix
cm = confusion_matrix(test_gen.classes, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["NORMAL", "PNEUMONIA"],
            yticklabels=["NORMAL", "PNEUMONIA"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()



