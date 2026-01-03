import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# ------------------- Configuration -------------------
img_size = 224
batch_size = 32
epochs = 50
num_classes = 5

# Use raw strings or forward slashes if using Windows paths
train_dir = r'D:\Nazia Apu\Data_nazia-20250516T152449Z-1-001\Data_nazia\Train'
val_dir = r'D:\Nazia Apu\Data_nazia-20250516T152449Z-1-001\Data_nazia\Val'

# ------------------- Data Preparation -------------------
datagen = ImageDataGenerator(rescale=1.0 / 255)

train_gen = datagen.flow_from_directory(
    train_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical'
)

val_gen = datagen.flow_from_directory(
    val_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False  # Important for evaluation
)

# ------------------- Model Architecture -------------------
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(img_size, img_size, 3))

# Freeze base layers
for layer in base_model.layers:
    layer.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
predictions = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# ------------------- Compile Model -------------------
model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# ------------------- Train Model -------------------
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=epochs
)

# ------------------- Save Model -------------------
model.save("resnet50_eye_disease.h5")

# ------------------- Accuracy Plot -------------------
plt.figure(figsize=(8, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Model Accuracy over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()

# ------------------- Evaluate Model -------------------
val_gen.reset()
Y_pred = model.predict(val_gen)
y_pred = np.argmax(Y_pred, axis=1)
y_true = val_gen.classes
class_names = list(val_gen.class_indices.keys())

# ------------------- Confusion Matrix -------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

# ------------------- Classification Report -------------------
print("Classification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_names))
