import json
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dropout, Dense, BatchNormalization
import matplotlib.pyplot as plt

# Dataset paths
train_path = "dataset/train"
test_path = "dataset/test"

# Image preprocessing
train_gen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1
)

test_gen = ImageDataGenerator(rescale=1.0 / 255)

trained_data = train_gen.flow_from_directory(
    train_path,
    target_size=(48, 48),
    batch_size=32,
    color_mode="grayscale",
    class_mode="categorical"
)

test_data = test_gen.flow_from_directory(
    test_path,
    target_size=(48, 48),
    batch_size=32,
    color_mode="grayscale",
    class_mode="categorical",
    shuffle=False  # deterministic ordering for evaluation/inference
)

# Upgraded CNN Model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(48, 48, 1)),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Flatten(),
    Dropout(0.5),

    Dense(256, activation='relu'),
    Dropout(0.3),

    Dense(trained_data.num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train
history = model.fit(
    trained_data,
    validation_data=test_data,
    epochs=30
)

# Evaluate on test set
loss, acc = model.evaluate(test_data)
print(f"Test loss: {loss:.4f}  Test accuracy: {acc:.4f}")

# Save model (both formats for compatibility)
model.save("emotion_model.keras")
try:
    model.save("emotion_model.h5")
except Exception:
    # some TF versions may not allow saving in .h5 for newer formats; ignore if fails
    pass

# Save class label mapping for use in test/inference script
label_map = {v: k for k, v in trained_data.class_indices.items()}  # index -> label
with open("labels.json", "w") as f:
    json.dump(label_map, f)

print("\n🎉 Training Completed Successfully!")
print("💾 Model saved as emotion_model.keras (and emotion_model.h5 if supported)")
print("🗂️ Labels saved as labels.json")

# Plot Accuracy
plt.figure()
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.legend()
plt.title('Model Accuracy')
plt.savefig("accuracy.png")

# Plot Loss
plt.figure()
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.legend()
plt.title('Model Loss')
plt.savefig("loss.png")

print("📊 Graphs saved: accuracy.png & loss.png")
