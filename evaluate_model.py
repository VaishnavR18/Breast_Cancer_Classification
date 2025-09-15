import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

BASE_DIR = "D:/flutter apps/BreastCancerClassification"

# Load trained model
model = load_model("cancernet.h5")  # or "cancernet.keras" if saved that way

# Test data generator
test_datagen = ImageDataGenerator(rescale=1./255)
test_gen = test_datagen.flow_from_directory(
    os.path.join(BASE_DIR, "test"),
    target_size=(50, 50),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

# Predictions
y_pred = model.predict(test_gen)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = test_gen.classes

# Confusion matrix & report
cm = confusion_matrix(y_true, y_pred_classes)
print("\nConfusion Matrix:\n", cm)

report = classification_report(y_true, y_pred_classes, target_names=["Benign (0)", "Malignant (1)"])
print("\nClassification Report:\n", report)
