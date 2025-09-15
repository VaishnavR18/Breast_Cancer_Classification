import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from model import build_cancernet

BASE_DIR = "D:/flutter apps/BreastCancerClassification"

# Data generators
train_datagen = ImageDataGenerator(rescale=1./255,
                                   rotation_range=20,
                                   width_shift_range=0.2,
                                   height_shift_range=0.2,
                                   horizontal_flip=True)
val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    os.path.join(BASE_DIR, "train"),
    target_size=(50, 50),
    batch_size=32,
    class_mode='categorical'
)

val_gen = val_datagen.flow_from_directory(
    os.path.join(BASE_DIR, "val"),
    target_size=(50, 50),
    batch_size=32,
    class_mode='categorical'
)

# Build model
model = build_cancernet()

# Compile
model.compile(optimizer=Adam(learning_rate=0.001),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

# Train
history = model.fit(
    train_gen,
    epochs=10,   # we’ll start with 10
    validation_data=val_gen
)

# Save model
model.save("cancernet.h5")
