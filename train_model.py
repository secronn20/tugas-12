import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.applications import Xception
from tensorflow.keras.applications.xception import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import GlobalAveragePooling2D

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.callbacks import ModelCheckpoint


# =====================================================
# PATH DATASET
# =====================================================

TRAIN_DIR = "dataset_split/train"
VAL_DIR = "dataset_split/validation"
TEST_DIR = "dataset_split/test"

MODEL_DIR = "model"

os.makedirs(MODEL_DIR, exist_ok=True)

IMG_SIZE = (299,299)

BATCH_SIZE = 16

EPOCHS = 15

# =====================================================
# IMAGE GENERATOR
# =====================================================

train_datagen = ImageDataGenerator(

    preprocessing_function=preprocess_input,

    rotation_range=20,

    zoom_range=0.2,

    horizontal_flip=True,

    width_shift_range=0.2,

    height_shift_range=0.2

)

val_datagen = ImageDataGenerator(

    preprocessing_function=preprocess_input

)

test_datagen = ImageDataGenerator(

    preprocessing_function=preprocess_input

)

train_generator = train_datagen.flow_from_directory(

    TRAIN_DIR,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    class_mode="categorical"

)

validation_generator = val_datagen.flow_from_directory(

    VAL_DIR,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    class_mode="categorical"

)

test_generator = test_datagen.flow_from_directory(

    TEST_DIR,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    shuffle=False,

    class_mode="categorical"

)

NUM_CLASSES = train_generator.num_classes

print("Jumlah Kelas :",NUM_CLASSES)

# =====================================================
# SAVE LABEL
# =====================================================

labels = list(train_generator.class_indices.keys())

with open("model/labels.txt","w") as f:

    for label in labels:

        f.write(label+"\n")

# =====================================================
# LOAD XCEPTION
# =====================================================

base_model = Xception(

    weights="imagenet",

    include_top=False,

    input_shape=(299,299,3)

)

# Freeze layer

for layer in base_model.layers:

    layer.trainable = False

# =====================================================
# MODEL
# =====================================================

x = base_model.output

x = GlobalAveragePooling2D()(x)

x = Dense(512,activation="relu")(x)

x = Dropout(0.5)(x)

output = Dense(NUM_CLASSES,activation="softmax")(x)

model = Model(inputs=base_model.input,outputs=output)

# =====================================================
# COMPILE
# =====================================================

model.compile(

    optimizer=Adam(learning_rate=0.0001),

    loss="categorical_crossentropy",

    metrics=["accuracy"]

)

model.summary()

# =====================================================
# CALLBACK
# =====================================================

checkpoint = ModelCheckpoint(

    "model/xception_batik.keras",

    monitor="val_accuracy",

    save_best_only=True,

    verbose=1

)

early = EarlyStopping(

    monitor="val_loss",

    patience=5,

    restore_best_weights=True

)

# =====================================================
# TRAIN
# =====================================================

history = model.fit(

    train_generator,

    validation_data=validation_generator,

    epochs=EPOCHS,

    callbacks=[checkpoint,early]

)

# =====================================================
# EVALUASI
# =====================================================

loss,acc = model.evaluate(test_generator)

print()

print("="*50)

print("TEST ACCURACY :",acc)

print("="*50)

# =====================================================
# GRAFIK
# =====================================================

plt.figure(figsize=(10,5))

plt.plot(history.history["accuracy"],label="Train")

plt.plot(history.history["val_accuracy"],label="Validation")

plt.legend()

plt.title("Accuracy")

plt.savefig("model/accuracy.png")

plt.close()

plt.figure(figsize=(10,5))

plt.plot(history.history["loss"],label="Train")

plt.plot(history.history["val_loss"],label="Validation")

plt.legend()

plt.title("Loss")

plt.savefig("model/loss.png")

plt.close()

print()

print("Training selesai.")

print("Model tersimpan di model/xception_batik.keras")