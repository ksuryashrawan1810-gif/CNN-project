# CIFAR-10 Image Classification Using CNN and ResNet50

A deep-learning image-classification project that explores three stages
of model development on the **CIFAR-10** dataset:

1.  A basic Convolutional Neural Network (CNN) built from scratch.
2.  An improved CNN with data augmentation and regularization.
3.  Transfer learning with **ResNet50**, followed by selective
    fine-tuning.

The objective is to classify an input image into one of the ten CIFAR-10
categories.

------------------------------------------------------------------------

## Table of Contents

-   [Project Overview](#project-overview)
-   [Dataset](#dataset)
-   [Project Workflow](#project-workflow)
-   [1. Initial CNN](#1-initial-cnn)
-   [2. Improved CNN](#2-improved-cnn)
-   [3. Moving to ResNet50](#3-moving-to-resnet50)
-   [4. Preprocessing and the tfdata
    Pipeline](#4-preprocessing-and-the-tfdata-pipeline)
-   [5. ResNet50 Feature Extraction](#5-resnet50-feature-extraction)
-   [6. Fine-Tuning ResNet50](#6-fine-tuning-resnet50)
-   [7. Evaluation](#7-evaluation)
-   [Key Concepts Used](#key-concepts-used)
-   [Observations and Limitations](#observations-and-limitations)
-   [How to Run](#how-to-run)
-   [Technologies](#technologies)

------------------------------------------------------------------------

## Project Overview

The project began with a CNN whose convolutional layers were designed
and trained from scratch. After evaluating the initial model, the
architecture was improved by adding more convolutional layers, batch
normalization, dropout, and data augmentation.

To explore whether a pretrained network could improve classification
performance further, the project then moved to ResNet50 with
ImageNet-pretrained weights. The ResNet50 convolutional base was first
used as a frozen feature extractor. A new classification head was placed
on top to produce predictions for the ten CIFAR-10 classes. The final
stage selectively unfroze part of ResNet50 for fine-tuning.

This progression makes it possible to compare a CNN trained from scratch
with a transfer-learning approach.

## Dataset

The project uses the CIFAR-10 dataset provided by TensorFlow/Keras:

``` python
from tensorflow.keras.datasets import cifar10

(X_train, y_train), (X, y) = cifar10.load_data()
```

CIFAR-10 contains 60,000 colour images of size **32 × 32 pixels**,
divided into ten classes. The standard split contains 50,000 training
images and 10,000 test images. In this script, the variables are named
`X_train`, `y_train`, `X`, and `y`; the latter pair is subsequently
split into validation and test subsets for the ResNet50 stage.

The ten class names used in the notebook are:

    Class ID Category
  ---------- ------------
           0 Airplane
           1 Automobile
           2 Bird
           3 Cat
           4 Deer
           5 Dog
           6 Frog
           7 Horse
           8 Ship
           9 Truck

The notebook also displays a sample of 25 training images with their
corresponding labels to inspect the dataset visually.

## Project Workflow

``` text
CIFAR-10
   |
   +--> Initial CNN built from scratch
   |
   +--> Improved CNN
   |       +-- Random horizontal flip
   |       +-- Random translation
   |       +-- Random rotation
   |       +-- Batch normalization and dropout
   |
   +--> ResNet50 transfer learning
           +-- Resize images to 128 × 128
           +-- Stream preprocessing with tf.data
           +-- Freeze pretrained ResNet50
           +-- Train a new 10-class classification head
           +-- Unfreeze selected conv5 layers
           +-- Fine-tune with a smaller learning rate
           +-- Evaluate on the held-out test subset
```

## 1. Initial CNN

The first model was created from scratch using Keras `Sequential`. It
uses convolutional layers to learn image features, max-pooling layers to
reduce spatial dimensions, and dense layers to perform classification.

The architecture in the Python file is:

``` python
cnn = Sequential([
    Conv2D(64, kernel_size=(3, 3), activation="relu",
           input_shape=(32, 32, 3)),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(64, kernel_size=(3, 3), activation="relu"),
    MaxPooling2D(pool_size=(2, 2)),

    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(10, activation="softmax")
])
```

**What the layers do:**

-   **Conv2D:** Learns visual patterns such as edges, textures, and more
    complex features.
-   **ReLU:** Adds non-linearity to the network.
-   **MaxPooling2D:** Reduces feature-map dimensions.
-   **Flatten:** Converts the feature maps into a one-dimensional
    vector.
-   **Dense:** Learns combinations of the extracted features for
    classification.
-   **Dropout:** Randomly disables a proportion of units during training
    to help reduce overfitting.
-   **Softmax:** Produces a probability distribution over the ten
    classes.

The script contains a `compile` statement for this model, but it is
commented out, while `cnn.fit(...)` is still called. As written, the
initial CNN section therefore needs the model to be compiled before
training can run successfully. The improved CNN is compiled explicitly
in the script.

## 2. Improved CNN

The next step was to improve the architecture and make it more robust.
The improved CNN adds data augmentation, additional convolutional
processing, batch normalization, dropout, and global average pooling.

### Data augmentation

The model applies the following augmentation layers:

``` python
RandomFlip("horizontal"),
RandomTranslation(0.1, 0.1),
RandomRotation(0.05),
```

These transformations introduce variation during training:

-   **RandomFlip:** Randomly flips an image horizontally.
-   **RandomTranslation:** Shifts an image slightly in the horizontal
    and vertical directions.
-   **RandomRotation:** Applies small random rotations.

The purpose is to expose the model to plausible variations in image
orientation and position, rather than making it depend too heavily on
the exact arrangement of pixels in the training images.

These augmentation layers are part of the improved CNN architecture.
They are not included in the ResNet50 preprocessing function or ResNet50
dataset pipeline shown later in this script.

### Improved architecture

The improved model uses two convolutional blocks, followed by global
average pooling and dense classification layers:

``` python
imp_cnn = Sequential([
    Input(shape=(32, 32, 3)),
    RandomFlip("horizontal"),
    RandomTranslation(0.1, 0.1),
    RandomRotation(0.05),

    Conv2D(32, kernel_size=(3, 3), padding="same",
           activation="relu"),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.2),

    Conv2D(64, kernel_size=(3, 3), padding="same",
           activation="relu"),
    BatchNormalization(),
    Conv2D(64, kernel_size=(3, 3), padding="same",
           activation="relu"),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.3),

    GlobalAveragePooling2D(),
    Dense(128, activation="relu"),
    Dropout(0.4),
    Dense(10, activation="softmax")
])
```

**Why these changes were made:**

-   **Additional Conv2D layers:** Give the network more opportunities to
    learn useful visual representations.
-   **Batch normalization:** Normalizes intermediate activations and can
    make training more stable.
-   **Dropout:** Helps reduce reliance on particular neurons and can
    reduce overfitting.
-   **GlobalAveragePooling2D:** Summarizes each feature map without
    flattening all spatial positions into a large vector. This can
    reduce the number of parameters compared with a large flattened
    representation followed by dense layers.

The model is compiled using Adam and sparse categorical cross-entropy:

``` python
imp_cnn.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
```

It is trained for ten epochs with a batch size of 32. The notebook also
plots training and validation loss and accuracy to inspect the learning
behaviour.

The project notes report approximately **56% accuracy for the initial
CNN** and approximately **71% for the improved CNN**. These are
user-reported experimental results; the Python file does not contain
saved console output that independently confirms those exact values.

## 3. Moving to ResNet50

After improving the CNN, the next experiment was to use a pretrained
architecture: **ResNet50**.

ResNet50 is a 50-layer residual network. Instead of learning all image
features from scratch on CIFAR-10, the project uses weights pretrained
on ImageNet. The idea is to reuse visual features learned from a much
larger image dataset and adapt the network to the ten CIFAR-10
categories.

The model is loaded as follows:

``` python
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(128, 128, 3)
)
```

-   `weights="imagenet"` loads pretrained ImageNet weights.
-   `include_top=False` removes the original ImageNet classification
    head.
-   `input_shape=(128, 128, 3)` configures the convolutional base for
    the resized RGB images used in this project.

### Why resize to 128 × 128?

CIFAR-10 images are only 32 × 32 pixels. The project initially
experimented with resizing them to 224 × 224, a commonly used input
resolution for ImageNet models.

However, resizing and storing the entire dataset at the larger
resolution caused a substantial memory/storage burden in the Google
Colab environment. In the user's experiments, the dataset representation
grew from roughly 146 MB to around 23 GB, and the Colab session
repeatedly crashed.

To reduce this burden, the project changed the target size to **128 ×
128**. This is a compromise: it gives ResNet50 larger spatial inputs
than the original 32 × 32 images while avoiding the much larger storage
and memory cost of pre-resizing and storing every image at 224 × 224.

ResNet50's convolutional base can accept spatial input dimensions other
than 224 × 224 when configured accordingly. Using 128 × 128 is therefore
the resolution selected for this implementation; it is not a claim that
the model requires exactly 128 × 128.

Importantly, the script does not create and save a second, permanently
resized copy of the complete dataset. Resizing happens as part of the
input pipeline.

## 4. Preprocessing and the tf.data Pipeline

The preprocessing function converts each image to `float32`, resizes it,
and applies the preprocessing expected by ResNet50:

``` python
def preprocess(image, label):
    image = tf.cast(image, tf.float32)
    image = tf.image.resize(image, (128, 128))
    image = tf.keras.applications.resnet50.preprocess_input(image)
    return image, label
```

The script then builds TensorFlow datasets:

``` python
train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
train_ds = (
    train_ds
    .shuffle(2000)
    .map(preprocess, num_parallel_calls=2)
    .batch(32)
    .prefetch(1)
)

val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val))
val_ds = (
    val_ds
    .map(preprocess, num_parallel_calls=2)
    .batch(32)
    .prefetch(1)
)
```

### Why use `tf.data.Dataset`?

A straightforward approach would be to resize all images first and store
the complete resized arrays in memory. That becomes expensive as image
dimensions increase.

With `tf.data.Dataset`, the source images and labels are wrapped in a
data pipeline. The `map(preprocess, ...)` operation applies
preprocessing as dataset elements are read for training, rather than
requiring a separate full, permanently resized copy of the dataset to be
created in advance.

This keeps the preprocessing integrated into the training input pipeline
and helps avoid the large memory/storage requirement encountered in the
initial 224 × 224 experiment.

### Why use `prefetch`?

`prefetch` allows the input pipeline to prepare upcoming data while the
model is working on the current data. This can reduce the time the model
spends waiting for input.

In this script, the training and validation pipelines use `prefetch(1)`.
The test pipeline later uses `prefetch(tf.data.AUTOTUNE)`.

The training pipeline also uses `shuffle(2000)` to shuffle the data,
maps preprocessing with two parallel calls, and groups examples into
batches of 32.

## 5. ResNet50 Feature Extraction

The first ResNet50 stage freezes the pretrained convolutional base:

``` python
base_model.trainable = False
```

Freezing the base model means its pretrained weights are not updated
during this training stage. The network is used as a feature extractor,
while a new classification head learns how to map those features to
CIFAR-10's ten categories.

The complete model is:

``` python
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(128, 128, 3)),
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(10, activation="softmax")
])
```

The original ResNet50 classification head is excluded. The new head
contains:

1.  **GlobalAveragePooling2D:** Converts the final feature maps into a
    compact feature vector.
2.  **Dense(256, ReLU):** Learns task-specific combinations of the
    extracted features.
3.  **Dropout(0.3):** Helps regularize the new classification head.
4.  **Dense(10, softmax):** Produces scores/probabilities for the ten
    CIFAR-10 classes.

The model is compiled with Adam at a learning rate of `0.001`, sparse
categorical cross-entropy, and accuracy as a metric:

``` python
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
```

It is then trained for ten epochs using the training and validation
datasets.

This stage is called **feature extraction** because the pretrained
ResNet50 base remains frozen while the newly added classification layers
are trained.

## 6. Fine-Tuning ResNet50

After feature extraction, the project performs a second training stage
to adapt some of the pretrained ResNet50 layers to CIFAR-10.

First, the base model is made trainable. Then all its layers are frozen
again, after which layers whose names begin with `conv5_` are
selectively unfrozen. Batch-normalization layers are kept frozen:

``` python
base_model.trainable = True

for layer in base_model.layers:
    layer.trainable = False

for layer in base_model.layers:
    if layer.name.startswith("conv5_"):
        layer.trainable = True

for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
```

This means that the fine-tuning stage does **not** unfreeze every
ResNet50 layer. It selectively enables the layers matching the `conv5_`
naming condition, while keeping batch-normalization layers
non-trainable.

The model is then recompiled with a much smaller learning rate:

``` python
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
```

It is trained for another five epochs.

### Why use a smaller learning rate?

The pretrained network already contains useful visual representations.
Fine-tuning should adjust the selected weights carefully rather than
making large updates that could damage those learned features. A smaller
learning rate (`0.00001`) helps make this adaptation more gradual.

The notebook plots training and validation accuracy for the fine-tuning
stage and evaluates the fine-tuned model again on the test dataset.

## 7. Evaluation

The data held in `X` and `y` is split into validation and test subsets:

``` python
X_val, X_test, y_val, y_test = train_test_split(
    X, y, test_size=0.6, random_state=42
)
```

The resulting validation subset is used during training, while the test
subset is used for final evaluation.

The test dataset is passed through the same preprocessing function:

``` python
test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test))

test_ds = (
    test_ds
    .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(32)
    .prefetch(tf.data.AUTOTUNE)
)
```

The model is evaluated using:

``` python
test_loss, test_accuracy = model.evaluate(test_ds)
```

The notebook also obtains predictions and converts the predicted
probability vectors into class IDs:

``` python
y_pred = model.predict(test_ds)
y_pred_classes = np.argmax(y_pred, axis=1)
```

Finally, it prints a classification report:

``` python
from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred_classes))
```

The classification report provides class-wise precision, recall,
F1-score, and support. This is useful because overall accuracy alone
does not show whether the model performs consistently across all ten
categories.

The script saves the feature-extraction model before fine-tuning and the
final fine-tuned model afterward:

``` python
model.save("resnet50_feature_extraction.keras")
# ... fine-tuning ...
model.save("fine_tuning.keras")
```

## Key Concepts Used

  -----------------------------------------------------------------------
  Concept                             How it is used
  ----------------------------------- -----------------------------------
  CNN                                 Learns image features from CIFAR-10

  Data augmentation                   Adds random flips, translations,
                                      and rotations in the improved CNN

  Batch normalization                 Used between convolutional layers
                                      in the improved CNN

  Dropout                             Regularizes the improved CNN and
                                      ResNet50 classification head

  Transfer learning                   Reuses ImageNet-pretrained ResNet50
                                      weights

  Feature extraction                  Freezes the ResNet50 base and
                                      trains a new classification head

  Fine-tuning                         Selectively unfreezes `conv5_`
                                      layers and trains with a lower
                                      learning rate

  `tf.data.Dataset`                   Builds an input pipeline for
                                      preprocessing and batching

  Prefetching                         Helps overlap input preparation
                                      with model execution

  Classification report               Evaluates class-wise precision,
                                      recall, and F1-score
  -----------------------------------------------------------------------

## Observations and Limitations

A few implementation details are important when reproducing or extending
this notebook:

1.  **Initial CNN compilation:** The `cnn.compile(...)` statement is
    commented out, although `cnn.fit(...)` is called. Uncomment or add
    the compile step before running the initial CNN training cell.
2.  **Image size:** The preprocessing function in the uploaded file
    resizes images to **128 × 128**, not 122 × 122.
3.  **Validation/test split:** The initial CNN training call uses
    `(X, y)` as its validation data. Later, the same arrays are split
    into `X_val` and `X_test` for the ResNet50 workflow. For a strictly
    separated evaluation workflow, establish the split first and use the
    validation subset consistently.
4.  **Augmentation scope:** Random flip, translation, and rotation
    appear in the improved CNN. They are not present in the ResNet50
    `preprocess` function in this version of the script.
5.  **Accuracy values:** The approximately 56% and 71% figures are
    reported in the project notes. Exact run logs or metric outputs are
    not included in the `.py` file, so those figures should be treated
    as reported experimental results rather than values verified from
    the source file.
6.  **Class-wise performance:** The classification report is included to
    help identify categories where the model performs less well. The
    actual report output is not embedded in the Python file.
7.  **Fine-tuning scope:** Only layers matching the `conv5_` prefix are
    unfrozen; batch-normalization layers remain frozen.

These points are useful when presenting the project because they
distinguish the intended workflow from what the current script
explicitly executes.

## How to Run

1.  Open the notebook in Google Colab or a Python environment with
    TensorFlow installed.
2.  Ensure the required libraries are available: TensorFlow, NumPy,
    Matplotlib, pandas, and scikit-learn.
3.  Run the notebook cells in order.
4.  Before running the initial CNN section, compile `cnn` because its
    compile statement is commented out in the current file.
5.  The script downloads CIFAR-10 through `cifar10.load_data()`.
6.  Train the initial and improved CNN models, then run the ResNet50
    feature-extraction and fine-tuning stages.
7.  Review the training plots, test accuracy, and classification report.

## Technologies

-   Python
-   TensorFlow / Keras
-   NumPy
-   Pandas
-   Matplotlib
-   Scikit-learn
-   Google Colab

------------------------------------------------------------------------

**Project focus:** Exploring the progression from a CNN built from
scratch to an improved CNN and then to transfer learning and selective
fine-tuning with ResNet50 for ten-class image classification.
