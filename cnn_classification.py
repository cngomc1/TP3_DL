import tensorflow as tf
from tensorflow import keras
import numpy as np
 
#1. Load the CIFAR-10 dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

#Number of classes
NUM_CLASSES = 10
INPUT_SHAPE = x_train.shape[1:] # (32, 32, 3)

#2. Normalize pixel values to [0, 1]
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

#3. Convert labels to One-Hot Encoding format
y_train = keras.utils.to_categorical(y_train, num_classes=NUM_CLASSES)
y_test = keras.utils.to_categorical(y_test, num_classes=NUM_CLASSES)

print(f"Input data shape: {INPUT_SHAPE}")


#Part 2 : Basic CNN Iplementation
def build_basic_cnn(input_shape, num_classes):
    model = keras.Sequential([
        # Convolutional Layer 1: 32 filters, 3x3 size, ReLU activation
        keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same',
        input_shape=input_shape),
        # Pooling Layer 1: Max Pooling 2x2
        # TODO: Add the Max Pooling layer
        keras.layers.MaxPooling2D(pool_size=(2, 2)), # Added Max Pooling

        # Convolutional Layer 2: 64 filters, 3x3 size, ReLU activation
        # TODO: Add the second Conv2D layer
        keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'), # Added Conv2D layer

        # Pooling Layer 2: Max Pooling 2x2
        keras.layers.MaxPooling2D(pool_size=(2, 2)),

        # Flatten Layer to transition to Dense layers
        keras.layers.Flatten(),
    
        # Dense Layer 1: 512 units, ReLU activation
        keras.layers.Dense(512, activation='relu'),
        # Output Layer: num_classes units, Softmax activation
        keras.layers.Dense(num_classes, activation='softmax')
    ])
    return model
    
model = build_basic_cnn(INPUT_SHAPE, NUM_CLASSES)
model.compile(optimizer='adam', loss='categorical_crossentropy',metrics=['accuracy'])

#Train the model (use a small part of the dataset for Dev/Validation)
history = model.fit(
    x_train, y_train,
    batch_size=64,
    epochs=10,
    validation_split=0.1 # 10% of training data for validation
)
#Evaluation of the model on x_test, y_test and display the accuracy.
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test accuracy: {test_acc:.4f}")

#Test accuracy: 0.7128

#Exercise2:  Introduction to Residual Blocks(ResNets)
def residual_block(x, filters, kernel_size=(3, 3), stride=1):
    # Main path
    y = keras.layers.Conv2D(filters, kernel_size, strides=stride, padding='same', activation='relu')(x)
    y = keras.layers.Conv2D(filters, kernel_size, padding='same')(y)

    # Skip Connection path
    if stride > 1:
        # The skip connection must reduce dimensions if stride > 1
        x = keras.layers.Conv2D(filters, (1, 1), strides=stride)(x)

# TODO: Complete the addition of the skip path with the main path
    z = keras.layers.Add()([x, y])

    z = keras.layers.Activation('relu')(z)
    return z

# TODO: Build a small architecture using 3 consecutive residual blocks
input_layer = keras.Input(shape=INPUT_SHAPE)
x = residual_block(input_layer, 32)
x = residual_block(x, 64, stride=2)
x = residual_block(x, 64)
