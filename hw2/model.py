from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, roc_auc_score, classification_report
from sklearn.preprocessing import label_binarize

def load_data():
    """
    Load and analyze the MNIST dataset
    Returns the dataset splits and analysis results
    """
    # Load MNIST dataset
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # Add channel dimension for CNN
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)
    
    return (x_train, y_train), (x_test, y_test)


def create_model():
    """
    Create and compile a simple neural network model for MNIST classification
    """
    inputs = keras.Input(shape=(28, 28, 1))
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPool2D()(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPool2D()(x)

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(10)(x)  # logits

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model

def residual_block(x, filters, kernel_size=3, stride=1, conv_shortcut=True, name=None):
    """
    A residual block for ResNet
    """
    if conv_shortcut:
        shortcut = layers.Conv2D(filters, 1, strides=stride, name=name + '_0_conv')(x)
        shortcut = layers.BatchNormalization(axis=3, epsilon=1.001e-5, name=name + '_0_bn')(shortcut)
    else:
        shortcut = x

    x = layers.Conv2D(filters, kernel_size, strides=stride, padding='same', name=name + '_1_conv')(x)
    x = layers.BatchNormalization(axis=3, epsilon=1.001e-5, name=name + '_1_bn')(x)
    x = layers.Activation('relu', name=name + '_1_relu')(x)

    x = layers.Conv2D(filters, kernel_size, padding='same', name=name + '_2_conv')(x)
    x = layers.BatchNormalization(axis=3, epsilon=1.001e-5, name=name + '_2_bn')(x)

    x = layers.Add(name=name + '_add')([shortcut, x])
    x = layers.Activation('relu', name=name + '_out')(x)
    return x

def residual_stack(x, filters, blocks, stride1=2, name=None):
    """
    A set of stacked residual blocks
    """
    x = residual_block(x, filters, stride=stride1, name=name + '_block1')
    for i in range(2, blocks + 1):
        x = residual_block(x, filters, conv_shortcut=False, name=name + '_block' + str(i))
    return x

def create_resnet_model():
    """
    Create a ResNet model adapted for MNIST (28x28 grayscale images)
    """
    inputs = keras.Input(shape=(28, 28, 1))
    
    # Initial conv layer (smaller for MNIST)
    x = layers.Conv2D(32, 3, strides=1, padding='same', name='conv1_conv')(inputs)
    x = layers.BatchNormalization(axis=3, epsilon=1.001e-5, name='conv1_bn')(x)
    x = layers.Activation('relu', name='conv1_relu')(x)
    x = layers.MaxPooling2D(2, strides=2, padding='same', name='pool1_pool')(x)
    
    # Smaller residual blocks for MNIST
    x = residual_stack(x, 64, 2, stride1=1, name='conv2')
    x = residual_stack(x, 128, 2, stride1=2, name='conv3')
    
    # Global average pooling and classification
    x = layers.GlobalAveragePooling2D(name='avg_pool')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(10, name='predictions')(x)  # logits
    
    model = keras.Model(inputs, outputs, name='resnet_mnist')
    
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model

def create_dnn_model():
    inputs = keras.Input(shape=(28, 28))       # grayscale image
    x = layers.Flatten(name="flatten")(inputs) # -> (784,)

    # Two fully connected layers (tweak sizes if you like)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(0.2)(x)                 # optional regularization
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.2)(x)

    outputs = layers.Dense(10)(x)              # logits (no softmax)
    model = keras.Model(inputs, outputs)

    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model


def model_training(model, x_train, y_train, x_test, y_test):
    """
    Train the model with the training data and validate with test data
    """
    history = model.fit(x_train, y_train, epochs=10, batch_size=64, validation_split=0.1)
    test_loss, test_accuracy = model.evaluate(x_test, y_test)
    print(f"Test accuracy: {test_accuracy:.4f}")
    
    # Get predictions for F1 and AUC calculation
    y_pred_probs = model.predict(x_test)
    y_pred_classes = np.argmax(y_pred_probs, axis=1)
    
    # Calculate F1 score (weighted average for multiclass)
    f1_weighted = f1_score(y_test, y_pred_classes, average='weighted')
    f1_macro = f1_score(y_test, y_pred_classes, average='macro')
    print(f"F1 Score (weighted): {f1_weighted:.4f}")
    print(f"F1 Score (macro): {f1_macro:.4f}")
    
    # Calculate AUC score for multiclass (one-vs-rest)
    # Binarize the labels for multiclass AUC
    y_test_binarized = label_binarize(y_test, classes=range(10))
    
    # Apply softmax to get proper probabilities
    y_pred_probs_softmax = keras.utils.normalize(np.exp(y_pred_probs), axis=1, order=1)
    
    auc_score = roc_auc_score(y_test_binarized, y_pred_probs_softmax, average='weighted', multi_class='ovr')
    print(f"AUC Score (weighted): {auc_score:.4f}")
    
    # Print detailed classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_classes, target_names=[str(i) for i in range(10)]))
    
    return history, {
        'test_accuracy': test_accuracy,
        'f1_weighted': f1_weighted,
        'f1_macro': f1_macro,
        'auc_score': auc_score
    }


if __name__ == "__main__":
    (x_train, y_train), (x_test, y_test) = load_data()
    
    # Choose which model to train
    print("Available models:")
    print("1. CNN Model")
    print("2. DNN Model") 
    print("3. ResNet Model")
    
    model_choice = input("Enter model choice (1/2/3) or press Enter for ResNet: ").strip()
    
    if model_choice == "1":
        print("\n" + "="*50)
        print("TRAINING CNN MODEL")
        print("="*50)
        model = create_model()
        model_name = "CNN"
    elif model_choice == "2":
        print("\n" + "="*50)
        print("TRAINING DNN MODEL")
        print("="*50)
        # For DNN, we need to reshape the data to remove channel dimension
        x_train_dnn = x_train.squeeze()
        x_test_dnn = x_test.squeeze()
        model = create_dnn_model()
        model_name = "DNN"
        # Use reshaped data for DNN
        x_train, x_test = x_train_dnn, x_test_dnn
    else:  # Default to ResNet
        print("\n" + "="*50)
        print("TRAINING RESNET MODEL")
        print("="*50)
        model = create_resnet_model()
        model_name = "ResNet"
    
    print(f"\n{model_name} Model Summary:")
    print(model.summary())
    
    history, metrics = model_training(model, x_train, y_train, x_test, y_test)
    
    print("\n" + "="*50)
    print(f"FINAL {model_name} METRICS SUMMARY:")
    print("="*50)
    print(f"Test Accuracy: {metrics['test_accuracy']:.4f}")
    print(f"F1 Score (weighted): {metrics['f1_weighted']:.4f}")
    print(f"F1 Score (macro): {metrics['f1_macro']:.4f}")
    print(f"AUC Score: {metrics['auc_score']:.4f}")
    print("="*50)