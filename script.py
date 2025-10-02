# Install packages with error handling
!pip install --quiet --retry-connrefused --timeout=30 ipycanvas ipywidgets

# Imports
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from PIL import Image, ImageOps
import io
try:
    from ipycanvas import Canvas, hold_canvas
    from ipywidgets import Button, Output, VBox
    ipycanvas_available = True
except ImportError:
    print("ipycanvas not available. Using fallback visualization.")
    ipycanvas_available = False

# Load and preprocess MNIST data
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalize
x_train = x_train.astype("float32") / 255
x_test = x_test.astype("float32") / 255

# Save originals
x_train_orig = x_train.copy()
y_train_orig = y_train.copy()

# Expand for augmentation
x_train_exp = np.expand_dims(x_train, -1)

# Data augmentation
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.3,
    shear_range=10,
    fill_mode="constant",
    cval=0
)

# Generate augmented data
augmented_images = []
augmented_labels = []
N = len(x_train)
for x_batch, y_batch in datagen.flow(x_train_exp, y_train, batch_size=64, shuffle=False):
    augmented_images.append(x_batch)
    augmented_labels.append(y_batch)
    if len(augmented_images) * 64 >= N:
        break

augmented_images = np.vstack(augmented_images).squeeze()
augmented_labels = np.concatenate(augmented_labels)

print("Original:", x_train_orig.shape, y_train_orig.shape)
print("Augmented:", augmented_images.shape, augmented_labels.shape)

# Combine data
x_train_full = np.concatenate([x_train_orig, augmented_images], axis=0)
y_train_full = np.concatenate([y_train_orig, augmented_labels], axis=0)

print("Combined:", x_train_full.shape, y_train_full.shape)

# Reshape to vectors
x_train_full = x_train_full.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

# One-hot encoding
y_train_full = keras.utils.to_categorical(y_train_full, 10)
y_test = keras.utils.to_categorical(y_test, 10)

# Create model
model = keras.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(128, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax")
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

# Train model
history = model.fit(
    x_train_full, y_train_full,
    epochs=10,
    batch_size=64,
    validation_data=(x_test, y_test)
)

# Evaluate model
loss, accuracy = model.evaluate(x_test, y_test)
print(f"Test accuracy: {accuracy * 100:.2f}%")

# Plot training history
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Test Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Training and Validation Accuracy')
plt.show()

# Test predictions
predictions = model.predict(x_test[:5])
for i in range(5):
    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
    plt.title(f"Predicted: {np.argmax(predictions[i])}")
    plt.show()

# Confusion matrix and metrics
y_pred_probs = model.predict(x_test)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.argmax(y_test, axis=1)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=range(10), yticklabels=range(10))
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average='macro')
rec = recall_score(y_true, y_pred, average='macro')
f1 = f1_score(y_true, y_pred, average='macro')

print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1-score : {f1:.4f}")

# Interactive drawing or fallback
if ipycanvas_available:
    canvas = Canvas(width=280, height=280)
    canvas.fill_style = 'white'
    canvas.fill_rect(0, 0, 280, 280)
    canvas.stroke_style = 'black'
    canvas.line_width = 20

    drawing = False

    def on_mouse_down(x, y):
        global drawing
        drawing = True
        with hold_canvas(canvas):
            canvas.begin_path()
            canvas.move_to(x, y)

    def on_mouse_move(x, y):
        global drawing
        if drawing:
            with hold_canvas(canvas):
                canvas.line_to(x, y)
                canvas.stroke()

    def on_mouse_up(x, y):
        global drawing
        drawing = False

    canvas.on_mouse_down(on_mouse_down)
    canvas.on_mouse_move(on_mouse_move)
    canvas.on_mouse_up(on_mouse_up)

    out = Output()
    button = Button(description="Predict")

    def on_button_clicked(b):
        img_data = canvas.get_image_data(0, 0, 280, 280)
        img = Image.fromarray(img_data[:, :, :3]).convert('L')
        img_inverted = ImageOps.invert(img)
        img_resized = img_inverted.resize((28, 28), Image.LANCZOS)
        
        x = np.array(img_resized).astype('float32') / 255.0
        x = x.reshape(1, 784)
        
        pred = model.predict(x)
        digit = np.argmax(pred)
        
        with out:
            out.clear_output()
            print(f"Predicted: {digit}")
        
        canvas.clear()

    button.on_click(on_button_clicked)
    display(VBox([canvas, button, out]))
else:
    print("Interactive canvas not available. Testing with a sample test image.")
    # Fallback: predict on a test image
    sample_img = x_test[0].reshape(28, 28)
    plt.imshow(sample_img, cmap='gray')
    pred = model.predict(x_test[0:1])
    print(f"Predicted: {np.argmax(pred)}")
    plt.title(f"Predicted: {np.argmax(pred)}")
    plt.show()

    # Optional: test with a custom uploaded image
    # Uncomment and modify the path if you upload a custom digit image
    """
    custom_img = Image.open('/kaggle/input/custom-digits/digit.png').convert('L')
    custom_img = custom_img.resize((28, 28), Image.LANCZOS)
    x = np.array(custom_img).astype('float32') / 255.0
    x = x.reshape(1, 784)
    pred = model.predict(x)
    print(f"Predicted: {np.argmax(pred)}")
    plt.imshow(custom_img, cmap='gray')
    plt.title(f"Predicted: {np.argmax(pred)}")
    plt.show()
    """