import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf

Sequential = tf.keras.models.Sequential
LSTM = tf.keras.layers.LSTM
Dense = tf.keras.layers.Dense
Dropout = tf.keras.layers.Dropout
# Load data
X = np.load("data/X_train.npy")
y = np.load("data/y_train.npy")

print("X:", X.shape)
print("y:", y.shape)

# Build model
model = Sequential()

model.add(
    LSTM(
        50,
        return_sequences=True,
        input_shape=(60,1)
    )
)

model.add(Dropout(0.2))

model.add(
    LSTM(
        50,
        return_sequences=False
    )
)

model.add(Dropout(0.2))

model.add(Dense(25))
model.add(Dense(1))

model.compile(
    optimizer='adam',
    loss='mean_squared_error'
)

# Train model
history = model.fit(
    X,
    y,
    epochs=20,
    batch_size=32,
    validation_split=0.1
)

# Save model
model.save(
    "models/lstm_model.keras"
)

# Plot loss
plt.figure(figsize=(10,5))

plt.plot(
    history.history['loss'],
    label='Training Loss'
)

plt.plot(
    history.history['val_loss'],
    label='Validation Loss'
)

plt.legend()

plt.savefig(
    "graphs/training_loss.png"
)

plt.show()

print("\n✅ Model training completed!")