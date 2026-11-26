import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GRU, Bidirectional, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.optimizers import Adam

# import feature extraction file
from feature_extraction import features, labels


# Encode labels
le = LabelEncoder()
y = le.fit_transform(labels)
y = to_categorical(y)

X = features

# reshape for deep learning
X = X.reshape(X.shape[0], X.shape[1], 1)

# train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

num_classes = y.shape[1]

print("Training samples:", X_train.shape)
print("Testing samples:", X_test.shape)


# ---------------------------------------------------
# Function to evaluate model
# ---------------------------------------------------

def evaluate_model(model, name):

    model.fit(X_train, y_train,
              epochs=30,
              batch_size=32,
              validation_data=(X_test, y_test),
              verbose=1)

    y_pred = model.predict(X_test)

    y_pred = np.argmax(y_pred, axis=1)
    y_true = np.argmax(y_test, axis=1)

    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')

    print("\n==============================")
    print("Model:", name)
    print("Accuracy:", acc)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("==============================\n")


# ---------------------------------------------------
# 1️⃣ CNN + GRU
# ---------------------------------------------------

cnn_gru = Sequential()

cnn_gru.add(Conv1D(64, kernel_size=3, activation='relu', input_shape=(40,1)))
cnn_gru.add(MaxPooling1D(pool_size=2))
cnn_gru.add(Dropout(0.3))

cnn_gru.add(GRU(128))

cnn_gru.add(Dense(64, activation='relu'))
cnn_gru.add(Dropout(0.3))

cnn_gru.add(Dense(num_classes, activation='softmax'))

cnn_gru.compile(
    optimizer=Adam(),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

evaluate_model(cnn_gru, "CNN + GRU")


# ---------------------------------------------------
# 2️⃣ BiGRU
# ---------------------------------------------------

bigru = Sequential()

bigru.add(Bidirectional(GRU(128, return_sequences=True), input_shape=(40,1)))
bigru.add(Dropout(0.3))

bigru.add(Bidirectional(GRU(64)))
bigru.add(Dropout(0.3))

bigru.add(Dense(64, activation='relu'))
bigru.add(Dense(num_classes, activation='softmax'))

bigru.compile(
    optimizer=Adam(),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

evaluate_model(bigru, "BiGRU")


# ---------------------------------------------------
# 3️⃣ GhostNet Inspired CNN (Lightweight)
# ---------------------------------------------------

ghostnet = Sequential()

ghostnet.add(Conv1D(32, kernel_size=1, activation='relu', input_shape=(40,1)))
ghostnet.add(Conv1D(64, kernel_size=3, activation='relu'))
ghostnet.add(MaxPooling1D(pool_size=2))
ghostnet.add(Dropout(0.3))

ghostnet.add(Flatten())

ghostnet.add(Dense(64, activation='relu'))
ghostnet.add(Dropout(0.3))

ghostnet.add(Dense(num_classes, activation='softmax'))

ghostnet.compile(
    optimizer=Adam(),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

evaluate_model(ghostnet, "GhostNet Inspired CNN")