import numpy as np
import os
import librosa
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier


# dataset path
DATASET_PATH = "C:/Users/Sowmya.N/Desktop/VoiceTour-AI/dataset/AudioWAV"

features = []
labels = []

# emotion mapping
emotion_map = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad"
}


# extract features
for file in os.listdir(DATASET_PATH):

    file_path = os.path.join(DATASET_PATH, file)

    try:
        audio, sample_rate = librosa.load(file_path, duration=3, offset=0.5)

        mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)

        mfcc_scaled = np.mean(mfcc.T, axis=0)

        features.append(mfcc_scaled)

        emotion = file.split("_")[2]
        labels.append(emotion_map[emotion])

    except:
        pass


X = np.array(features)
y = np.array(labels)


# encode labels
encoder = LabelEncoder()
y = encoder.fit_transform(y)


# split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# function to evaluate models
def evaluate_model(name, y_test, y_pred):

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print("\n==============================")
    print(name)
    print("==============================")

    print("Accuracy :", acc)
    print("Precision:", prec)
    print("Recall   :", rec)
    print("F1 Score :", f1)

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

    plt.title(name + " Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.show()


# -----------------------
# SVM Model
# -----------------------

svm_model = SVC(kernel='rbf')

svm_model.fit(X_train, y_train)

svm_pred = svm_model.predict(X_test)

evaluate_model("SVM", y_test, svm_pred)


# -----------------------
# Random Forest Model
# -----------------------

rf_model = RandomForestClassifier()

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

evaluate_model("Random Forest", y_test, rf_pred)


# -----------------------
# KNN Model
# -----------------------

knn_model = KNeighborsClassifier()

knn_model.fit(X_train, y_train)

knn_pred = knn_model.predict(X_test)

evaluate_model("KNN", y_test, knn_pred)