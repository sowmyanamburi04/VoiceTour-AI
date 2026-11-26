import librosa
import numpy as np
import os

# dataset path
DATASET_PATH = "C:/Users/Sowmya.N/Desktop/VoiceTour-AI/dataset/AudioWAV"

features = []
labels = []

# emotion mapping based on CREMA-D naming
emotion_map = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad"
}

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

features = np.array(features)
labels = np.array(labels)

print("Feature shape:", features.shape)
print("Labels shape:", labels.shape)
