# 🎙️ Voice-Based Emotion-Aware Tourism Recommendation System

> An emotion-aware tourism recommendation system that detects emotions from voice recordings and suggests suitable tourist places in Guntur based on user preferences.

## 🚀 Overview

Traditional tourism recommendation systems mainly rely on ratings and user preferences, often ignoring the user's current emotional state.

This project combines **Speech Emotion Recognition** with a **Tourism Recommendation System** to provide personalized travel suggestions.

The system identifies six emotions from voice recordings:
- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad

Based on the detected emotion and travel preferences, suitable tourist destinations in Guntur are recommended.

**Project Type:** B.Tech Final-Year Team Project

## ✨ Key Features

- Speech emotion recognition using audio processing techniques.
- Feature extraction from voice recordings using MFCC and Mel Spectrogram techniques.
- Deep learning models for emotion classification.
- Data augmentation using noise addition and pitch shifting.
- Comparison of multiple machine learning and deep learning approaches.
- Personalized tourism recommendations based on emotion and user preferences.
- Evaluation using accuracy, precision, recall, F1-score and confusion matrix.

## 🏗️ System Workflow

```text
Voice Recording
      ↓
Audio Preprocessing
      ↓
Feature Extraction
      ↓
Emotion Recognition
      ↓
Predicted Emotion
      ↓
Tourism Recommendation
      ↓
Personalized Places in Guntur
```

## 📂 Dataset

**Emotion Recognition Dataset:**
- CREMA-D (Crowd-sourced Emotional Multimodal Actors Dataset)
- Contains audio recordings representing different emotional expressions.
- Six emotion categories are considered.

## 🧠 Models and Techniques

- Support Vector Machine (SVM)
- Random Forest
- K-Nearest Neighbors (KNN)
- CNN-based deep learning models
- Gated Recurrent Unit (GRU)-based models
- Audio feature extraction using Librosa

## 🛠️ Tech Stack

- **Programming Language:** Python
- **Libraries:** NumPy, Librosa, Scikit-learn
- **Deep Learning:** TensorFlow, Keras
- **Visualization:** Matplotlib
- **Development Environment:** Google Colab

## 📁 Project Structure

```text
VoiceTour-AI/
│
├── README.md
├── requirements.txt
├── feature_extraction.py
├── train_ml_models.py
└── train_dl_models.py
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/VoiceTour-AI.git
```

Navigate to the project folder:

```bash
cd VoiceTour-AI
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## ⚠️ Limitations

- The emotion recognition system uses acted speech recordings, which may differ from real-world speech.
- Tourism recommendations are limited to places in Guntur.
- Model performance may vary depending on audio quality and emotional expression.

## 🔮 Future Improvements

- Real-time voice emotion recognition.
- Support for multiple languages.
- Expansion of tourism recommendations to more locations.
- Improved emotion classification using advanced deep learning architectures.
- Integration of a user-friendly recommendation interface.

## 👥 Project

Developed as a B.Tech Final-Year Team Project in the Department of Computer Science and Engineering..
