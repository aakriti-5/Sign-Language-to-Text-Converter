# Sign Language to Text Converter

### Bridging the Communication Gap Through Technology

An AI-powered project that aims to convert hand gestures into readable text, making communication more accessible for people who use sign language.

---

## 🌍 About the Project

Communication is an essential part of everyday life. However, people who communicate using sign language may face challenges when interacting with individuals who do not understand it.

The **Sign Language to Text Converter** aims to reduce this communication gap using Artificial Intelligence and Computer Vision.

The system analyzes hand gestures captured through a camera, identifies the corresponding sign, and converts it into text. This project demonstrates how AI can be used to build technology that supports inclusivity and makes everyday communication more accessible.

## 🎯 Project Objectives

- Recognize hand gestures using computer vision.
- Extract meaningful hand landmarks and keypoints.
- Use a trained machine learning model to classify gestures.
- Convert recognized gestures into readable text.
- Explore real-time sign language recognition through a camera.

## ✨ Key Features

- 🤚 **Hand Gesture Recognition:** Detects hand movements and gestures.
- 📷 **Camera-Based Input:** Uses a camera to capture hand gestures.
- 🧠 **AI-Based Classification:** Uses a trained model to identify gestures.
- 📝 **Text Conversion:** Converts recognized gestures into text.
- ⚡ **Real-Time Prediction:** Supports camera-based gesture prediction.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Image processing and camera input |
| MediaPipe | Hand landmark detection |
| TensorFlow / Keras | Model training and prediction |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning utilities |
| Pickle | Saving and loading the label encoder |

## ⚙️ How It Works

The project follows a simple AI-based workflow:

1. **Input:** A user performs a hand gesture in front of a camera.
2. **Detection:** MediaPipe detects the hand and identifies its landmarks.
3. **Feature Extraction:** Relevant hand keypoints are extracted.
4. **Prediction:** The trained machine learning model analyzes the extracted features.
5. **Text Output:** The predicted gesture is converted into its corresponding text label.

```text
       Hand Gesture
             |
             v
       Camera Input
             |
             v
     Hand Detection
        (MediaPipe)
             |
             v
    Landmark Extraction
             |
             v
     Trained ML Model
       (Prediction)
             |
             v
       Text Output
```

## 📂 Project Structure

```text
Sign-Language-to-Text-Converter/
│
├── main.py
├── collect_keypoints.py
├── train_model.py
├── real_time_prediction.py
├── utils.py
├── check_arch.py
├── check_packages.py
├── test_camera.py
├── test_mediapipe.py
│
├── sign_language_model.keras
├── label_encoder.pkl
├── requirements.txt
│
├── dataset/              # Local dataset (not uploaded)
│
└── README.md
```

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/aakriti-5/Sign-Language-to-Text-Converter.git
```

### 2. Navigate to the Project Directory

```bash
cd Sign-Language-to-Text-Converter
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Project

For camera-based prediction:

```bash
python real_time_prediction.py
```

*Note: The dataset is not included in this repository. If you want to collect new samples or retrain the model, you will need to provide the required dataset. Also, ensure your camera is accessible and the trained model and label encoder files are available.*

## 💡 Why Is This Project Important?

This project is more than just a machine learning application. It explores how technology can help create a more inclusive society.

**Its potential impact includes:**

- **Accessibility:** Helping reduce communication barriers between sign language users and non-signers.
- **Inclusion:** Encouraging more accessible interactions in educational, professional, and public environments.
- **Awareness:** Demonstrating the importance of assistive technologies.
- **Social Impact:** Applying AI to a real-world problem that affects everyday communication.

## 🔮 Future Scope

The project can be extended with:

- Recognition of a larger vocabulary of sign language gestures.
- Sentence formation from continuous gesture sequences.
- Text-to-speech conversion for spoken output.
- Improved recognition under different lighting and background conditions.
- Support for additional sign languages.
- Development of a user-friendly web or mobile application.

## ⚠️ Current Limitations

- Recognition depends on the gestures and classes included in the training data.
- Performance may vary with lighting, camera quality, and hand positioning.
- Continuous sign language involves movement, facial expressions, and context, which require more advanced recognition than isolated hand gestures.
- This project is a prototype and is not a complete sign language translation system.

---

### ❤️ Built with AI for a More Inclusive World

*Technology becomes truly powerful when it solves real-world problems and makes life better for people.*
