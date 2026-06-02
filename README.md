# 🤟 Hand Gesture Sign Language Translator (ASL)

A real-time **American Sign Language (ASL) gesture recognition system** that captures hand gestures via webcam, classifies them using a trained deep learning model, constructs grammatically correct English sentences, and speaks them aloud using text-to-speech — completely offline, no internet required.

---

## 📽️ Demo

> Run `python src/app.py` from inside the `ASL_Project/` directory to launch the live webcam translator.

---

## ✨ Features

- 🎥 **Real-time hand detection** using [MediaPipe Holistic](https://mediapipe.dev/)
- 🧠 **PyTorch LSTM-GRU classifier** trained on 100 ASL words
- 🔠 **Grammar correction** to convert signed words into proper English sentences
- 🔊 **Text-to-speech output** using Kokoro TTS (fully offline)
- ⏱️ **Temporal smoothing** to reduce flickering and false detections
- 📊 **~95% accuracy** on test video sequences
- 🔒 **100% offline** — no API calls, no internet required

---

## 🗂️ Project Structure

```
HAND GESTURE SIGN LANGUAGE PROJECT/
├── ASL_Project/
│   ├── src/
│   │   ├── app.py                   # Main live application (webcam + TTS)
│   │   ├── extract_keypoints.py     # Extract MediaPipe keypoints from videos
│   │   ├── augment_data.py          # Data augmentation for keypoint files
│   │   ├── train_model_pytorch.py   # Train the PyTorch LSTM-GRU model
│   │   ├── train_model.py           # Keras/TF training script (legacy)
│   │   ├── test_on_video.py         # Evaluate model accuracy on test videos
│   │   ├── grammar_fix.py           # Rule-based grammar correction module
│   │   ├── tts_kokoro.py            # Text-to-speech using Kokoro
│   │   ├── temporal_smoother.py     # Temporal smoothing for predictions
│   │   └── explore_data.py          # Data exploration utilities
│   ├── models/
│   │   ├── asl_model_best.pth       # Best PyTorch model weights (~1.4 MB)
│   │   ├── asl_model_final.pth      # Final PyTorch model weights (~1.4 MB)
│   │   ├── asl_model_best.keras     # Keras model weights (legacy, ~4 MB)
│   │   ├── asl_model_final.keras    # Keras model weights (legacy, ~4 MB)
│   │   └── idx_to_word.json         # Index-to-label mapping
│   ├── data/
│   │   ├── label_map.json           # Word-to-index label map
│   │   ├── keypoints/               # Extracted raw keypoint sequences (.npy)
│   │   └── keypoints_augmented/     # Augmented keypoint data (.npy)
│   │   ⚠️  videos/ and raw dataset files are NOT included — see Dataset section
│   ├── logs/                        # Training logs
│   ├── words_Trained_on.txt         # List of all 100 trained ASL words
│   └── requirements.txt             # Python dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/hand-gesture-sign-language.git
cd "hand-gesture-sign-language/HAND GESTURE SIGN LANGUAGE PROJECT/ASL_Project"
```

### 2. Download the dataset

This project uses the **WLASL (Word-Level American Sign Language)** dataset.
The raw videos and JSON metadata files are **not included** in this repository due to size.

Download from Kaggle:
```
https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed
```

Extract the contents into the `data/` directory:

```
ASL_Project/data/
├── videos/             ← MP4 video files
├── nslt_100.json       ← 100-word subset metadata
├── nslt_300.json       ← 300-word subset metadata
├── WLASL_v0.3.json     ← Full dataset metadata
└── wlasl_class_list.txt
```

### 3. Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
# Install PyTorch (CPU version)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
pip install mediapipe==0.10.13 opencv-python numpy pandas scikit-learn matplotlib requests tqdm kokoro sounddevice protobuf==4.25.3
```

> **Note:** `protobuf==4.25.3` is pinned for MediaPipe 0.10.13 compatibility. Do not upgrade it.

### 5. Extract keypoints from videos

```bash
python src/extract_keypoints.py
```

### 6. Augment the keypoints

```bash
python src/augment_data.py
```

### 7. Train the model

```bash
python src/train_model_pytorch.py
```

### 8. Run the live app

```bash
python src/app.py
```

---

## 🎮 Controls

| Key       | Action                              |
|-----------|-------------------------------------|
| `SPACE`   | Speak the accumulated sentence      |
| `C`       | Clear all accumulated words         |
| `Q`       | Quit the application                |

---

## 🧪 Testing & Accuracy

Run the video-based accuracy test:

```bash
python src/test_on_video.py
```

Expected output: **~95% accuracy** on 20 test videos.

---

## 📚 Dataset

| Property          | Detail                                                                                     |
|-------------------|--------------------------------------------------------------------------------------------|
| Name              | WLASL — Word-Level American Sign Language                                                  |
| Source            | [Kaggle — risangbaskoro/wlasl-processed](https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed) |
| Research Paper    | [Word-level Deep Sign Language Recognition from Video](https://arxiv.org/abs/1910.11006)   |
| Total videos      | 11,980 MP4 files                                                                           |
| Videos used       | 1,013 (WLASL100 subset)                                                                    |
| Words trained     | 100 ASL words                                                                              |

> ⚠️ The dataset is **not included** in this repository. Download it separately from Kaggle.

---

## 🧠 Model Architecture

```
Input: (30 frames × 201 keypoints)
         ↓
LSTM Layer   — 128 units, 2 layers, dropout 0.3
         ↓
GRU Layer    — 64 units
         ↓
Dense Layer  — 128 units, ReLU activation, dropout 0.3
         ↓
Output: 100-class softmax
```

| Component          | Detail                                          |
|--------------------|-------------------------------------------------|
| Keypoint extractor | MediaPipe Holistic (pose + both hands)          |
| Features per frame | 201 (75 pose + 63 left hand + 63 right hand)    |
| Sequence length    | 30 frames (~1 second)                           |
| Model type         | LSTM-GRU (sequential / temporal)                |
| Framework          | PyTorch                                         |
| Training samples   | 5,065 (after ×5 augmentation)                   |
| Validation accuracy| 93.9%                                           |
| Real-time accuracy | ~95% on test videos                             |

---

## 📦 Requirements

| Package              | Purpose                                         |
|----------------------|-------------------------------------------------|
| `torch`              | LSTM-GRU model inference                        |
| `mediapipe==0.10.13` | Hand and pose landmark detection                |
| `opencv-python`      | Webcam capture and display                      |
| `kokoro`             | Offline text-to-speech (~327 MB model download) |
| `sounddevice`        | Audio playback                                  |
| `protobuf==4.25.3`   | Required for MediaPipe 0.10.13 compatibility    |
| `scikit-learn`       | Data processing and evaluation                  |
| `numpy`              | Array operations and augmentation               |

Full dependency list: [`requirements.txt`](ASL_Project/requirements.txt)

---

## ⚠️ Known Issues & Notes

- **Protobuf pinned:** MediaPipe 0.10.13 requires `protobuf==4.25.3`. Upgrading either package will cause a runtime error.
- **TensorFlow not needed:** The live app uses PyTorch only. Keras weights (`.keras`) are kept for reference but are not used at inference time.
- **Windows TTS fallback:** If Kokoro fails to load, the app falls back to Windows Speech Synthesis automatically.
- **CPU-only inference:** PyTorch runs on CPU. Inference is fast enough for real-time use without a GPU.
- **ASL knowledge required:** The model was trained on real ASL signers. Random or approximate hand movements will produce unreliable predictions.

---

## 📝 100 Supported ASL Words

> accident, africa, all, apple, basketball, bed, before, bird, birthday, black, blue, book, bowling, brown, but, can, candy, chair, change, cheat, city, clothes, color, computer, cook, cool, corn, cousin, cow, dance, dark, deaf, decide, doctor, dog, drink, eat, enjoy, family, fine, finish, fish, forget, full, give, go, graduate, hat, hearing, help, hot, how, jacket, kiss, language, last, later, letter, like, man, many, medicine, meet, mother, need, no, now, orange, paint, paper, pink, pizza, play, pull, purple, right, same, school, secretary, shirt, short, son, study, table, tall, tell, thanksgiving, thin, thursday, time, walk, want, what, white, who, woman, work, wrong, year, yes

Full list also available in [`words_Trained_on.txt`](ASL_Project/words_Trained_on.txt).

---

## 👤 Author

**Jacob** — Built as part of a Hand Gesture Sign Language Recognition project.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
