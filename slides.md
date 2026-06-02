---
theme: default
title: ASL Sign Language Translator
titleTemplate: '%s — Real-Time, Offline'
info: |
  ## ASL Sign Language Translator
  A complete walkthrough of building a real-time,
  offline American Sign Language recognition system.
transition: slide-left
highlighter: shiki
lineNumbers: false
fonts:
  sans: 'Inter'
  mono: 'Fira Code'
---

<div class="flex flex-col items-center justify-center h-full text-center">

<div class="text-6xl mb-4">🤟</div>

# ASL Sign Language Translator

<p class="text-2xl text-gray-400 mt-2 mb-6">Real-Time · Offline · 94% Accurate</p>

<div class="flex gap-8 justify-center mt-6 text-sm">
  <div class="px-4 py-2 rounded-lg bg-blue-500 bg-opacity-20 border border-blue-400 border-opacity-30">
    <span class="text-blue-300 font-bold">100</span><span class="text-gray-400 ml-1">ASL Words</span>
  </div>
  <div class="px-4 py-2 rounded-lg bg-purple-500 bg-opacity-20 border border-purple-400 border-opacity-30">
    <span class="text-purple-300 font-bold">94%</span><span class="text-gray-400 ml-1">Accuracy</span>
  </div>
  <div class="px-4 py-2 rounded-lg bg-green-500 bg-opacity-20 border border-green-400 border-opacity-30">
    <span class="text-green-300 font-bold">100%</span><span class="text-gray-400 ml-1">Offline</span>
  </div>
</div>

</div>

<!--
Welcome slide. This project is a full end-to-end ASL translator — webcam in, spoken English out, no internet required.
-->

---
layout: section
transition: slide-left
---

# The Problem

<p class="text-xl text-gray-400 mt-2">Bridging the communication gap between ASL signers and the hearing world</p>

---
layout: two-cols
transition: slide-left
---

## What We Built

<v-clicks>

- 📷 **Real-time webcam** sign recognition
- 🧠 **LSTM-GRU neural network** trained on real signers
- ✍️ **Grammar correction** for natural English sentences
- 🔊 **Text-to-speech** output with Kokoro TTS
- 🔌 **Fully offline** — no APIs, no internet

</v-clicks>

::right::

<div class="ml-8 mt-8">

## The Pipeline

<v-clicks>

```
WEBCAM
  ↓
MediaPipe Holistic
  ↓
30 Frames Collected
  ↓
LSTM-GRU Network
  ↓
Temporal Smoother
  ↓
Grammar Fix
  ↓
Kokoro TTS 🔊
```

</v-clicks>

</div>

<!--
High level overview. Key selling points: offline, real-time, and handles the full pipeline from camera to speech.
-->

---
layout: section
transition: slide-left
---

# Stage 1 — Data

<p class="text-xl text-gray-400 mt-2">WLASL100 Dataset</p>

---
transition: slide-left
---

## Dataset: WLASL100

<div class="grid grid-cols-3 gap-6 mt-8">

<div v-click class="p-5 rounded-xl border border-gray-700 bg-gray-800 bg-opacity-50 text-center">
  <div class="text-4xl font-bold text-blue-400">100</div>
  <div class="text-gray-400 mt-1 text-sm">ASL words</div>
</div>

<div v-click class="p-5 rounded-xl border border-gray-700 bg-gray-800 bg-opacity-50 text-center">
  <div class="text-4xl font-bold text-purple-400">11,980</div>
  <div class="text-gray-400 mt-1 text-sm">Raw MP4 videos</div>
</div>

<div v-click class="p-5 rounded-xl border border-gray-700 bg-gray-800 bg-opacity-50 text-center">
  <div class="text-4xl font-bold text-green-400">1,013</div>
  <div class="text-gray-400 mt-1 text-sm">Videos processed</div>
</div>

</div>

<div v-click class="mt-10 p-5 rounded-xl border border-yellow-500 border-opacity-40 bg-yellow-500 bg-opacity-10">

**⚠️ Challenge:** Only ~10 samples per word — far too few to train a robust model.

**✅ Solution:** Data augmentation — each sample duplicated **5×**

</div>

---
transition: slide-left
---

## Data Augmentation Strategy

<p class="text-gray-400 mb-6">1,013 samples → <span class="text-green-400 font-bold">5,065 samples</span></p>

<v-clicks>

| Technique | What it does |
|-----------|-------------|
| **Original** | Kept as-is |
| **Noise** | Small random jitter ±0.01 on keypoints |
| **Flip** | Mirror left-right (simulate other signer) |
| **Time Stretch** | Speed up or slow down 0.8×–1.2× |
| **Scale** | Make gesture bigger or smaller 0.8×–1.2× |

</v-clicks>

<div v-click class="mt-6 text-center text-lg text-green-400 font-semibold">
  Result: accuracy jumped from 10% → 94% 🚀
</div>

---
layout: section
transition: slide-left
---

# Stage 2 — Keypoints

<p class="text-xl text-gray-400 mt-2">MediaPipe Holistic Extraction</p>

---
transition: slide-left
---

## Keypoint Extraction

<div class="grid grid-cols-2 gap-8 mt-4">

<div>

### What MediaPipe captures

<v-clicks>

- **Body pose** — 25 landmarks × 3 coords = **75 numbers**
- **Left hand** — 21 landmarks × 3 coords = **63 numbers**
- **Right hand** — 21 landmarks × 3 coords = **63 numbers**

</v-clicks>

<div v-click class="mt-6 p-4 rounded-lg bg-blue-500 bg-opacity-10 border border-blue-500 border-opacity-30">

### Per-video output

```
30 frames × 201 features
→ shape: (30, 201)
→ saved as .npy file
```

</div>

</div>

<div class="flex flex-col justify-center items-center">

<div v-click class="p-6 rounded-2xl bg-gray-800 text-center w-full">

```
201 keypoints / frame
= 75 pose
+ 63 left hand
+ 63 right hand
```

<div class="mt-4 text-4xl font-bold text-blue-400">201</div>
<div class="text-gray-400 text-sm">features per frame</div>

</div>

</div>

</div>

---
layout: section
transition: slide-left
---

# Stage 3 — Model

<p class="text-xl text-gray-400 mt-2">LSTM-GRU Neural Network</p>

---
transition: slide-left
---

## Model Architecture

<div class="grid grid-cols-2 gap-8">

<div>

```python {1|3-4|6|8-9|11-12|all}
Input: (30, 201)
# 30 frames × 201 features
↓
LSTM (128 units, 2 layers, dropout=0.3)
↓
GRU (64 units)
↓
Take last timestep
↓
Dense (128 units, ReLU)
↓
Dropout (0.3)
↓
Softmax (100 classes)
```

</div>

<div class="flex flex-col gap-4 justify-center">

<div v-click class="p-3 rounded-lg bg-gray-800 border border-gray-600">
  <div class="text-xs text-gray-500">Framework</div>
  <div class="font-bold text-blue-300">PyTorch 2.11</div>
</div>

<div v-click class="p-3 rounded-lg bg-gray-800 border border-gray-600">
  <div class="text-xs text-gray-500">Optimizer</div>
  <div class="font-bold text-purple-300">Adam (lr=0.001)</div>
</div>

<div v-click class="p-3 rounded-lg bg-gray-800 border border-gray-600">
  <div class="text-xs text-gray-500">Loss Function</div>
  <div class="font-bold text-pink-300">Cross Entropy</div>
</div>

<div v-click class="p-3 rounded-lg bg-gray-800 border border-gray-600">
  <div class="text-xs text-gray-500">Training</div>
  <div class="font-bold text-green-300">100 epochs, early stop at patience=15</div>
</div>

</div>

</div>

---
layout: section
transition: slide-left
---

# Stage 4 — Results

<p class="text-xl text-gray-400 mt-2">Training Outcomes</p>

---
transition: slide-left
---

## Training Results

<div class="grid grid-cols-3 gap-6 mt-8">

<div v-click class="p-6 rounded-2xl text-center border border-blue-500 border-opacity-40 bg-blue-500 bg-opacity-10">
  <div class="text-5xl font-bold text-blue-400">97.4%</div>
  <div class="text-gray-400 mt-2">Training Accuracy</div>
</div>

<div v-click class="p-6 rounded-2xl text-center border border-purple-500 border-opacity-40 bg-purple-500 bg-opacity-10">
  <div class="text-5xl font-bold text-purple-400">93.9%</div>
  <div class="text-gray-400 mt-2">Validation Accuracy</div>
</div>

<div v-click class="p-6 rounded-2xl text-center border border-green-500 border-opacity-40 bg-green-500 bg-opacity-10">
  <div class="text-5xl font-bold text-green-400">95%</div>
  <div class="text-gray-400 mt-2">Real-time Video Test</div>
  <div class="text-sm text-gray-500 mt-1">(19/20 correct)</div>
</div>

</div>

<div v-click class="mt-8 p-5 rounded-xl border border-green-500 border-opacity-30 bg-green-500 bg-opacity-5 text-center">

**No overfitting** — train and validation curves tracked closely together.

Augmentation was the **key breakthrough**: 10% → 94% accuracy.

</div>

---
layout: section
transition: slide-left
---

# Stage 5 — Post-Processing

<p class="text-xl text-gray-400 mt-2">Smoother · Grammar · TTS</p>

---
layout: two-cols
transition: slide-left
---

## Temporal Smoother

**Problem:** Model predicts every frame — causes random flickering

<v-clicks>

**Solution:**
- Commit a word only when it appears in **70% of the last 10 predictions**
- **5 second cooldown** between words to allow transition time

**Effect:** Stable, clean word output instead of noise

</v-clicks>

::right::

## Grammar Fix

<div class="ml-4">

**Problem:** ASL word order ≠ English

<v-click>

> Signing: `"water want i"`
> Output: `"I want water."`

</v-click>

<v-clicks>

**Rule-based reordering:**
- Subjects (I, you, he) → **front**
- Verbs → **middle**
- Objects → **end**
- "Please" → always **last**

**Why not AI?** TinyLlama was tested but gave unreliable outputs — responded in French, added emojis. Rule-based won.

</v-clicks>

</div>

---
transition: slide-left
---

## Text-to-Speech: Kokoro TTS

<div class="grid grid-cols-2 gap-8 mt-6">

<div>

<v-clicks>

- **Model:** `hexgrad/Kokoro-82M`
- **Size:** 327 MB
- **Voice:** `af_heart` (American English female)
- **100% offline** — zero API calls
- **Fallback:** Windows built-in speech if Kokoro fails

</v-clicks>

</div>

<div v-click class="p-6 rounded-2xl bg-gray-800 text-center flex flex-col justify-center items-center gap-3">

<div class="text-5xl">🔊</div>
<div class="text-2xl font-bold text-green-400">327 MB</div>
<div class="text-gray-400 text-sm">Fully offline neural TTS</div>

<div class="mt-4 p-3 rounded-lg bg-green-500 bg-opacity-10 border border-green-500 border-opacity-30 text-sm text-green-300">
  No API key · No internet · No latency
</div>

</div>

</div>

---
layout: section
transition: slide-left
---

# Stage 6 — Live App

<p class="text-xl text-gray-400 mt-2">The Full Experience</p>

---
transition: slide-left
---

## Live App — UI & Controls

<div class="grid grid-cols-2 gap-8 mt-4">

<div>

### On-screen display

<v-clicks>

- 🦴 Live **skeleton landmarks** on body and hands
- 🔤 Current detected **word + confidence %**
- 📊 **Frame collection** progress bar
- 📝 Accumulated words list
- 🗣 Last spoken sentence

</v-clicks>

</div>

<div>

### Keyboard controls

<div class="mt-4 flex flex-col gap-3">

<div v-click class="flex items-center gap-4 p-3 rounded-lg bg-gray-800">
  <kbd class="px-3 py-1 rounded bg-gray-700 border border-gray-600 font-mono text-sm">SPACE</kbd>
  <span class="text-gray-300">Speak the current sentence</span>
</div>

<div v-click class="flex items-center gap-4 p-3 rounded-lg bg-gray-800">
  <kbd class="px-3 py-1 rounded bg-gray-700 border border-gray-600 font-mono text-sm">C</kbd>
  <span class="text-gray-300">Clear accumulated words</span>
</div>

<div v-click class="flex items-center gap-4 p-3 rounded-lg bg-gray-800">
  <kbd class="px-3 py-1 rounded bg-gray-700 border border-gray-600 font-mono text-sm">Q</kbd>
  <span class="text-gray-300">Quit the application</span>
</div>

</div>

</div>

</div>

---
layout: section
transition: slide-left
---

# Challenges Solved

<p class="text-xl text-gray-400 mt-2">Engineering problems and how we beat them</p>

---
transition: slide-left
---

## Technical Challenges

<div class="mt-4 flex flex-col gap-3">

<div v-click class="p-4 rounded-xl bg-gray-800 border border-gray-700 grid grid-cols-3 gap-4 items-center">
  <div><span class="text-red-400 font-bold">Protobuf conflict</span><br><span class="text-xs text-gray-500">MediaPipe vs TensorFlow version clash</span></div>
  <div class="text-center text-gray-600">→</div>
  <div class="text-green-400 text-sm">Switched to <strong>PyTorch</strong> — zero conflicts</div>
</div>

<div v-click class="p-4 rounded-xl bg-gray-800 border border-gray-700 grid grid-cols-3 gap-4 items-center">
  <div><span class="text-red-400 font-bold">Low accuracy (10%)</span><br><span class="text-xs text-gray-500">Only ~10 samples per word</span></div>
  <div class="text-center text-gray-600">→</div>
  <div class="text-green-400 text-sm"><strong>5× data augmentation</strong> → 94% accuracy</div>
</div>

<div v-click class="p-4 rounded-xl bg-gray-800 border border-gray-700 grid grid-cols-3 gap-4 items-center">
  <div><span class="text-red-400 font-bold">Flickering predictions</span><br><span class="text-xs text-gray-500">Model predicts every frame</span></div>
  <div class="text-center text-gray-600">→</div>
  <div class="text-green-400 text-sm"><strong>Temporal smoother</strong> with 70% threshold</div>
</div>

<div v-click class="p-4 rounded-xl bg-gray-800 border border-gray-700 grid grid-cols-3 gap-4 items-center">
  <div><span class="text-red-400 font-bold">Grammar mismatch</span><br><span class="text-xs text-gray-500">ASL order ≠ English</span></div>
  <div class="text-center text-gray-600">→</div>
  <div class="text-green-400 text-sm"><strong>Rule-based SVO</strong> reordering</div>
</div>

<div v-click class="p-4 rounded-xl bg-gray-800 border border-gray-700 grid grid-cols-3 gap-4 items-center">
  <div><span class="text-red-400 font-bold">TinyLlama unreliable</span><br><span class="text-xs text-gray-500">Random outputs, wrong languages</span></div>
  <div class="text-center text-gray-600">→</div>
  <div class="text-green-400 text-sm">Replaced with <strong>deterministic rules</strong></div>
</div>

</div>

---
transition: slide-left
---

## Tech Stack

<div class="grid grid-cols-2 gap-6 mt-6">

<div v-click class="p-4 rounded-xl bg-gray-800 border border-gray-700">
  <div class="text-xs text-gray-500 mb-1">Language</div>
  <div class="font-bold text-yellow-300">Python 3.12</div>
</div>

<div v-click class="p-4 rounded-xl bg-gray-800 border border-gray-700">
  <div class="text-xs text-gray-500 mb-1">Keypoint Extraction</div>
  <div class="font-bold text-blue-300">MediaPipe Holistic</div>
</div>

<div v-click class="p-4 rounded-xl bg-gray-800 border border-gray-700">
  <div class="text-xs text-gray-500 mb-1">Deep Learning</div>
  <div class="font-bold text-orange-300">PyTorch 2.11</div>
</div>

<div v-click class="p-4 rounded-xl bg-gray-800 border border-gray-700">
  <div class="text-xs text-gray-500 mb-1">Model Type</div>
  <div class="font-bold text-purple-300">LSTM-GRU (sequential)</div>
</div>

<div v-click class="p-4 rounded-xl bg-gray-800 border border-gray-700">
  <div class="text-xs text-gray-500 mb-1">Dataset</div>
  <div class="font-bold text-green-300">WLASL100 (Kaggle)</div>
</div>

<div v-click class="p-4 rounded-xl bg-gray-800 border border-gray-700">
  <div class="text-xs text-gray-500 mb-1">Text-to-Speech</div>
  <div class="font-bold text-pink-300">Kokoro TTS (82M)</div>
</div>

<div v-click class="p-4 rounded-xl bg-gray-800 border border-gray-700">
  <div class="text-xs text-gray-500 mb-1">Computer Vision</div>
  <div class="font-bold text-cyan-300">OpenCV</div>
</div>

<div v-click class="p-4 rounded-xl bg-gray-800 border border-gray-700">
  <div class="text-xs text-gray-500 mb-1">Grammar Fix</div>
  <div class="font-bold text-red-300">Rule-based (Python)</div>
</div>

</div>

---
transition: slide-left
---

## Project File Structure

```
ASL_Project/
├── data/
│   ├── videos/              ← 11,980 raw MP4 files
│   ├── keypoints/           ← 1,013 extracted .npy files
│   ├── keypoints_augmented/ ← 5,065 augmented .npy files
│   └── label_map.json       ← word → index mapping
├── models/
│   ├── asl_model_best.pth   ← best trained model
│   └── idx_to_word.json     ← index → word mapping
├── src/
│   ├── extract_keypoints.py
│   ├── augment_data.py
│   ├── train_model_pytorch.py
│   ├── temporal_smoother.py
│   ├── grammar_fix.py
│   ├── tts_kokoro.py
│   └── app.py               ← 🚀 main entry point
└── logs/
    └── training_curves_pytorch.png
```

---
layout: center
transition: fade
---

<div class="text-center">

<div class="text-6xl mb-6">🤟</div>

# Key Numbers

<div class="grid grid-cols-4 gap-4 mt-8">

<div class="p-4 rounded-xl bg-blue-500 bg-opacity-10 border border-blue-500 border-opacity-30">
  <div class="text-3xl font-bold text-blue-400">100</div>
  <div class="text-xs text-gray-400 mt-1">Words Recognised</div>
</div>

<div class="p-4 rounded-xl bg-purple-500 bg-opacity-10 border border-purple-500 border-opacity-30">
  <div class="text-3xl font-bold text-purple-400">11,980</div>
  <div class="text-xs text-gray-400 mt-1">Raw Videos</div>
</div>

<div class="p-4 rounded-xl bg-green-500 bg-opacity-10 border border-green-500 border-opacity-30">
  <div class="text-3xl font-bold text-green-400">5,065</div>
  <div class="text-xs text-gray-400 mt-1">Training Samples</div>
</div>

<div class="p-4 rounded-xl bg-pink-500 bg-opacity-10 border border-pink-500 border-opacity-30">
  <div class="text-3xl font-bold text-pink-400">201</div>
  <div class="text-xs text-gray-400 mt-1">Features/Frame</div>
</div>

<div class="p-4 rounded-xl bg-yellow-500 bg-opacity-10 border border-yellow-500 border-opacity-30">
  <div class="text-3xl font-bold text-yellow-400">30</div>
  <div class="text-xs text-gray-400 mt-1">Frames/Prediction</div>
</div>

<div class="p-4 rounded-xl bg-orange-500 bg-opacity-10 border border-orange-500 border-opacity-30">
  <div class="text-3xl font-bold text-orange-400">94%</div>
  <div class="text-xs text-gray-400 mt-1">Val. Accuracy</div>
</div>

<div class="p-4 rounded-xl bg-teal-500 bg-opacity-10 border border-teal-500 border-opacity-30">
  <div class="text-3xl font-bold text-teal-400">327MB</div>
  <div class="text-xs text-gray-400 mt-1">Kokoro TTS</div>
</div>

<div class="p-4 rounded-xl bg-cyan-500 bg-opacity-10 border border-cyan-500 border-opacity-30">
  <div class="text-3xl font-bold text-cyan-400">0</div>
  <div class="text-xs text-gray-400 mt-1">Internet Required</div>
</div>

</div>

</div>

---
layout: end
transition: fade
---

<div class="text-center">

# Thank You 🤟

<p class="text-xl text-gray-400 mt-2">Sign → Recognise → Fix Grammar → Speak</p>

<p class="text-sm text-gray-600 mt-8">Built with PyTorch · MediaPipe · Kokoro TTS · OpenCV</p>

</div>
