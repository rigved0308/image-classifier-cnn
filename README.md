Intern ID: CITS724
# 🧠 Image Classifier CNN

> A real-time image classification web app powered by a custom-trained Convolutional Neural Network (CNN), built with TensorFlow/Keras and deployed on Streamlit Cloud.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-CNN-D00000?style=for-the-badge&logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-rigved0308-181717?style=for-the-badge&logo=github&logoColor=white)


---

## 📸 About the Project

This project is part of a **CodTech IT Solutions** summer internship focused on Deep Learning. It demonstrates how a CNN model can be trained from scratch, saved, and served through a user-friendly web application. Users can upload any image and receive an instant prediction with a confidence score.

---

## ✨ Features

- 📤 Upload any image (JPG, PNG, JPEG)
- 🤖 Real-time CNN-based image classification
- 📊 Displays predicted class name + confidence percentage
- 🧹 Clean, minimal Streamlit interface
- ☁️ Fully deployed on Streamlit Cloud
- 🔁 Easily retrain with your own dataset

---

## 🗂️ Project Structure

```bash
image-classifier-cnn/
│
├── app.py                  # Streamlit web application (main entry point)
├── predict.py              # Image preprocessing and model prediction pipeline
├── train.py                # CNN model training script with data augmentation
├── utils.py                # Utility/helper functions
├── requirements.txt        # Python package dependencies
├── cnn_model.h5            # Trained CNN model weights (HDF5 format)
├── class_names.json        # Class label to index mapping
└── .devcontainer/          # Dev container configuration for GitHub Codespaces
```
CNN Model Architecture
Input Image (150×150×3)
↓
Conv2D (32 filters, 3×3, ReLU) → MaxPooling2D (2×2)
↓
Conv2D (64 filters, 3×3, ReLU) → MaxPooling2D (2×2)
↓
Conv2D (128 filters, 3×3, ReLU) → MaxPooling2D (2×2)
↓
Flatten
↓
Dense (128 units, ReLU) → Dropout (0.5)
↓
Dense (num_classes, Softmax)
↓
Predicted Class + Confidence Score

---


---

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/rigved0308/image-classifier-cnn.git
cd image-classifier-cnn
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app locally

```bash
streamlit run app.py
```

App opens at → `http://localhost:8501`

---

## 🏋️ Train Your Own Model

Place your image dataset in the following structure:


## 🧱 CNN Model Architecture
