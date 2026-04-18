# 😷 Face Mask Detection System

A real-time computer vision pipeline built with **TensorFlow**, **Keras**, and **OpenCV** to detect face masks in video streams. This project utilizes Deep Learning to help monitor safety compliance in public spaces.

---

## 🌟 Features
* **Two-Stage Pipeline:** High-accuracy face localization followed by specialized mask classification.
* **Real-Time Performance:** Optimized for high frame rates (30+ FPS) on standard CPUs using MobileNetV2.
* **Robust Detection:** Capable of detecting multiple faces simultaneously under varying lighting and angles.
* **Data Augmentation:** Trained with augmented datasets to handle real-world noise and different mask types/colors.

---

## 🏗️ Technical Architecture

### 1. Face Detection
We use a **Caffe-based ResNet-10 SSD (Single Shot Detector)**. This model is more robust to facial occlusions and orientations compared to traditional Haar Cascades, ensuring the classifier receives a high-quality crop of the face.

### 2. Mask Classification
The classifier uses **MobileNetV2** architecture. By employing **Transfer Learning**, we leverage pre-trained weights from ImageNet and fine-tune them on a specialized "Mask vs. No Mask" dataset. 

---

## 📂 Project Structure

| File | Purpose |
| :--- | :--- |
| `train_mask_detector.py` | Loads dataset, performs data augmentation, trains the model, and outputs metrics. |
| `detect_mask_video.py` | Main script for real-time inference via webcam or video file. |
| `mask_detector.model` | The serialized Keras model file containing the trained weights. |
| `plot.png` | A summary graph showing training accuracy and loss curves. |

---

## 🚀 Getting Started

### Prerequisites
* Python 3.7+
* Webcam (for live detection)

### Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Asmaagaber89782/Face-Mask-detection.git](https://github.com/Asmaagaber89782/Face-Mask-detection.git)
   cd Face-Mask-detection
