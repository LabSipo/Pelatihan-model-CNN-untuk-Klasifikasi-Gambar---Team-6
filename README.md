# Herbal Leaf Image Classification — Team 6 (Collaborative Archive)

## Project Overview
A collaborative deep learning coursework project (forked from `sains-data/Pelatihan-model-CNN-untuk-Klasifikasi-Gambar---Team-6`) building a **PyTorch CNN** classifier and **Streamlit** prototype for 10 Indonesian herbal leaf classes.

> **Note:** For the standalone portfolio version with pre-trained model weights, visualizations, and updated Streamlit interface, see [**herbal-leaf-classification-cnn**](https://github.com/LabSipo/herbal-leaf-classification-cnn).

## Background
Developed as a team coursework assignment to practice end-to-end deep learning workflows—moving from image dataset preparation in Google Colab to wrapping a trained PyTorch model inside a lightweight web interface.

**Team Members:**
- Syifa Alwan Aulia
- Ahmad Zidan Wirawan
- Silvia Damayanti

## Objectives
- Load and preprocess a multi-class herbal leaf dataset using PyTorch `ImageFolder`.
- Implement and train a custom `SimpleCNN` architecture using `Adam` optimization.
- Prototype a Streamlit web application (`app.py`) for uploading leaf images and predicting class labels.

## Dataset
- **Source:** Herbal leaf dataset (Mendeley Data) containing 10 leaf categories: *Belimbing Wuluh, Jambu Biji, Jeruk Nipis, Kemangi, Lidah Buaya, Nangka, Pandan, Pepaya, Seledri,* and *Sirih*.
- *Note: Dataset images and the 51 MB model weights file are not hosted in this fork (a broken Git LFS pointer was removed during repository cleanup).*

## Tools & Technologies
- **Language:** Python 3
- **Deep Learning:** PyTorch, Torchvision
- **Web App:** Streamlit
- **Utilities:** Pillow, NumPy, Matplotlib

## Methodology
1. **Preprocessing:** Resized images to `224 x 224` and normalized RGB channels with ImageNet mean/std before splitting `80/20` into training and validation loaders (batch size `32`).
2. **Architecture (`SimpleCNN`):** Two convolutional blocks (`3 -> 16 -> 32` channels with `ReLU` and `MaxPool2d`) followed by two fully connected layers (`32 * 56 * 56 -> 128 -> 10`).
3. **Optimization:** Trained for 10 epochs using `CrossEntropyLoss` and `Adam(lr=0.001)`.

## Results & Evaluation
- **Epoch 1:** Train Accuracy `100.00%`, Valid Accuracy **82.57%** (`Valid Loss: 0.7575`)
- **Epoch 10:** Train Accuracy `100.00%`, Valid Accuracy **82.29%** (`Valid Loss: 0.8514`)
- Validation accuracy stabilized around **82.00%–82.57%**, with rising validation loss indicating overfitting.

## Visualization
Training curves and sample class grids are generated inside `notebooks/herbal_leaf_cnn_team6.ipynb` and documented in full in [**herbal-leaf-classification-cnn**](https://github.com/LabSipo/herbal-leaf-classification-cnn).

## Installation & Usage
```bash
git clone https://github.com/LabSipo/Pelatihan-model-CNN-untuk-Klasifikasi-Gambar---Team-6.git
cd Pelatihan-model-CNN-untuk-Klasifikasi-Gambar---Team-6
pip install -r requirements.txt
```
Place trained weights at `models/leaf_cnn_weights.pth` (or train via `notebooks/herbal_leaf_cnn_team6.ipynb`), then run:
```bash
streamlit run app.py
```

## Conclusion
This team repository documents the collaborative foundation for our herbal leaf classification coursework, establishing the `SimpleCNN` architecture and Streamlit integration pattern later refined in `herbal-leaf-classification-cnn`.
