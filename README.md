# 🫁 Lung Cancer CT Scan Classification using Xception

A Streamlit web application that uses a transfer-learning model built on
the **Xception** convolutional neural network to classify chest CT scan
images into four categories: **adenocarcinoma**, **large cell carcinoma**,
**normal**, and **squamous cell carcinoma**.

> ⚠️ **This is an educational/research prototype.** It is not a certified
> medical device and must never be used as a substitute for professional
> medical diagnosis. See the [Medical Disclaimer](#-medical-disclaimer)
> below.

---

## 📖 Project Overview

Lung cancer is one of the leading causes of cancer-related deaths
worldwide, and early detection through imaging plays a major role in
improving patient outcomes. This project demonstrates how a deep
convolutional neural network — pretrained on ImageNet and fine-tuned
through transfer learning — can be applied to chest CT scan images to
distinguish between several histological categories of lung cancer as
well as normal (non-cancerous) scans.

The project consists of:

1. A **training pipeline** (developed separately, see
   [Dataset Information](#-dataset-information)) that fine-tunes an
   Xception backbone on labeled CT scan images.
2. A **Streamlit web application** (`app.py`) that loads the trained
   model and provides an interactive interface for uploading a CT scan
   and viewing the model's prediction.

---

## 🎯 Problem Statement

Manually reviewing chest CT scans for signs of lung cancer is a
time-consuming task that requires specialized radiological expertise.
The goal of this project is to explore whether a deep learning image
classifier can assist in categorizing CT scan images into clinically
relevant classes, as a research and educational exercise in applying
transfer learning to medical imaging.

---

## 🧠 Model Architecture

The classification model uses **transfer learning** with the Xception
architecture:

| Component | Details |
|---|---|
| Base model | Xception, pretrained on ImageNet |
| Base trainable | `False` (frozen — weights are not updated during training) |
| `include_top` | `False` (original ImageNet classification head removed) |
| Pooling | `GlobalAveragePooling2D()` |
| Output layer | `Dense(4, activation="softmax")` |
| Input shape | `(350, 350, 3)` — RGB images |
| Optimizer | Adam |
| Loss function | Categorical Crossentropy |
| Preprocessing | Pixel values rescaled to the `[0, 1]` range (divide by 255.0) |

The frozen Xception backbone acts as a fixed feature extractor, while
only the newly added pooling and dense layers are trained on the CT
scan dataset. This approach allows the model to leverage rich visual
features learned from ImageNet even though the CT scan dataset is
comparatively small.

---

## 🗂 Dataset Information

The model was trained on the **Chest CT-Scan Images Dataset**, a
publicly available dataset (e.g. via Kaggle) organized into `train`,
`valid`, and `test` folders, each containing subfolders for the four
classes below. Images were loaded using Keras'
`ImageDataGenerator` with:

- Rescaling: `1./255`
- Horizontal flip augmentation (training set only)
- Target size: `350 x 350`
- Color mode: RGB
- Class mode: categorical

> This repository does not redistribute the dataset. If you wish to
> retrain the model, obtain the dataset from its original source and
> follow standard Kaggle API usage guidelines.

---

## 🏷️ Prediction Classes

The model outputs a probability distribution across four classes, in
this exact order (matching the trained output layer):

| Index | Class | Description |
|---|---|---|
| 0 | `adenocarcinoma` | A type of non-small cell lung cancer |
| 1 | `large.cell.carcinoma` | A type of non-small cell lung cancer |
| 2 | `normal` | No cancerous abnormality detected |
| 3 | `squamous.cell.carcinoma` | A type of non-small cell lung cancer |

---

## 🛠 Technologies Used

- **Python 3.10+**
- **TensorFlow / Keras** — model definition, training, and inference
- **Xception** — pretrained CNN backbone (ImageNet weights)
- **Streamlit** — interactive web application framework
- **NumPy** — numerical processing
- **Pillow (PIL)** — image loading and preprocessing
- **h5py** — reading the `.h5` model weight format

---

## 📁 Project Structure

```text
lung-cancer-xception-streamlit/
│
├── app.py                 # Streamlit web application
├── requirements.txt       # Python dependencies
├── README.md               # Project documentation (this file)
├── LICENSE                 # MIT License
├── .gitignore               # Files/folders excluded from git
│
└── model/
    ├── .gitkeep
    ├── PLACE_MODEL_HERE.txt          # Instructions (placeholder)
    └── lung_cancer_xception_93_model.h5   # ← you add this file
```

---

## ⚙️ Installation Instructions

1. **Clone or download this repository**

   ```bash
   git clone https://github.com/<your-username>/lung-cancer-xception-streamlit.git
   cd lung-cancer-xception-streamlit
   ```

2. **Create a virtual environment (recommended)**

   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

---

## 📦 How to Add the Trained Model

Because trained Xception `.h5` model files are typically 80–100+ MB,
the actual model weights are **not included** in this repository. A
placeholder file (`model/PLACE_MODEL_HERE.txt`) explains this in the
`model/` folder.

To run the application with real predictions:

1. Train the model yourself using a training script that follows the
   architecture described above, **or** obtain a copy of an already
   trained `lung_cancer_xception_93_model.h5` file.
2. Place the file inside the `model/` directory so the path is exactly:

   ```text
   model/lung_cancer_xception_93_model.h5
   ```

3. (Optional) Delete `model/PLACE_MODEL_HERE.txt` once the real model
   is in place.

If the model file is missing, the app will display:

> "Trained model not found. Please place
> lung_cancer_xception_93_model.h5 inside the model folder."

---

## ▶️ How to Run the Application

Once dependencies are installed and the model file is in place:

```bash
streamlit run app.py
```

Streamlit will start a local development server and print a URL
(typically `http://localhost:8501`) that you can open in your browser.

---

## 🚀 GitHub Upload Commands

```bash
git init
git add .
git commit -m "Initial commit: Lung Cancer CT Scan Classification with Xception"
git branch -M main
git remote add origin https://github.com/<your-username>/lung-cancer-xception-streamlit.git
git push -u origin main
```

> Note: The `.gitignore` file excludes `model/*.h5` by default, since
> model weight files are large binaries that generally should not be
> committed directly to a standard git repository. Consider using
> [Git LFS](https://git-lfs.com/) or hosting the model file externally
> (e.g. Hugging Face Hub, Google Drive, or a release asset) if you want
> to distribute it alongside your code.

---

## 🔄 Example Prediction Workflow

1. Open the application in your browser.
2. Upload a chest CT scan image (`.png`, `.jpg`, or `.jpeg`).
3. The uploaded image is displayed in a large preview panel.
4. Click **"🔍 Predict CT Scan"**.
5. The app loads the cached Xception model (loaded once and reused).
6. The image is preprocessed exactly as during training:
   - Converted to RGB
   - Resized to `350 x 350`
   - Converted to a NumPy array
   - Pixel values divided by `255.0`
   - Batch dimension added
7. The model returns a softmax probability distribution over the four
   classes.
8. The application displays:
   - The predicted class
   - The confidence percentage
   - A full breakdown of all four class probabilities
   - A visual indicator distinguishing "normal" from "abnormal" results

Example output:

```text
Prediction Result

Predicted Class:      Adenocarcinoma
Confidence:            93.42%

Class Probabilities
Adenocarcinoma            93.42%
Large Cell Carcinoma       2.13%
Normal                     1.86%
Squamous Cell Carcinoma    2.59%
```

(All values shown in the running application are computed live from
the model — nothing is hard-coded.)

Use **"🔄 Reset / New Prediction"** to clear the current image and
result and start over.

---

## ⚠️ Limitations

- The model was trained on a specific, limited dataset and may not
  generalize well to CT scans from different scanners, institutions,
  or patient populations.
- Image classification performance depends heavily on image quality,
  framing, and preprocessing consistency.
- The model performs **image-level classification only** — it does not
  perform segmentation, localization, or staging.
- No model is perfectly accurate; false positives and false negatives
  are possible.
- This project has not undergone clinical validation, regulatory
  review, or approval of any kind.

---

## 🩺 Medical Disclaimer

**This application is an educational/research prototype for CT image
classification. Model predictions should not be used as a substitute
for professional medical diagnosis.** Always consult a qualified
healthcare provider for any medical concerns, symptoms, or decisions.
The authors and contributors of this project assume no liability for
decisions made based on the output of this application.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
