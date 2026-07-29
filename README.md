# COVID-19 Patient Outcome Prediction: Custom Neural Network from Scratch

A deep learning project built entirely from first principles using **NumPy** to predict and analyze patient outcomes from a COVID-19 medical dataset. This project avoids high-level deep learning frameworks (like TensorFlow, PyTorch, or Keras) to demonstrate a complete understanding of mathematical backpropagation, custom layer activation, and gradient descent optimization.

---

## 🚀 Key Features
- **100% Custom Implementation:** Feedforward neural network architecture, backpropagation, weight initialization, and activation derivatives written completely in NumPy.
- **Architectural Comparisons:** Evaluated single-layer and deep multi-layer neural network designs.
- **Advanced Optimization:** Implemented both Batch Gradient Descent and **Mini-Batch Gradient Descent** for faster convergence and lower loss.
- **Gradient Diagnostics:** Explored gradient behavior and activation thresholds to prevent vanishing gradients.

---

## 📊 Model Architecture & Performance Comparison

All experiments were conducted on preprocessed clinical indicators, features, and patient outcome labels:

| Neural Network Configuration | Optimization Method | Training Loss | Training Accuracy | Test Accuracy |
| :--- | :--- | :---: | :---: | :---: |
| Single Hidden-Layer (Baseline) | Batch Gradient Descent | 0.5495 | 92.67% | 92.63% |
| Three Hidden-Layer (Deep) | Batch Gradient Descent | 0.5496 | 92.67% | 92.67% |
| Single Hidden-Layer + Xavier Init | Batch Gradient Descent | 0.1446 | 92.67% | 92.63% |
| **Single Hidden-Layer (Best)** | **Mini-Batch Gradient Descent** | **0.1234** | **94.46%** | **94.34%** |

### Key Takeaways:
- **Optimization Impact:** Switching to Mini-Batch Gradient Descent significantly accelerated model learning, driving the Binary Cross-Entropy loss down from `0.5495` to `0.1234` and improving test accuracy to **94.34%**.
- **Model Generalization:** The minimal difference (~0.12%) between training and test accuracy indicates that the model generalizes robustly and does not suffer from overfitting.
- **Xavier Initialization:** Dropped the loss from `0.60` to `0.17` in just the first 100 epochs — a 4× faster convergence compared to standard random initialization.
- **Network Depth:** Simply adding more layers did not improve performance; without proper initialization and tuning, deeper networks suffer vanishing gradients (Layer 1 gradient norm: `0.000004` vs Output: `0.002424`).

---

## 📈 Project Outcome Dashboard

The visualization below summarizes the complete experimental results across all model configurations in a single 5-panel dashboard, generated using **Matplotlib** and **Seaborn**.

![COVID-19 Deep Learning — Project Outcome Dashboard](covid19_dl_outcome.png)

### Dashboard Panels Explained

| Panel | Description |
| :--- | :--- |
| **Model Accuracy Comparison** *(top, full width)* | Grouped bar chart comparing Train vs Test accuracy across all 4 model variants. The best model (Mini-Batch GD) is highlighted with **94.34% test accuracy**. |
| **Loss Curve — Batch GD** *(top right)* | Training loss curve for the 1-hidden-layer Batch GD model over 1,000 epochs, showing steady descent from `0.6931` → `0.5495`. |
| **Loss: Batch GD vs Xavier Init** *(bottom left)* | Side-by-side loss curves showing how Xavier initialization (`lr=0.08`) drops loss to `~0.17` within 100 epochs vs `~0.67` for standard init — demonstrating drastically faster convergence. |
| **Vanishing Gradient Analysis** *(bottom centre)* | Bar chart of gradient norms `‖dW‖` per layer in the 3-hidden-layer model. Early layers have near-zero gradients (`0.000004`) while the output layer has `0.002424` — a 600× gap — illustrating the vanishing gradient problem. |
| **Results Summary Table** *(bottom right)* | Colour-coded comparison of all models with Train Accuracy, Test Accuracy, and Final Loss. Best-performing model (Mini-Batch GD) is highlighted in green. |

---

## 📁 Repository Structure
```text
.
├── .gitignore                         # Ignores large CSV files and Jupyter checkpoints
├── README.md                          # Project overview and instructions
├── requirements.txt                   # Required Python packages
├── covid19_dl_outcome.png             # 5-panel outcome dashboard (accuracy, loss, gradients)
└── practical_covid19_deep_learning.ipynb  # Core Jupyter Notebook — models, training, visualization
```

---

## 💾 Dataset Instructions

To keep the repository lightweight and follow GitHub best practices, the main dataset file (`Covid Data.csv`, **58.4 MB**) is ignored by Git and not committed directly.

1. Obtain your copy of the **COVID-19 Dataset** (containing demographic data, pre-existing conditions, symptoms, and outcomes).
2. Place the dataset directly in this project directory.
3. Ensure it is named exactly **`Covid data.csv`** (or adjust the path inside the notebook).

---

## 🛠️ Setup & Installation

### Prerequisites
Make sure you have **Python 3.8+** installed.

### Step 1: Clone the repository
```bash
git clone <your-github-repo-url>
cd <repo-name>
```

### Step 2: Set up a virtual environment (Recommended)
```bash
python -m venv venv
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On macOS/Linux:
source venv/bin/activate
```

### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Jupyter Notebook
```bash
jupyter notebook
```
Open **`practical_covid19_deep_learning.ipynb`** in the browser and run the cells sequentially to train and evaluate the models.

---

## 📝 Technologies Used
- **Python** (Core Logic)
- **NumPy** (Linear Algebra & Matrix Operations — entire NN built with it)
- **Pandas** (Data Loading, Manipulation & Preprocessing)
- **Scikit-Learn** (Train/Test Split & Feature Standardization)
- **Matplotlib** (Loss curves, accuracy bar charts, gradient analysis)
- **Seaborn** (Plot styling & dark-theme aesthetics)
- **Jupyter Notebook** (Interactive Execution & Experiment Tracking)
