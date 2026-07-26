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
| Three Hidden-Layer (Deep) | Batch Gradient Descent | 0.5498 | 44.63% | 44.65% |
| **Single Hidden-Layer (Best)** | **Mini-Batch Gradient Descent** | **0.1234** | **94.46%** | **94.34%** |

### Key Takeaways:
- **Optimization Impact:** Switching to Mini-Batch Gradient Descent significantly accelerated model learning, driving the Binary Cross-Entropy loss down from `0.5495` to `0.1234` and improving test accuracy to **94.34%**.
- **Model Generalization:** The minimal difference (~0.12%) between training and test accuracy indicates that the model generalizes robustly and does not suffer from overfitting.
- **Network Depth:** Increasing the network depth (3 hidden layers) did not improve performance for this feature space, highlighting the effectiveness of a well-optimized, simpler architecture.

---

## 📁 Repository Structure
```text
.
├── .gitignore                   # Ignores large CSV files and Jupyter check-points
├── README.md                    # Project overview and instructions
├── requirements.txt             # Required python packages
└── practical_covid19_deep_learning.ipynb  # Core Jupyter Notebook containing the code and experiments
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
- **NumPy** (Linear Algebra & Matrix Operations)
- **Pandas** (Data Manipulation & Preprocessing)
- **Scikit-Learn** (Data Splitting & Standardization)
- **Jupyter Notebook** (Interactive Execution)
