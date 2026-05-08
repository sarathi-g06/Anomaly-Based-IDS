<div align="center">
  <h1>🛡️ Anomaly-Based Intrusion Detection System</h1>
  <p><strong>A Hybrid Deep Learning Approach using 1D-CNN and BiLSTM</strong></p>
  
  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python Version">
    <img src="https://img.shields.io/badge/TensorFlow-2.13.0-orange.svg" alt="TensorFlow">
    <img src="https://img.shields.io/badge/Streamlit-1.28.0-red.svg" alt="Streamlit">
    <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
  </p>
</div>

## 📖 Overview

This project implements an **Anomaly-Based Intrusion Detection System (IDS)** designed to analyze network traffic and identify malicious activities in real-time. By leveraging a **Hybrid 1D-CNN and BiLSTM** deep learning architecture, the system is capable of effectively capturing both spatial features and temporal patterns from network data.

The user interface is built using **Streamlit**, providing a clean, interactive dashboard to upload network traffic data, analyze anomalies, and visualize the results.

---

## ✨ Key Features

- **Hybrid Model Architecture**: Combines 1D-Convolutional Neural Networks (1D-CNN) for spatial feature extraction and Bidirectional Long Short-Term Memory (BiLSTM) for sequence learning.
- **Real-Time Detection**: Analyzes CSV network traffic payloads within milliseconds.
- **Interactive Dashboard**: A comprehensive Streamlit interface offering a Home dashboard, System Diagnostics, File Upload/Detection page, and Performance Analytics.
- **Threat Categorization**: Identifies normal traffic alongside 9 distinct attack vectors with confidence scoring and severity mapping.
- **Exportable Results**: Download the detailed detection analysis in CSV format directly from the app.

---

## 🎯 Supported Threat Detections

The system detects the following network traffic classifications:

| Status/Severity | Category | Description |
| :--- | :--- | :--- |
| 🟢 **Normal** | `Normal` | Legitimate network traffic with no malicious activity. |
| 🟡 **Medium** | `Analysis` | Port scanning or network reconnaissance. |
| 🟡 **Medium** | `Fuzzers` | Automated tools testing for vulnerabilities through random inputs. |
| 🟡 **Medium** | `Generic` | Generic attack pattern not fitting other categories. |
| 🟡 **Medium** | `Reconnaissance`| Information gathering phase of an attack. |
| 🟠 **High** | `DoS` | Denial of Service attack attempting to overwhelm system resources. |
| 🟠 **High** | `Exploits` | Attempts to leverage known vulnerabilities in the system. |
| 🔴 **Critical** | `Backdoor` | Unauthorized access point created for future exploitation. |
| 🔴 **Critical** | `Shellcode` | Malicious code injection attempting system compromise. |
| 🔴 **Critical** | `Worms` | Self-replicating malware spreading across the network. |

---

## 🛠️ Project Structure

```text
📁 Project-IDS
├── 📄 app.py                           # Main Streamlit web application
├── 📄 IDS_Model_Training.ipynb         # Jupyter Notebook with the data prep & training pipeline
├── 📄 requirements.txt                 # Python package dependencies
├── 📄 scaler.pkl                       # Scaler for normalizing incoming data
├── 📄 feature_names.json               # Ordered list of features required by the model
├── 📄 label_mapping.json               # Mapping of integer predictions to attack classes
├── 📄 model_config.json                # Summary of the model configuration
├── 📄 best_ids_model_rebuilt.keras     # Lightweight, optimized Keras model for inference
└── 📄 sample_test_data.csv             # Small sample dataset to test the application
```

*(Note: Large datasets like the 200MB+ preprocessed training set and heavy intermediary model checkpoints are excluded from this repository.)*

---

## 🚀 Getting Started

Follow these steps to set up the IDS on your local machine.

### 1. Prerequisites
Ensure you have Python 3.10+ installed on your system. It is highly recommended to use a virtual environment.

### 2. Installation

Clone this repository and navigate into the project directory:
```bash
git clone https://github.com/yourusername/Anomaly-Based-IDS.git
cd Anomaly-Based-IDS/Project-IDS
```

Install the required Python dependencies:
```bash
pip install -r requirements.txt
```

### 3. Running the Application

Launch the Streamlit dashboard:
```bash
streamlit run app.py
```

The application will open in your default web browser (typically at `http://localhost:8501`).

---

## 🧪 Usage Guide

1. **System Check**: Navigate to the `🔍 System Check` page from the sidebar to ensure the model and scaler files load successfully into memory.
2. **Detection Phase**: Go to `📤 Upload & Detect`.
   - **Option A**: Upload your own network traffic CSV file. Ensure it contains the features expected by the model.
   - **Option B**: Check the **"Use Sample Data"** box to generate synthetic/sample data to test the pipeline.
3. **Analyze**: Click the **"Analyze Traffic"** button. The system will preprocess the data, reshape it for the 1D-CNN, and generate predictions.
4. **View Results**: Explore the metrics, severity distributions (Pie charts), and detailed DataFrames. Critical threats will trigger visual alerts.

---

## 🧠 Model Details

The architecture takes advantage of a hybrid deep learning approach:
- **1D-CNN Layers**: Automatically extracts high-level spatial features from the raw 1D network flow data arrays.
- **BiLSTM Layers**: Processes the CNN feature maps forward and backward to catch temporal dependencies and sequence behaviors standard in network flow over time.
- **Dense Layers**: Fully connected layers concluding in a Softmax activation for multi-class classification.

*Training process, SMOTE oversampling for class imbalance, and evaluation metrics can be found inside the `IDS_Model_Training.ipynb` notebook.*

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!
Feel free to check [issues page](https://github.com/yourusername/Anomaly-Based-IDS/issues).

## 📝 License

This project is [MIT](https://choosealicense.com/licenses/mit/) licensed.
