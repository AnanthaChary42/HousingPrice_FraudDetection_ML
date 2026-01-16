# Indian Real Estate Price & Fraud Detector

This project is a machine learning application designed to predict real estate prices in India and identify potential fraudulent listings based on various property features.

## 🚀 Features

- **Price Prediction**: Estimates property value using a Multi-Layer Perceptron (MLP) regressor.
- **Fraud Detection**: Identifies suspicious listings using a Random Forest classifier and rule-based logic (e.g., price vs. size outliers).
- **Interactive UI**: A user-friendly web interface built with Streamlit.

## 🛠️ Technologies Used

- **Python**
- **Streamlit** (Web UI)
- **Scikit-learn** (Machine Learning models)
- **Pandas & NumPy** (Data manipulation)
- **Joblib** (Model persistence)

## 📂 Project Structure

- `app.py`: Main Streamlit application file.
- `train_models (1).py`: Script to preprocess data, train models, and save artifacts.
- `model_files/`: Directory containing trained models and preprocessing pipelines (generated after training).
- `india_housing_prices.csv`: Dataset used for training (excluded from repo).

## ⚙️ Installation & Setup

1.  **Clone the repository** (if applicable).

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Train the models**:
    If running for the first time or if `model_files/` is missing, run the training script:
    ```bash
    python "train_models (1).py"
    ```
    This will generate the necessary `.joblib` files in the `model_files` directory.

4.  **Run the Application**:
    Launch the Streamlit dashboard:
    ```bash
    streamlit run app.py
    ```

## 📊 Usage

1.  Open the web app in your browser (usually at `http://localhost:8501`).
2.  Use the sidebar to enter property details (BHK, Size, Location, Amenities, etc.).
3.  Click **"Predict Price & Fraud Risk"**.
4.  View the estimated market value and fraud risk analysis.
