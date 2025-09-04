🚗 Car Price Prediction using Linear Regression (Quikr Dataset)
📌 Overview

This project applies Linear Regression to predict used car resale prices using the Quikr dataset.
It includes:

A machine learning pipeline with preprocessing, feature engineering, and regression modeling.

An interactive Streamlit app for real-time price prediction.

A dataset of 816 car listings across 7 attributes (company, model, year, fuel type, kms driven, etc.).

The trained model achieved a maximum R² score of 0.899, ensuring high predictive reliability.

✨ Features

🔍 Predict resale price of cars based on details like company, model, year, fuel type, kms driven.

📊 Robust preprocessing: handling missing values, feature scaling, and encoding.

🖥️ User-friendly Streamlit app with dropdowns and input fields.

📂 Dataset preview option and expandable results.

📂 Project Structure
├── app.py                     # Streamlit application
├── LinearRegressionModel.pkl  # Trained regression model
├── Cleaned_Car_data.csv       # Dataset (816 rows, 7 features)
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation

⚙️ Installation & Setup
1️⃣ Clone the repository
git clone https://github.com/<your-username>/car-price-predictor.git
cd car-price-predictor

2️⃣ Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows

3️⃣ Install dependencies
pip install -r requirements.txt

4️⃣ Run the Streamlit app
streamlit run app.py

🎮 Usage

Select Car Company from the dropdown.

Choose the Model, Year, Fuel Type.

Enter the Kilometres Driven.

Click Predict Price → Get instant resale value (₹).

📊 Model Performance

Algorithm: Linear Regression

Dataset size: 816 car listings

Maximum R² Score: 0.899

🚀 Future Improvements

Add support for advanced regression models (Ridge, Lasso, Random Forest).

Include visualizations (price trends per company, year).

Enable batch predictions via CSV upload.
