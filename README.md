# 🌱 Agricultural Crop Selection Agent

An intelligent machine learning-based agricultural system that recommends suitable crops based on soil nutrients and environmental conditions.

## 📌 Project Overview

The Agricultural Crop Selection Agent helps farmers identify potentially suitable crops using machine learning.

It analyzes soil nutrients and environmental parameters to recommend the top three crops.

The application also provides weather information, preliminary nutrient comparisons, crop suitability guidance and mandi market price comparisons.

## 🚀 Features

- Crop recommendation using Random Forest.
- Top-three crop predictions.
- Soil nutrient analysis (N, P, K).
- Soil pH analysis.
- Weather information using Open-Meteo API.
- Seven-day weather forecast.
- Season and irrigation-based suitability guidance.
- Crop information.
- Mandi market price retrieval.
- Market price comparison across mandis.
- Interactive Streamlit dashboard.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Requests
- Open-Meteo API
- Mandi Price API

## 📂 Project Structure

```text
Agricultural_Crop_Agent/
│
├── app.py
├── main.py
├── market_price_comparison.py
├── crop_model.pkl
│
├── dataset/
│   └── Crop_recommendation.csv
│
├── README.md
└── .gitignore
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/Agricultural-Crop-Selection-Agent.git
```

Navigate into the project directory:

```bash
cd Agricultural-Crop-Selection-Agent
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install the required libraries:

```bash
pip install streamlit pandas numpy scikit-learn matplotlib seaborn joblib requests
```

## ▶️ Run the Application

```bash
python -m streamlit run app.py
```

## 🤖 Machine Learning Model

The project uses a Random Forest Classifier trained on the Crop Recommendation Dataset.

The model considers:

- Nitrogen
- Phosphorus
- Potassium
- Temperature
- Humidity
- Soil pH
- Rainfall

It produces the top three crop recommendations.

## ⚠️ Disclaimer

Crop recommendations are based on the training dataset and should not be treated as guaranteed agricultural advice.

Market prices depend on the availability of external mandi records and may differ from actual farm-gate prices.

## 🔮 Future Improvements

- Integration of more agricultural datasets.
- Location-specific crop recommendations.
- Improved soil analysis.
- More reliable market price coverage.
- Multilingual farmer interface.

## 👨‍💻 Author

Add your name and GitHub profile here.
