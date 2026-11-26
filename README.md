# 🏠 USA House Price Prediction using Linear Regression

A beginner-friendly machine learning project that predicts US house prices from area and property features using Linear Regression and Ridge Regression, with hyperparameter tuning via GridSearchCV.

## 📌 Problem Statement

Given details about a house and its neighbourhood, predict its selling price.

**Features used**

| Feature | Description |
|---|---|
| `Avg. Area Income` | Average income of residents in the area |
| `Avg. Area House Age` | Average age of houses in the area |
| `Avg. Area Number of Rooms` | Average number of rooms |
| `Avg. Area Number of Bedrooms` | Average number of bedrooms |
| `Area Population` | Population of the area |

**Target:** `Price`

The `Address` column was dropped because it is free text and not useful for a linear model.

## 🔄 Workflow

1. Load the dataset
2. Exploratory Data Analysis (shape, info, describe, null and duplicate checks)
3. Visualisation: price histogram, income vs price scatter plot, pairplot, correlation heatmap, box plot
4. Feature selection and X/y split
5. Train/test split (80/20, `random_state=42`)
6. Train a Linear Regression model
7. Evaluate with MAE, MSE and R²
8. Train a Ridge Regression model and tune `alpha` with GridSearchCV (5-fold CV)
9. Train the final model with the best `alpha`
10. Save the model with `pickle` and predict the price of a new house

## 📊 Results

| Metric | Value |
|---|---|
| R² Score (Linear Regression) | `0.9179971706834289` |
| MAE | `80879.0972348982` |
| MSE | `10089009300.894518` |
| Best Ridge alpha | `1` |
| Final R² (Ridge) | ` 0.91799142202412` |

> Note: this dataset is clean and low-dimensional, so regularisation made little difference compared with plain Linear Regression.

## 🛠️ Tech Stack

- Python
- NumPy, Pandas
- Matplotlib, Seaborn
- Scikit-learn

## 📁 Project Structure

```
house-price-prediction/
├── lr_housing_price_prediction_HW1.ipynb   # main notebook
├── USA_Housing.csv                         # dataset
├── usa_house_price_model.pkl               # saved model
├── requirements.txt
└── README.md
```

## 🚀 How to Run

1. Clone the repository
   ```bash
   git clone https://github.com/<your-username>/house-price-prediction.git
   cd house-price-prediction
   ```
2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```
3. Open the notebook
   ```bash
   jupyter notebook lr_housing_price_prediction_HW1.ipynb
   ```

## 🔮 Predicting on a New House

```python
import pickle
import pandas as pd

with open("usa_house_price_model.pkl", "rb") as f:
    model = pickle.load(f)

new_house = pd.DataFrame({
    'Avg. Area Income': [75000],
    'Avg. Area House Age': [6.0],
    'Avg. Area Number of Rooms': [7.0],
    'Avg. Area Number of Bedrooms': [4.0],
    'Area Population': [36000]
})

print(f"Predicted Price: ${model.predict(new_house)[0]:,.2f}")
```

## 🧠 Key Learnings

- How to run a full ML workflow, from EDA to a saved model
- Why evaluating on unseen test data matters
- How Ridge regularisation and GridSearchCV work
- How to save and reload a trained model

## 🔭 Future Improvements

- Feature scaling with `StandardScaler` and a `Pipeline`
- Try Random Forest and XGBoost and compare
- Residual analysis and feature importance
- Deploy as a Streamlit web app

## 📬 Connect

**Aditya Kumar** — [[LinkedIn](https://www.linkedin.com/in/your-profile)](https://www.linkedin.com/in/aditya-kumar0015/) | [GitHub](https://github.com/your-username)

⭐ If you found this helpful, consider starring the repo!
