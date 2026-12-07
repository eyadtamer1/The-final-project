# 🚗 Used Car Price Prediction System – Egypt

A Machine Learning web application that predicts used car prices in the Egyptian market and helps users explore listings, compare vehicles, and make more informed pricing decisions.

The project is built using **Python, Scikit-learn, Pandas, and Streamlit**, and is trained on more than 21,900 used-car listings.

---

## 📌 Project Overview

Used car prices depend on several factors, including manufacturer, model, manufacturing year, mileage, and available features.

This project aims to provide a data-driven solution for estimating used car prices in Egyptian Pounds (EGP).

The application provides three main sections:

1. **Price Estimation:** Enter vehicle details to estimate its fair market price and compare it with the advertised price.
2. **Car Recommendation:** Find suitable cars based on budget, manufacturer, manufacturing year, and mileage.
3. **Market Overview:** Explore the Egyptian used-car market through statistics, visualizations, and brand comparisons.

---

## ✨ Features

- Used car price prediction.
- Comparison between predicted price and advertised price.
- Car recommendations based on user preferences.
- Market statistics and insights.
- Interactive charts and visualizations.
- Analysis of car manufacturers, models, colors, mileage, and features.
- Arabic user interface.
- Interactive web application using Streamlit.

---

## 📊 Dataset

**Dataset Source:**  
[Used Cars for Sale in Egypt – Kaggle](https://www.kaggle.com/datasets/abdelrahmanahmed110/used-cars-for-sale-in-egypt)

Dataset information:

- Original dataset: 33,559 records.
- Cleaned dataset: 21,974 records.
- Target variable: `Price_EGP`.

Main features include:

| Feature | Description |
|---|---|
| Make | Car manufacturer |
| Model | Car model |
| Year | Manufacturing year |
| Mileage_Km | Mileage in kilometers |
| Color | Car color |
| Automatic Transmission | Automatic transmission availability |
| Air Conditioner | Air conditioning availability |
| Power Steering | Power steering availability |
| Remote Control | Remote control availability |
| Price_EGP | Car price in Egyptian Pounds |

---

## ⚙️ Data Preprocessing

The following preprocessing steps were performed:

1. Inspected the dataset and identified missing values.
2. Removed duplicate listings using `Item URL`.
3. Extracted manufacturing year from the listing name.
4. Converted price and mileage columns into numeric values.
5. Removed invalid prices and filtered unrealistic records.
6. Cleaned categorical values such as Make, Model, and Color.
7. Converted binary features from Yes/No into 1/0.
8. Handled missing mileage values using median imputation.
9. Applied `log1p` transformation to mileage and target price.
10. Applied One-Hot Encoding to categorical features.
11. Standardized numerical features.

Preprocessing steps were fitted on the training data to avoid data leakage.

---

## 📈 Exploratory Data Analysis & Visualization

Several visualizations were created to understand the dataset and discover patterns:

- Price Distribution and Log-Transformed Price.
- Manufacturing Year Distribution.
- Mileage Distribution.
- Top 10 Car Manufacturers.
- Median Price by Color.
- Median Price of the Most Common Models.
- Mileage vs. Log Price.
- Price Distribution by Manufacturer.
- Median Price by Manufacturing Year.
- Price Trends for Selected Manufacturers.
- Number of Available Features vs. Median Price.
- Individual Equipment Features vs. Median Price.
- Pearson Correlation Heatmap.
- Random Forest Feature Importance.

These visualizations helped us understand the relationships between vehicle characteristics and prices.

---

## 🤖 Machine Learning Models

We experimented with three regression algorithms:

### 1. Linear Regression
A baseline regression model used to predict car prices after applying a logarithmic transformation to the target variable.

### 2. Ridge Regression
A regularized linear regression model. We used `GridSearchCV` to find the best regularization parameter (`alpha`).

Best Alpha: `0.5`

### 3. Random Forest Regressor
An ensemble learning model that combines multiple decision trees.

We used `GridSearchCV` to tune its hyperparameters and reduce overfitting.

---

## 📊 Model Evaluation & Comparison

The models were evaluated using:

- **R² Score:** Measures how well the model explains price variation.
- **MAE:** Measures the average absolute prediction error.
- **RMSE:** Penalizes larger prediction errors more strongly.

### Model Comparison

| Model | Training R² | Testing R² | Test MAE (EGP) | Test RMSE (EGP) |
|---|---:|---:|---:|---:|
| Linear Regression | 0.8729 | 0.7652 | 155,403.23 | 465,201.73 |
| Ridge Regression | 0.8600 | 0.7596 | 154,951.83 | 470,742.40 |
| Random Forest (Tuned) | 0.9251 | 0.7496 | Not available | Not available |

### Final Model Selection

**Linear Regression** was selected as the model used in the final application.

The model achieved a testing R² score of **0.7652** on the original EGP price scale.

The comparison results are included to show the performance of the different algorithms evaluated during the project.

---

## 🖥️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning and preprocessing |
| Streamlit | Web application development |
| Jupyter Notebook | Data analysis and model experimentation |

---

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd YOUR_PROJECT_FOLDER
```

### 3. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 📁 Project Structure

```text
Used-Car-Price-Prediction/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   └── hatla2ee_scraped_data.csv
│
├── models/
│   └── trained_model_files
│
├── notebooks/
│   └── model_training_and_analysis.ipynb
│
└── images/
    └── application_screenshots/
```

*Note: Adjust the folder structure above to match the actual files in your GitHub repository.*

---

## ⚠️ Disclaimer

The predicted price is an estimated market value based on the available dataset and selected vehicle features.

Actual selling prices may vary depending on vehicle condition, accident history, maintenance records, and market conditions.

---

## 👨‍💻 Project Information

**Project:** Used Car Price Prediction System  
**Program:** Digital Egypt Pioneers Initiative (DEPI)  
**Domain:** Artificial Intelligence & Data Science  
**Project Type:** Machine Learning – Regression

---

## 🙏 Acknowledgment

Special thanks to the Digital Egypt Pioneers Initiative (DEPI) and our instructors for their guidance and support throughout this project.
