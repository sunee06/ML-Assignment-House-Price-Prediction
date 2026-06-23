# House Price Prediction - Machine Learning GUI Project

A beginner-friendly real-world Machine Learning project built with Python and Tkinter. The application predicts estimated house prices using user input such as area, bedrooms, bathrooms, house age, distance from city center, and location.

## Project Type

- Domain: Real Estate / Housing
- ML Category: Supervised Learning
- Task: Regression
- Algorithm: Random Forest Regressor
- GUI Framework: Tkinter

## Folder Structure

```text
house_price_ml_gui_project/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── house_prices.csv
│
├── models/
│   └── house_price_model.joblib   # created after training
│
├── outputs/
│   ├── actual_vs_predicted.png     # created after training
│   └── area_vs_price.png           # created after training
│
├── utils/
│   ├── __init__.py
│   └── model_utils.py
│
└── docs/
    ├── House_Price_ML_GUI_Project_Report.docx
    └── House_Price_ML_GUI_Project_Report.pdf
```

## Features

- Real-world house price prediction idea
- Clean Tkinter GUI
- Input fields for house details
- ML model training and testing
- Price prediction output
- Dataset summary
- Visualization charts inside GUI
- Error handling for invalid inputs
- GitHub-ready project structure

## Dataset

The included dataset is `data/house_prices.csv`. It contains sample housing records with these columns:

- `area_sqft`
- `bedrooms`
- `bathrooms`
- `house_age_years`
- `distance_to_city_km`
- `location`
- `price_lacs`

The target column is `price_lacs`, which represents house price in Pakistani Rupees lacs.

## How to Run

### Step 1: Install Python

Install Python 3.10 or later.

### Step 2: Open Terminal in Project Folder

```bash
cd house_price_ml_gui_project
```

### Step 3: Install Requirements

```bash
pip install -r requirements.txt
```

### Step 4: Run the GUI Application

```bash
python app.py
```

### Step 5: Use the Application

1. Click **Train Model**.
2. Enter house details.
3. Click **Predict Price**.
4. View predicted house price and graph.

## Machine Learning Workflow

1. Load CSV dataset.
2. Select input features and target variable.
3. Split dataset into training and testing data.
4. Preprocess numeric and categorical values.
5. Train Random Forest Regressor.
6. Evaluate using MAE, RMSE, and R2 Score.
7. Save trained model.
8. Use model in GUI for prediction.

## GitHub Upload Instructions

### 1. Create a New Repository

Go to GitHub and create a new repository named:

```text
house-price-ml-gui-project
```

### 2. Initialize Git in the Project Folder

```bash
git init
```

### 3. Add Files

```bash
git add .
```

### 4. Commit Files

```bash
git commit -m "Initial commit - House Price ML GUI Project"
```

### 5. Connect Remote Repository

```bash
git remote add origin https://github.com/YOUR_USERNAME/house-price-ml-gui-project.git
```

### 6. Push to GitHub

```bash
git branch -M main
git push -u origin main
```

## Placeholder Repository Link

```text
https://github.com/YOUR_USERNAME/house-price-ml-gui-project
```

## Viva Explanation

This project predicts house prices using supervised machine learning. The model learns from previous house records and then predicts the estimated price for a new house based on user input. Random Forest Regressor is used because it handles non-linear relationships and usually gives better results than a simple linear model for real-world data.
