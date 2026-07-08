# Employee Attrition Prediction Using Machine Learning

This is a clean, beginner-friendly Streamlit web application designed for a college project (B.Tech Information Technology). The application predicts whether an employee is likely to leave a company (Attrition: Yes or No) based on five core features using a **Random Forest Classifier**.

---

## 📂 Project Structure

```
Employee_Attrition_Prediction/
│
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv   # IBM HR Analytics Dataset
│
├── models/
│   ├── model.pkl                               # Trained Random Forest model
│   ├── label_encoders.pkl                      # Fitted Label Encoders
│   └── feature_columns.pkl                     # List of feature column names
│
├── app.py                                      # Streamlit application UI
├── train.py                                    # Machine learning training script
├── utils.py                                    # Helper functions for predictions
├── requirements.txt                            # Project dependencies
├── README.md                                   # Project documentation
└── .gitignore                                  # Git ignore specifications
```

---

## 📊 Dataset & Features

The project uses the publicly available **IBM HR Analytics Employee Attrition & Performance Dataset** (`WA_Fn-UseC_-HR-Employee-Attrition.csv`). 

To keep the application highly relevant and easy to demonstrate, the model is trained exclusively on the following **five input features**:
1. **Age**: Age of the employee (Numerical).
2. **Monthly Income**: Monthly gross salary in USD (Numerical).
3. **Job Satisfaction**: Employee's satisfaction level from 1 (Low) to 4 (Very High) (Numerical/Ordinal).
4. **OverTime**: Whether the employee works overtime ('Yes' or 'No') (Categorical).
5. **Years At Company**: Years spent by the employee at the company (Numerical).

*Target Column:* **Attrition** (Yes = Likely to leave, No = Likely to stay)

---

## 🛠️ Local Installation Guide

Follow these steps to run the project on your local computer:

### 1. Prerequisites
Ensure you have Python 3.8+ installed on your computer. You can verify this by running:
```bash
python --version
```

### 2. Set Up a Virtual Environment (Recommended)
Open your terminal/command prompt, navigate to the project directory, and run:
```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate
```

### 3. Install Dependencies
Install all required libraries using the `requirements.txt` file:
```bash
pip install -r requirements.txt
```

---

## 🏋️ How to Train the Model

Before running the web app, you must train the machine learning model.

Run the training script in your terminal:
```bash
python train.py
```

### What this script does:
1. Creates the `models/` directory automatically if it is missing.
2. Loads the IBM HR dataset.
3. Filters the dataset to only include the 5 required features and the target.
4. Encodes categorical variables (`OverTime` and `Attrition`) using `LabelEncoder`.
5. Splits the data into **80% training** and **20% testing** subsets.
6. Trains a **Random Forest Classifier**.
7. Prints the final training and test accuracy scores in the terminal.
8. Saves the trained model (`model.pkl`),encoders (`label_encoders.pkl`), and column lists (`feature_columns.pkl`) to the `models/` folder.

---

## 🚀 How to Run the Streamlit Application

After training the model, start the interactive web application:

```bash
streamlit run app.py
```

This will automatically launch the web interface in your default browser. If it doesn't open automatically, navigate to the URL printed in the terminal (usually `http://localhost:8501`).

---

## ☁️ Streamlit Cloud Deployment Steps

You can easily deploy this application for free on **Streamlit Community Cloud** to share it with your professors or peers:

1. **Upload your code to GitHub**:
   - Create a new public repository on GitHub.
   - Commit all files (including `app.py`, `train.py`, `utils.py`, `requirements.txt`, `README.md`, `.gitignore`, and the `data/` folder).
   - *Note:* Do not upload the `.pkl` files (they are ignored by `.gitignore`). The model can run using pre-trained files if you choose to push them, or you can run `train.py` locally before pushing, but since `.gitignore` ignores `models/*.pkl`, it's best to follow standard deployment practice where Streamlit loads pre-trained models. If you want Streamlit Cloud to have the model, you can either:
     - Remove `models/*.pkl` from `.gitignore` temporarily to commit the models.
     - Or add a command in your app to train the model automatically on startup if models are missing (our `app.py` check handles this gracefully, but if you want to deploy, simply commit the models to GitHub by removing `models/*.pkl` from `.gitignore` or run a git command, or let the app train on the fly. Actually, let's keep `models/*.pkl` ignored by default as requested by the prompt, and if needed, you can push them).
2. **Sign up/Login to Streamlit Cloud**:
   - Visit [share.streamlit.io](https://share.streamlit.io/) and log in using your GitHub account.
3. **Deploy the App**:
   - Click the **"New app"** button.
   - Select your repository, branch (usually `main` or `master`), and set the main file path to `app.py`.
   - Click **"Deploy!"**.
4. **Access your App**:
   - Streamlit will install the dependencies from `requirements.txt`, run the app container, and provide you with a public shareable URL.
