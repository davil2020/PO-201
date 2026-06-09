"""E0 - Carregamento de dados, pre-processamento e treino da Random Forest.

Reproduz fielmente o pipeline do notebook eda_v2.ipynb.
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

DATA_PATH = "/mnt/c/Users/davil/Downloads/po201_data/train_eda.csv"
DROP_COLS = ["Credit_Score", "Month"]


def carregar_dados(path=DATA_PATH):
    df = pd.read_csv(path)
    # Correcao relacional: Annual_Income >= 12 * Monthly_Inhand_Salary
    mask = df["Annual_Income"] < 12 * df["Monthly_Inhand_Salary"]
    df.loc[mask, "Annual_Income"] = 12 * df.loc[mask, "Monthly_Inhand_Salary"]
    return df


def split_temporal(df):
    train = df[df["Month"].isin([1, 2, 3, 4, 5])]
    test = df[df["Month"].isin([6, 7])]
    val = df[df["Month"] == 8]
    X_train = train.drop(columns=DROP_COLS); y_train = train["Credit_Score"]
    X_test = test.drop(columns=DROP_COLS); y_test = test["Credit_Score"]
    X_val = val.drop(columns=DROP_COLS); y_val = val["Credit_Score"]
    return X_train, y_train, X_test, y_test, X_val, y_val


def treinar_rf(X_train, y_train, n_estimators=50, max_depth=4, random_state=42):
    rf = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=random_state
    )
    rf.fit(X_train, y_train)
    return rf


# ---- Configuracao das regras de negocio (copiada do notebook) ----
COLUNAS_IMUTAVEIS = [
    "Age", "Credit_History_Age", "Num_of_Delayed_Payment", "Delay_from_due_date",
    "Interest_Rate",
    "Occupation_Architect", "Occupation_Developer", "Occupation_Doctor",
    "Occupation_Engineer", "Occupation_Entrepreneur", "Occupation_Journalist",
    "Occupation_Lawyer", "Occupation_Manager", "Occupation_Mechanic",
    "Occupation_Media_Manager", "Occupation_Musician", "Occupation_Scientist",
    "Occupation_Teacher", "Occupation_Writer", "Occupation_other",
]

TRAVAS_DIRECIONALIDADE = {
    "Annual_Income": {"lb": 0, "ub": None},
    "Monthly_Inhand_Salary": {"lb": 0, "ub": None},
    "Outstanding_Debt": {"lb": None, "ub": 0},
    "Credit_Utilization_Ratio": {"lb": None, "ub": 0},
    "Amount_invested_monthly": {"lb": 0, "ub": None},
    "Monthly_Balance": {"lb": 0, "ub": None},
    "Credit_Mix": {"lb": 0, "ub": None},
    "Num_Credit_Inquiries": {"lb": None, "ub": 0},
    "Payment_of_Min_Amount": {"lb": 0, "ub": None},
    "Num_of_Loan": {"lb": None, "ub": 0},
    "Total_EMI_per_month": {"lb": None, "ub": 0},
    "Changed_Credit_Limit": {"lb": 0, "ub": None},
}

COLUNAS_INTEIRAS = [
    "Num_Bank_Accounts", "Num_Credit_Card", "Num_of_Loan", "Credit_Mix",
    "Payment_of_Min_Amount", "Payment_Behaviour",
    "Credit-Builder Loan", "Personal Loan", "Student Loan",
    "Debt Consolidation Loan", "Payday Loan", "Mortgage Loan",
    "Auto Loan", "Home Equity Loan",
]

FATOR_RENDA = 12


def pesos_custo(X_train):
    stds = X_train.std().replace(0, 1)
    return 1.0 / stds
