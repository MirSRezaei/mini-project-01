import joblib
import json

import numpy as np
import pandas as pd

from sklearn.neighbors import KNeighborsClassifier 
from sklearn.preprocessing import StandardScaler 
from sklearn.model_selection import train_test_split

model = joblib.load(r'D:\Maktab-148\z-Project\WP-frauddetection\models\model.pkl')

df = pd.read_csv(r"D:\Maktab-148\z-Project\features.csv")


dx = df.drop(['id','Class','Zero_transactions','Micro-transactions','Small-transactions','Large-transactions'],axis=1)
dy = df.Class

x_train  , x_test,y_train, y_test  = train_test_split(
    dx,dy,
    test_size=0.2,
    stratify=dy,
    random_state=42)

scaler = joblib.load(r'D:\Maktab-148\z-Project\WP-frauddetection\models\scaler.pkl')
X_test = scaler.transform(x_test)

prediction = model.predict(x_test)

