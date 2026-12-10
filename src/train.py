import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler 

from sklearn.neighbors import KNeighborsClassifier 

df = pd.read_csv(r"D:\Maktab-148\z-Project\features.csv")


dx = df.drop(['id','Class'],axis=1)
dy = df.Class

x_train  , x_test,y_train, y_test  = train_test_split(
    dx,dy,
    test_size=0.2,
    stratify=dy,
    random_state=42)

scaler = StandardScaler()

X_train = scaler.fit_transform(x_train)
X_test = scaler.transform(x_test)

scalerpath = r'D:\Maktab-148\z-Project\WP-frauddetection\models\scaler.pkl'
joblib.dump(scaler, scalerpath)




model =  KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)

modelname = r'D:\Maktab-148\z-Project\WP-frauddetection\models\model.pkl'
joblib.dump(model, modelname)


