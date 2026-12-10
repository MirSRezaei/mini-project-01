import pandas as pd
import numpy as np
import json

from sklearn.model_selection import train_test_split

from sklearn.feature_selection import mutual_info_classif
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv(r"D:\Maktab-148\z-Project\WP-frauddetection\data\creditcard.csv")

df_reset = df.reset_index()

df2 = df.drop_duplicates()
df2.index.name = 'id'
df2 = df2.reset_index()

## new columns based on amount of transaction
ze_1_mask = ( df2['Amount'] > 0) & (1.00 >= df2['Amount'] )
one_50_mask = ( df2['Amount'] > 1.00) & (50 >= df2['Amount'] )

df2['Zero_transactions'] = np.where(df2['Amount'] ==0, 1, 0)
df2['Micro-transactions'] = np.where(ze_1_mask , 1, 0)
df2['Small-transactions'] = np.where(one_50_mask, 1, 0)
df2['Large-transactions'] = np.where(df2['Amount'] >50, 1, 0)

# df2.to_csv(r'D:\Maktab-148\z-Project\fraud_detection_results.csv', index=False)

######### losing ids
x_amount = df2.iloc[:,1:31]
x_encode = pd.concat((df2.iloc[:,1:31],df2.iloc[:,32:]),axis = 1)

######### descrete mask for added columns
dfx , dfy = x_encode , df2.Class

descrete_feat_mask = []
for col in dfx.columns : 
    if col  in dfx.iloc[:,:-4].columns:
        # print(False)
        descrete_feat_mask.append(False)
    else:
        descrete_feat_mask.append(True)
        # print(True)

#############  selecting features
######### elbow method

X = dfx
y = df2['Class']


classif = mutual_info_classif(X,y,random_state=42,discrete_features=descrete_feat_mask)
mi_series = pd.Series(classif, index=X.columns).sort_values(ascending=False)

top_features = mi_series.head(11).index.tolist()

X_selected = X[top_features]

######### corr

corrs =  df.corr().Class
corrs = corrs.sort_values()

######### dec-tree

x_train  , x_test,y_train, y_test  = train_test_split(
    X,y,
    test_size=0.2,
    stratify=y,
    random_state=42)

dec_tree = DecisionTreeClassifier(random_state=42,max_depth=15)
dec_tree.fit(x_train,y_train)

dt_importances = pd.Series(dec_tree.feature_importances_, index=x_train.columns)
dt_importances = dt_importances.sort_values(ascending=False)

######### random forest

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(x_train, y_train)

rf_importances = pd.Series(rf.feature_importances_, index=x_train.columns).sort_values(ascending=False)

rf_feats = rf_importances.head(12).index

######### df based on features :

df_features = pd.concat((df['id'],df[rf_importances.head(12).index],df2['Class']),axis = 1)

# df_features.to_csv(r"D:\Maktab-148\z-Project\features.csv", index=False)

### to json : 
