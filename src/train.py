import pandas as pd
import numpy as np
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder,StandardScaler
import pickle

#load params
with open('params.yaml') as f:
    params=yaml.safe_load(f)
    
train_df=pd.read_csv('data/processed/train.csv')

sc=StandardScaler()

X_train=train_df.drop(['target'],axis=1)
y_train=train_df['target'].to_numpy()

X_train=sc.fit_transform(X_train)

#train model
model=RandomForestClassifier(
    criterion=params['train']['criterion'],
    max_depth=params['train']['max_depth'],
    max_features=params['train']['max_features'],
    n_estimators=params['train']['n_estimators'],
    n_jobs=-1,
    random_state=params['train']['random_state'],
    min_samples_split=params['train']['min_samples_split']
    
)

model.fit(X_train,y_train)

#save model
with open('models/model.pkl','wb') as f:
    pickle.dump(model,f)
    
print(f"Model parameters: n_estimators={params['train']['n_estimators']}, max_depth={params['train']['max_depth']},criterion={params['train']['criterion']},max_features={params['train']['max_features']}")
