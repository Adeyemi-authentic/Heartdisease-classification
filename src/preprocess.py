import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import yaml


#load the params
with open('params.yaml') as f:
    params=yaml.safe_load(f)
    
#load the data
df=pd.read_csv('data/raw/heart.csv')

df=df.dropna()
df=df.drop_duplicates()

#split dataset
train_df,test_df=train_test_split(df,
    test_size=params['preprocess']['test_size'],
    random_state=params['preprocess']['random_state']
)


#save traindf and testdf

train_df.to_csv('data/processed/train.csv',index=False)
test_df.to_csv('data/processed/test.csv',index=False)

