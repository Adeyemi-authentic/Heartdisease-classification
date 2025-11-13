import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import (precision_score,accuracy_score,recall_score,f1_score,classification_report,confusion_matrix,roc_auc_score)
import yaml
import json
from sklearn.preprocessing import StandardScaler

with open('params.yaml') as f:
    params=yaml.safe_load(f)

#load test data
test_df=pd.read_csv('data/processed/test.csv')

X_test=test_df.drop(['target'],axis=1)
y_test=test_df['target'].to_numpy()

sc=StandardScaler()
X_test=sc.fit_transform(X_test)

#load model
with open('models/model.pkl','rb') as f :
    model=pickle.load(f)
    
#make predictions

y_pred=model.predict(X_test)
y_pred_proba=model.predict_proba(X_test)[:,1]


#calculate metrics

metrics={
    'accuracy':float(accuracy_score(y_test,y_pred)),
    'recall':float(recall_score(y_test,y_pred,average='macro')),
    'precision': float(precision_score(y_test,y_pred,average='macro')),
    'f1_score': float(f1_score(y_test,y_pred,average='macro')),
    'roc_auc': float(roc_auc_score(y_test,y_pred_proba))
    
}


 # Confusion matrix
cm = confusion_matrix(y_test, y_pred)
metrics['true_negatives'] = int(cm[0, 0])
metrics['false_positives'] = int(cm[0, 1])
metrics['false_negatives'] = int(cm[1, 0])
metrics['true_positives'] = int(cm[1, 1])
 
 # Feature importance
#feature_importance = dict(zip(X_test.columns, model.feature_importances_))
#top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]

 # Save metrics
with open('metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)
    
 # Save detailed report
report = {
    'metrics': metrics,
    #'top_features': [{'feature': f, 'importance': float(i)} for f, i in top_features],
    'classification_report': classification_report(y_test, y_pred, output_dict=True)
 }

with open('reports/evaluation_report.json', 'w') as f:
    json.dump(report, f, indent=2)
    
 # Print summary
print("=" * 50)
print("MODEL EVALUATION RESULTS")
print("=" * 50)
print(f"Accuracy:  {metrics['accuracy']:.4f}")
print(f"Precision: {metrics['precision']:.4f}")
print(f"ROC AUC:   {metrics['roc_auc']:.4f}")
print(f"Recall:    {metrics['recall']:.4f}")
print(f"f1_score:  {metrics['f1_score']:.4f}")
print("\nConfusion Matrix:")
print(f"TN: {metrics['true_negatives']}  FP: {metrics['false_positives']}")
print(f"FN: {metrics['false_negatives']}  TP: {metrics['true_positives']}")
#print("\nTop 5 Important Features:")
#for feature, importance in top_features[:5]:
    #print(f"  {feature}: {importance:.4f}")
