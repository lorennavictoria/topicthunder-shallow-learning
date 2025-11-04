from typing import Dict
from sklearn.metrics import recall_score, accuracy_score, f1_score

def macro_recall(y_true, y_pred): 
    return recall_score(y_true, y_pred, average='macro', zero_division=0)

def compute_all_metrics(y_true, y_pred) -> Dict[str,float]:
    return {
        'macro_recall': macro_recall(y_true,y_pred),
        'accuracy': accuracy_score(y_true,y_pred),
        'f1_pn': f1_score(y_true,y_pred, average='macro', zero_division=0)
        }
