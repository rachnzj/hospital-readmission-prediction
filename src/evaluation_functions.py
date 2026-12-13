''' Python '''
import pandas as pd
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt
import math
from datetime import datetime
import pickle

''' Cross Validation '''
from sklearn.model_selection import cross_val_predict, StratifiedKFold, cross_validate, GridSearchCV

''' Evaluation Metrics '''
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, roc_auc_score, average_precision_score, precision_recall_curve, confusion_matrix




''' 
Generate mean and sd of OOF train and validation scores
'''
def gen_cv_scores(cross_validate_output,
                   model_name,
                   metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'average_precision']
                   ):
    df= pd.DataFrame({
        F'{model_name}_val': {
            (metric, stat): getattr(cross_validate_output[f'test_{metric}'], stat)()
            for metric in metrics
            for stat in ['mean', 'std']
            },
        F'{model_name}_train': {
            (metric, stat): getattr(cross_validate_output[f'train_{metric}'], stat)()
            for metric in metrics
            for stat in ['mean', 'std']
            },
    })

    # name multiindex levels
    df.index.names = ['Metric', 'Statistic']

    # Identify mean rows
    mean_rows = df.index.get_level_values('Statistic') == 'mean'

    # Calculate train-validation gap for mean rows only
    df.loc[mean_rows, f'{model_name}_gap'] = (
        df.loc[mean_rows, f'{model_name}_train'] - df.loc[mean_rows, f'{model_name}_val']
    )
    return df


'''
Parameter plots to assess fits
'''
# Generate parameter plots
def plt_params(results, param_name):
    plt.plot(
        results[param_name],
        results['mean_train_score'],
        marker='o',
        label='Training AP')

    plt.plot(
        results[param_name],
        results['mean_test_score'],
        marker='o',
        label='Validation AP')
    
    plt.xlabel(param_name)
    plt.ylabel('Average Precision')
    plt.legend()
    plt.tight_layout()

'''
Parameter plots for categorical variables
'''
def plt_cat_params(results, param_name):
    temp = results.copy()

    # Convert parameter values to strings for plotting
    results[param_name] = results[param_name].astype(str)

    results.plot(
        x=param_name,
        y=['mean_train_score' ,'mean_test_score'],
        kind='bar',
        rot=0
    )

    plt.xlabel(param_name)
    plt.ylabel('Average Precision')
    plt.legend(['Training AP', 'Validation AP'], loc='upper left', bbox_to_anchor=(1.02, 1))
    

'''
Examine the validation scores for each fold, for different params
'''
def fold_diagnose(results, param_name, n_folds=5):
    fold_cols = [F'split{i}_test_score' for i in np.arange(0,n_folds)]
    fold_scores = results.set_index(param_name)[fold_cols].T
    return fold_scores

'''
New Threshold Optimisation Function
- Looks at all levels of thresholds from predicted probabilities and choose the max
- Returns results that will tell us best threshold and metrics
- Also plots graph showing the precision, recall and F1 score to visualize the trade-off
'''
def optimise_threshold(y_train, oof_proba, plot=True):
    
    # Precision recall curve calculates precision and recall at every unique predicted probability 
    # used as a classification threshold
    precision, recall, thresholds = precision_recall_curve(y_train, oof_proba)

    # Compute F1 score
    f1 = 2*precision*recall / (precision + recall + 1e-10)
    
    # We use [:-1] because precision_recall_curve() returns one additional precision and recall value 
    # that does not correspond to a threshold.
    threshold_results = pd.DataFrame({
        'threshold': thresholds,
        'precision': precision[:-1],
        'recall': recall[:-1],
        'f1': f1[:-1]
    })

    best_threshold = threshold_results.loc[threshold_results['f1'].idxmax()]

    if plot:
        plt.figure(figsize=(10, 5))
        plt.plot(threshold_results['threshold'],
                 threshold_results['precision'], label='Precision')
        
        plt.plot(threshold_results['threshold'],
                 threshold_results['recall'], label='Recall')
        
        plt.plot(threshold_results['threshold'],
                 threshold_results['f1'], label='F1')
         
        plt.axvline(
            best_threshold['threshold'],
            color='black',
            linestyle='--',
            label=f"Optimal Threshold = {best_threshold['threshold']:.3f}"
        )
        
        plt.xlabel('Classification Threshold')
        plt.ylabel('Score')
        plt.legend()
        plt.show()
    
    print('\n')    
    print('Best threshold results!!')
    print(best_threshold)
    return best_threshold

'''
Model Evaluation
'''

def evaluate_model(y_true, y_prob, y_pred, model_name):
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=np.nan),
        "Recall": recall_score(y_true, y_pred, zero_division=np.nan),
        "F1": f1_score(y_true, y_pred, zero_division=np.nan),
        "AP": average_precision_score(y_true, y_prob),
        "ROC AUC": roc_auc_score(y_true, y_prob)
    } 

    cm = pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=[0, 1]),
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"]
    )
    
    print(f"{model_name} - Confusion Matrix")
    print(cm)

    return pd.DataFrame(metrics, index=[model_name])




    
# (OLD) Threshold Optimisation Function
# Parameters:
# y_proba: predicted probabilities from cross_val_predict()
# y_train: actual y_train
# thresholds: default is np.arange(0.05, 0.95, 0.025)
# key_metric: key_metric to assess (default is 'f1')
# '''
# # Obtains pooled out-of-fold validation metrics
# def threshold_optimisation(y_proba, y_train, thresholds=np.arange(0.05,0.95,0.025), key_metric='f1'):
#     threshold_results = []
    
#     for threshold in thresholds:
#         y_pred_threshold = (y_proba >= threshold).astype(int)

#         threshold_results.append({
#             'threshold': threshold,
#             'precision': precision_score(y_train, y_pred_threshold, zero_division = 0),
#             'recall': recall_score(y_train, y_pred_threshold),
#             'f1': f1_score(y_train, y_pred_threshold)})
#     results = pd.DataFrame(threshold_results).sort_values(key_metric, ascending=False).head()

#     return results
