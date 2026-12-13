''' Python '''
import pandas as pd
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt
import math
from datetime import datetime
import pickle

''' Pre-processing'''
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

'''
Function to build pipeline
Dynamically identifies categorical and continuous variables with exceptions:

Edit function with additional_cat = [binary variables] where required
'''
def build_pipeline(X_train_features, model, scale=True):

    # Identify categorical columns
    categorical = X_train_features.select_dtypes(include = ['object','category']).columns.tolist()
    additional_cat = ['doutpatient','dinpatient','demergency']

    for col in additional_cat:
        if col in X_train_features.columns and col not in categorical:
            categorical.append(col)
    
    print(F'Categorical columns: {categorical}')

    # Identify the numerical columns
    numerical = []
    for col in X_train_features:
        if col not in categorical:
            numerical.append(col)
            
    print(F'Numerical columns: {numerical}')

    num_preprocessing = Pipeline([('scalar', StandardScaler() if scale else 'passthrough')])
    cat_preprocessing = Pipeline([('one_hot', OneHotEncoder(handle_unknown = 'ignore', drop='first',sparse_output = False))])
    preprocessor = ColumnTransformer([
        ('num', num_preprocessing, numerical),
        ('cat', cat_preprocessing, categorical)]) # default is rest of the columns will be dropped

    return Pipeline([
        ('preprocessor', preprocessor),
        ('clf', model)
    ])