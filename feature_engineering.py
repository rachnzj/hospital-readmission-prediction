import numpy as np

def engineer_features(df):

    df = df.copy()
    
    # Binary healthcare utilisation indicators
    df["doutpatient"] = (df["number_outpatient"] > 0).astype(int)
    df["dinpatient"] = (df["number_inpatient"] > 0).astype(int)
    df["demergency"] = (df["number_emergency"] > 0).astype(int)

    # Log-transformed healthcare utilisation
    df["lgoutpatient"] = np.log1p(df["number_outpatient"])
    df["lginpatient"] = np.log1p(df["number_inpatient"])
    df["lgemergency"] = np.log1p(df["number_emergency"])

    return df