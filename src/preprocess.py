import pandas as pd

def load_and_clean_data(path):
    
    df = pd.read_csv(path)

    
    df = df.drop_duplicates()

   
    df["genres"] = df["genres"].fillna("")

   
    df["features"] = df["genres"]

    return df