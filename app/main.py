from fastapi import FastAPI
import pandas as pd
from sklearn.linear_model import LinearRegression

app = FastAPI()

@app.get("/")
def root():
    df = pd.DataFrame({"x":[1,2,3], "y":[2,4,6]})
    model = LinearRegression().fit(df[["x"]], df["y"])
    return {"status": "running", "coef": float(model.coef_[0])}