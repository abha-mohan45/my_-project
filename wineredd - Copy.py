import joblib 
import numpy as np
model=joblib.load("wine.pkl")
fixed_acidity=float(input("Enter fixed acidity: "))
volatile_acidity=float(input("Enter volatile acidity: "))
citricacid=float(input("enter citric acid : "))
residualsugar=float(input("enter the residual sugar: "))
chlorides=float(input("enter chlorides : "))
freesulfurdioxide=float(input("enter free sulphur dioxide : "))
totalsulfurdioxide=float(input("enter the total sulphur dioxide : "))
density=float(input("enter the density : "))
pH=float(input("enter the ph value : "))
sulphates=float(input("enter the sulphates : "))
alcohol=float(input("enter the alcohol percentage : "))

print(model.predict(np.array([[fixed_acidity,volatile_acidity,citricacid,residualsugar,chlorides,freesulfurdioxide,totalsulfurdioxide,density,pH,sulphates,alcohol]])))