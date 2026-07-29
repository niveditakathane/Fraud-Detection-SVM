import pandas as pd
df=pd.read_excel("DATASET.xlsx")
print(df.head())
print(df.info())
print(df.describe())
print(df.shape)
print(df.isnull().sum())
print(df.columns)
print(df.duplicated().sum())
df=df.dropna()

from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()
categorical_columns =[
    "Transaction _ID","Merchant","Payment_type","Location","Time","International"]


for col in categorical_columns:df[col]=le.fit_transform(df[col])

x=df.drop("Fraud",axis=1)
y=df["Fraud"]
from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()
x_scaled = scaler.fit_transform(x)

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test= train_test_split(x_scaled,y,test_size=0.2,random_state=42)

from sklearn.svm import SVC
model=SVC(kernel='linear')
model.fit(x_train,y_train)
y_pred = model.predict(x_test)
from sklearn.metrics import accuracy_score
print("Accuracy:",accuracy_score(y_test,y_pred))

from sklearn.metrics import confusion_matrix,classification_report
cm=confusion_matrix(y_test,y_pred)
print("confusion matrix:")
print(cm)
print("classification report:")
print(classification_report(y_test,y_pred))

from sklearn.metrics import ConfusionMatrixDisplay 
import matplotlib.pyplot as plt 
ConfusionMatrixDisplay.from_predictions(y_test,y_pred)
plt.show()