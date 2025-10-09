import pandas as pd
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import streamlit as st

credit_card_df=  pd.read_csv('C:/Users/sidra/OneDrive/Desktop/PKC-2024/Credit_card_fruad_dectection/creditcard.csv')
# credit_card_df= pd.read_csv("Credit_card/creditcard.csv")

legit = credit_card_df[credit_card_df.Class==0]
fraud = credit_card_df[credit_card_df.Class==1]

legit_sample = legit.sample(n=492)
credit_card_df = pd.concat([legit_sample,fraud],axis=0)
#split data into training and testing sets
X = credit_card_df.drop('Class',axis=1)
Y = credit_card_df['Class']

X_train, X_test ,Y_train,Y_test = train_test_split(X,Y ,test_size=0.2,stratify=Y,random_state=2)

model = LogisticRegression()
model.fit(X_train ,Y_train)


#evaluate model performance
train_acc= accuracy_score(model.predict(X_train) ,Y_train)
test_acc= accuracy_score(model.predict(X_test) ,Y_test)


#web app

st.title("Credit Card Fraud Detection Model")
 
input_df = st.text_input("Enter all required feature values separated by commas")
input_df_splited = input_df.split(',')
submit = st.button("Submit")
if submit:    
    features = np.asarray(input_df_splited, dtype=np.float64)
    prediction = model.predict(features.reshape(1, -1))

    if prediction[0] == 0:
        st.write("The transaction is legitimate.")
    else:
        st.write("The transaction is fraudulent.")
    