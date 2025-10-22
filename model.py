# read data import
import pandas as pd
import numpy as np

# preprocessing nlp 
from preprocess import preprocess
from sklearn.feature_extraction.text import TfidfVectorizer

# import models 
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.tree import DecisionTreeClassifier

# metrics imports
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, ConfusionMatrixDisplay, mean_squared_error

# read data
data = pd.read_csv('virtual_assisstance.csv')

# readying data
clean_data = data.copy()

complaint=[]

for text in data['utterance']:
  clean_text = preprocess(text)
  complaint.append(clean_text)

clean_data ['utterance'] = complaint

x = clean_data['utterance']
y = clean_data['intent']

# feature extraction
tfidf = TfidfVectorizer(max_features=500)
X_tfidf = tfidf.fit_transform(x).toarray()

# split to train and test set
X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=0.2, random_state=42)
X = map(list, zip(X_train, y_train))

from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

# Define the models
rf = RandomForestClassifier()
mlp = MLPClassifier()

rf.fit(X_train, y_train)
mlp.fit(X_train, y_train)

rf_pred = rf.predict(X_test)
mlp_pred = mlp.predict(X_test)

rf_acc = accuracy_score(y_test, rf_pred)
mlp_acc = accuracy_score(y_test, mlp_pred)

print(f'Random Forest Accuracy: {rf_acc} ')
print(f'Neural Network Accuracy: {mlp_acc} ')

import pickle
pickle.dump(mlp, open('model.pkl', 'wb'))
pickle.dump(tfidf, open("tfidf.pickle", "wb"))


