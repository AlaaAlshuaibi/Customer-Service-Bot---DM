from flask import Flask, request, render_template
import pickle
import numpy as np
from preprocess import preprocess

# setting the application
model = pickle.load(open('model.pkl','rb'))
tfidf = pickle.load(open ("tfidf.pickle" , "rb"))

app = Flask(__name__)

@app.route("/")
def home():
    return render_template('index.html')

@app.route("/complaint", methods=["POST", "GET"])
def predict():
    input_complaint = str(request.form["input_complaint"])
    new_data = preprocess(input_complaint)
    X_new = tfidf.transform(new_data.split()).toarray()
    prediction = model.predict(X_new)

    return render_template('index.html', prediction_text = "Sorry to hear that! your problem is probably " + (str(set(prediction))))
    
# running the flask web application on local host
if __name__ == "__main__":
    app.run(debug=True)
