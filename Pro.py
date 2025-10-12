from flask import Flask,render_template,jsonify,request
import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

Pro = Flask(__name__)

poly = pickle.load(open('poly.pkl','rb'))
stand = pickle.load(open('std.pkl','rb'))
lr = pickle.load(open('lr.pkl','rb'))


@Pro.route('/')
def hello():
    return render_template('wel.html')

@Pro.route('/predict',methods = ['GET','POST'])
def predict():
    if request.method=='POST':
        w = int(request.form.get('Weight'))
        new = poly.transform([[w]])
        res = stand.transform(new)
        res1 = lr.predict(res)

        return render_template('pr.html',res = res1[0])
    else:
        return render_template('pr.html')


if __name__ == '__main__':
    Pro.run(debug=True)

