from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# DATASET LENGKAP
data = {
    'demam':      [1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1],
    'batuk':      [1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1],
    'sakit_kepala':[1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1],
    'pilek':      [0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1],
    'nyeri_otot': [1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    'mual':       [0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0],
    'diare':      [0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1],
    'ruam':       [1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    'lemas':      [1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1],
    'penyakit': [
        'Flu', 'Common Cold', 'Demam Berdarah', 'Common Cold', 'Tifus',
        'Migrain', 'Flu', 'Demam Berdarah', 'Common Cold', 'Tifus',
        'Campak', 'Diare Akut', 'Malaria', 'Flu', 'Diare Akut',
        'Tipes', 'Demam Berdarah', 'Campak', 'Malaria', 'Flu'
    ]
}

df = pd.DataFrame(data)
X = df.drop('penyakit', axis=1)
y = df['penyakit']
le = LabelEncoder()
y_enc = le.fit_transform(y)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X, y_enc)

# NAVBAR TEMPLATE
navbar = [
    {'name': 'Home', 'url': '/'},
    {'name': 'Prediksi Penyakit', 'url': '/predict'},
    {'name': 'Dataset', 'url': '/dataset'},
    {'name': 'Tentang', 'url': '/about'}
]

@app.route('/')
def home():
    return render_template('home.html', navbar=navbar)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    result, confidence = None, None
    penyakit = None
    if request.method == 'POST':
        input_data = [
            int(request.form.get('demam', 0)),
            int(request.form.get('batuk', 0)),
            int(request.form.get('sakit_kepala', 0)),
            int(request.form.get('pilek', 0)),
            int(request.form.get('nyeri_otot', 0)),
            int(request.form.get('mual', 0)),
            int(request.form.get('diare', 0)),
            int(request.form.get('ruam', 0)),
            int(request.form.get('lemas', 0))
        ]
        arr = np.array(input_data).reshape(1, -1)
        pred_enc = rf.predict(arr)[0]
        penyakit = le.inverse_transform([pred_enc])[0]
        pred_prob = rf.predict_proba(arr)[0]
        confidence = np.max(pred_prob) * 100
        result = penyakit
    return render_template('predict.html', navbar=navbar, result=result, confidence=confidence)

@app.route('/dataset')
def dataset():
    return render_template('dataset.html', navbar=navbar, tables=[df.to_html(classes='table table-striped', index=False)])

@app.route('/about')
def about():
    return render_template('about.html', navbar=navbar)

if __name__ == '__main__':
    app.run(debug=True)