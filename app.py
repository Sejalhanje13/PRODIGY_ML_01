from flask import Flask, render_template, request, redirect, url_for, Response
import pickle
import numpy as np
import csv
import io

app = Flask(__name__)

model = pickle.load(open('model/model.pkl', 'rb'))

history = []

@app.route('/')
def home():
    return render_template('index.html', history=history)

@app.route('/predict', methods=['POST'])
def predict():

    area = float(request.form['area'])
    bedrooms = int(request.form['bedrooms'])
    bathrooms = int(request.form['bathrooms'])
    age = int(request.form['age'])

    bath_per_bed = bathrooms / (bedrooms + 1)

    features = np.array([[area, bedrooms, bathrooms, age, bath_per_bed]])

    prediction = model.predict(features)
    price = int(prediction[0])

    history.append({
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age": age,
        "price": price
    })

    return render_template(
        'index.html',
        prediction_text=f"Predicted Price: ₹{price}",
        history=history
    )

@app.route('/clear')
def clear_history():
    history.clear()
    return redirect(url_for('home'))

@app.route('/download')
def download_csv():

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow(['Area','Bedrooms','Bathrooms','Age','Price'])

    for row in history:
        writer.writerow([
            row['area'],
            row['bedrooms'],
            row['bathrooms'],
            row['age'],
            row['price']
        ])

    output.seek(0)

    return Response(
        output,
        mimetype="text/csv",
        headers={"Content-Disposition":"attachment;filename=prediction_history.csv"}
    )

if __name__ == "__main__":
    app.run(debug=True)