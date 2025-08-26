from flask import Flask, request, render_template, jsonify
import joblib, pandas as pd, openpyxl, os

app = Flask(__name__)

model_knn = None
scaler = None
train_column_names = None

def load_models():
    global model_knn, scaler, train_column_names
    if model_knn is None:
        model_knn = joblib.load('best_model_knn.joblib')
        scaler = joblib.load('scaler.joblib')
        train_column_names = joblib.load('train_column_names.joblib')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    load_models()  # load models on first request
    
    input_data = {
        'Sign Type Broad Category': request.form['Sign Type Broad Category'],
        'Sign Width (in)': request.form['Sign Width (in)'],
        'Sign Height (in)': request.form['Sign Height (in)'],
        'Sign Depth (in)': request.form['Sign Depth (in)'],
        'Sign Area (sq.ft)': request.form['Sign Area (sq.ft)']
    }

    X_new = pd.DataFrame([input_data])
    new_data_encoded_rf = pd.get_dummies(X_new, columns=['Sign Type Broad Category'])

    missing_cols = set(train_column_names) - set(new_data_encoded_rf.columns)
    for col in missing_cols:
        new_data_encoded_rf[col] = 0
    new_data_encoded_rf = new_data_encoded_rf[train_column_names]

    new_data_scaled_rf = scaler.transform(new_data_encoded_rf)
    prediction = model_knn.predict(new_data_scaled_rf)
    
    # Round prediction to 2 decimal places
    rounded_prediction = round(float(prediction[0]), 2)

    new_data = pd.DataFrame([input_data])
    new_data['Predicted Shipping Cost'] = rounded_prediction
    try:
        df = pd.read_excel('predictions.xlsx')
        df = pd.concat([df, new_data], ignore_index=True)
    except FileNotFoundError:
        df = new_data
    df.to_excel('predictions.xlsx', index=False)

    return jsonify({'prediction': rounded_prediction})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
