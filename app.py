from flask import Flask, request, render_template, jsonify
import joblib
import pandas as pd
import openpyxl

app = Flask(__name__)

# Load the best KNN model and scaler
model_knn = joblib.load('best_model_knn.joblib')
scaler = joblib.load('scaler.joblib')

# Load the columns used during training
train_column_names = joblib.load('train_column_names.joblib')

@app.route('/')
def home():
    return render_template('index.html')  # HTML form to enter new data

@app.route('/predict', methods=['POST'])
def predict():
    # Get data from the form
    input_data = {
        'Sign Type Broad Category': request.form['Sign Type Broad Category'],
        'Sign Width (in)': request.form['Sign Width (in)'],
        'Sign Height (in)': request.form['Sign Height (in)'],
        'Sign Depth (in)': request.form['Sign Depth (in)'],
        'Sign Area (sq.ft)': request.form['Sign Area (sq.ft)']
    }

    # Convert input data to a pandas DataFrame for prediction
    X_new = pd.DataFrame([input_data])

    # One-hot encode the categorical variable 'Sign Type Broad Category'
    new_data_encoded_rf = pd.get_dummies(X_new, columns=['Sign Type Broad Category'])

    # Ensure the new data has the same columns as the training data
    missing_cols = set(train_column_names) - set(new_data_encoded_rf.columns)
    for col in missing_cols:
        new_data_encoded_rf[col] = 0  # Add missing columns with value 0

    new_data_encoded_rf = new_data_encoded_rf[train_column_names]  # Reorder columns to match training set

    # Apply scaling using the previously fitted scaler
    new_data_scaled_rf = scaler.transform(new_data_encoded_rf)

    # Make prediction using the KNN model
    prediction = model_knn.predict(new_data_scaled_rf)

    # Save the new entry and predicted value to an Excel sheet
    new_data = pd.DataFrame([input_data])
    new_data['Predicted Shipping Cost'] = prediction

    # Load the existing Excel file and append the new data
    try:
        df = pd.read_excel('predictions.xlsx')
        # Wrap new_data in a list so it can be concatenated
        df = pd.concat([df, new_data], ignore_index=True)
    except FileNotFoundError:
        df = new_data  # If file doesn't exist, create a new one

    df.to_excel('predictions.xlsx', index=False)  # Save to Excel

    return jsonify({'prediction': prediction[0]})

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
