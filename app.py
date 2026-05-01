from flask import Flask, render_template, request, session, redirect, url_for, flash
import pickle
import pandas as pd

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'  # Change this to a random secret key

# Load model
model = pickle.load(open("model.pkl", "rb"))

# Load dataset (for columns reference)
data = pd.read_csv("dataset.csv")
data = pd.get_dummies(data)

model_columns = data.drop("Yield_tons_per_hectare", axis=1).columns

# Simple user storage (in production, use a database)
users = {}


@app.route("/")
def home():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template("index.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        if username in users and users[username] == password:
            session['username'] = username
            return redirect(url_for('home'))
        else:
            flash("Invalid username or password")
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        if username in users:
            flash("Username already exists")
        else:
            users[username] = password
            flash("Registration successful! Please login.")
            return redirect(url_for('login'))
    return render_template("register.html")


@app.route("/logout")
def logout():
    session.pop('username', None)
    return redirect(url_for('login'))


@app.route("/predict", methods=["POST"])
def predict():
    if 'username' not in session:
        return redirect(url_for('login'))

    # Get input values
    region = request.form["region"]
    soil = request.form["soil"]
    crop = request.form["crop"]
    rainfall = float(request.form["rainfall"])
    temperature = float(request.form["temperature"])
    weather = request.form["weather"]
    fertilizer = request.form.get("fertilizer") == "True"  # Checkbox handling
    irrigation = request.form.get("irrigation") == "True"  # Checkbox handling
    days = int(request.form["days"])

    # Create input dataframe with correct column names matching the dataset
    input_data = pd.DataFrame([[
        region, soil, crop, rainfall, temperature,
        fertilizer, irrigation, weather, days
    ]], columns=[
        "Region", "Soil_Type", "Crop", "Rainfall_mm", "Temperature_Celsius",
        "Fertilizer_Used", "Irrigation_Used", "Weather_Condition", "Days_to_Harvest"
    ])

    # Convert to dummy format (match training)
    input_data = pd.get_dummies(input_data)

    # Add missing columns and fill with 0
    input_data = input_data.reindex(columns=model_columns, fill_value=0)

    # Predict
    prediction = model.predict(input_data)[0]

    return render_template("index.html", prediction=round(prediction, 2))


if __name__ == "__main__":
    app.run(debug=True)