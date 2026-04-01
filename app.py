from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    kd = float(request.form["kd"])
    duration = float(request.form["duration"])
    ping = float(request.form["ping"])
    score = float(request.form["score"])
    death = float(request.form["death"])
    toxic = float(request.form["toxic"])

    input_data = np.array([[kd, duration, ping, score, death, toxic]])
    result = model.predict(input_data)[0]

    if result == 1:
        output = "⚠️ Player likely to Rage Quit"
    else:
        output = "✅ Player will Continue"

    return render_template("index.html", prediction_text=output)

if __name__ == "__main__":
    app.run(debug=True)