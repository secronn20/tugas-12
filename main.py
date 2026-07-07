import os

from flask import Flask
from flask import render_template
from flask import request

from werkzeug.utils import secure_filename

from predict import predict_image

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/")
def home():

    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:

        return "Tidak ada file"

    file = request.files["image"]

    if file.filename == "":

        return "File kosong"

    filename = secure_filename(file.filename)

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    file.save(filepath)

    label, confidence = predict_image(filepath)

    return render_template(

        "result.html",

        image=filename,

        label=label,

        confidence=round(confidence * 100, 2)

    )


if __name__ == "__main__":

    app.run(debug=True)