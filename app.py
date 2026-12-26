from flask import Flask, render_template, request
import cv2
import numpy as np
import base64

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Load AI face detection model
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

@app.route("/", methods=["GET", "POST"])
def home():

    result_image = None
    face_count = None
    error = None

    if request.method == "POST":

        file = request.files.get("photo")

        if not file or file.filename == "":
            error = "Please select an image!"

        else:
            try:
                data = np.frombuffer(
                    file.read(), np.uint8
                )

                image = cv2.imdecode(
                    data, cv2.IMREAD_COLOR
                )

                if image is None:
                    raise ValueError("Invalid image")

                gray = cv2.cvtColor(
                    image, cv2.COLOR_BGR2GRAY
                )

                faces = face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(30, 30)
                )

                face_count = len(faces)

                for x, y, w, h in faces:

                    cv2.rectangle(
                        image,
                        (x, y),
                        (x+w, y+h),
                        (0, 255, 0),
                        3
                    )

                    cv2.putText(
                        image,
                        "Face Detected",
                        (x, max(y-10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                success, buffer = cv2.imencode(
                    ".jpg", image
                )

                if not success:
                    raise ValueError("Image conversion failed")

                result_image = base64.b64encode(
                    buffer
                ).decode("utf-8")

            except Exception:
                error = "Unable to process this image. Try another photo."

    return render_template(
        "index.html",
        result_image=result_image,
        face_count=face_count,
        error=error
    )


if __name__ == "__main__":
    app.run()
