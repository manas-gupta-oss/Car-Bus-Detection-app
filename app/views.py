from app import app
import numpy as np
import cv2
from PIL import Image
import string
import random
import os
from flask import render_template, request

# ---------------- CONFIG ----------------
app.config["INITIAL_UPLOADS"] = "app/static/uploads"

car_cascade_src = "app/static/cascade/cars.xml"
bus_cascade_src = "app/static/cascade/Bus_front.xml"

# ---------------- ROUTE ----------------
@app.route("/", methods=["GET", "POST"])
def index():

    # ---------- GET REQUEST ----------
    if request.method == "GET":
        full_filename = "images/white_bg.jpg"
        return render_template("index.html", full_filename=full_filename)

    # ---------- POST REQUEST ----------
    if request.method == "POST":

        # get uploaded image
        image_upload = request.files.get("upload_image")
        if image_upload is None or image_upload.filename == "":
            return render_template(
                "index.html",
                full_filename="images/white_bg.jpg",
                pred="No image selected"
            )

        # generate unique filename
        letters = string.ascii_lowercase
        name = "".join(random.choice(letters) for _ in range(10)) + ".png"
        save_path = os.path.join(app.config["INITIAL_UPLOADS"], name)

        # open & preprocess image
        image = Image.open(image_upload).convert("RGB")
        image = image.resize((450, 250))
        image_arr = np.array(image)

        grey = cv2.cvtColor(image_arr, cv2.COLOR_RGB2GRAY)

        # load cascades
        car_cascade = cv2.CascadeClassifier(car_cascade_src)
        bus_cascade = cv2.CascadeClassifier(bus_cascade_src)

        cars = car_cascade.detectMultiScale(grey, 1.1, 3)
        buses = bus_cascade.detectMultiScale(grey, 1.1, 3)

        car_count = 0
        bus_count = 0

        # draw bus boxes
        for (x, y, w, h) in buses:
            cv2.rectangle(image_arr, (x, y), (x + w, y + h), (0, 255, 0), 2)
            bus_count += 1

        # draw car boxes only if no bus detected
        if bus_count == 0:
            for (x, y, w, h) in cars:
                cv2.rectangle(image_arr, (x, y), (x + w, y + h), (255, 0, 0), 2)
                car_count += 1

        # save output image
        img = Image.fromarray(image_arr)
        img.save(save_path)

        # path for HTML
        full_filename = "uploads/" + name
        result = f"{car_count} cars and {bus_count} buses found"

        return render_template(
            "index.html",
            full_filename=full_filename,
            pred=result
        )


# ---------------- MAIN ----------------
if __name__ == "__main__":
    app.run(debug=True)



        






