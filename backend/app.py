from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np
import cv2

app = Flask(__name__)

# Load model
model = tf.keras.models.load_model("model.h5")

# Class names (same order as training)
CLASS_NAMES = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy"
]

# Simple advisory for every class
ADVICE = {
    "Pepper__bell___Bacterial_spot": "Use certified seeds and apply copper based spray.",
    "Pepper__bell___healthy": "Crop is healthy. Maintain proper irrigation.",

    "Potato___Early_blight": "Remove infected leaves and apply fungicide.",
    "Potato___Late_blight": "Remove infected plants and apply systemic fungicide.",
    "Potato___healthy": "Crop is healthy.",

    "Tomato_Bacterial_spot": "Avoid overhead watering and use copper fungicide.",
    "Tomato_Early_blight": "Remove affected leaves and apply fungicide.",
    "Tomato_Late_blight": "Immediately remove infected plants and spray fungicide.",
    "Tomato_Leaf_Mold": "Improve air circulation and apply fungicide.",
    "Tomato_Septoria_leaf_spot": "Avoid wet leaves and remove infected foliage.",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Use neem oil or insecticidal soap.",
    "Tomato__Target_Spot": "Reduce humidity and apply fungicide.",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Control whiteflies and remove infected plants.",
    "Tomato__Tomato_mosaic_virus": "Disinfect tools and remove infected plants.",
    "Tomato_healthy": "Crop is healthy."
}


def preprocess(img):
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["image"]

    img = cv2.imdecode(
        np.frombuffer(file.read(), np.uint8),
        cv2.IMREAD_COLOR
    )

    img = preprocess(img)

    preds = model.predict(img)[0]


    # ---------------- Main prediction ----------------
    best_index = int(np.argmax(preds))
    best_class = CLASS_NAMES[best_index]
    best_conf = round(float(preds[best_index]) * 100, 2)

    # ---------------- Crop name ----------------
    crop_name = best_class.split("_")[0]

    # ---------------- Health status ----------------
    if "healthy" in best_class.lower():
        health_status = "Healthy"
    else:   
        health_status = "Diseased"

    # ---------------- Top-3 ----------------
    top_indices = preds.argsort()[-3:][::-1]

    top3 = []
    for i in top_indices:
        top3.append({
            "class": CLASS_NAMES[i],
            "confidence": round(float(preds[i]) * 100, 2)
        })

    # ---------------- Reliability ----------------
    if best_conf >= 60:
        reliability = "High"
    else:
        reliability = "Low"

    # ---------------- Confidence margin ----------------
    if len(top3) >= 2:
        confidence_margin = round(
            top3[0]["confidence"] - top3[1]["confidence"], 2
        )
    else:
        confidence_margin = 0.0

    # ---------------- Uncertainty (entropy) ----------------
    entropy = -np.sum(preds * np.log(preds + 1e-10))
    uncertainty = round(float(entropy), 4)

    # ---------------- Image quality ----------------
    gray = cv2.cvtColor((img[0] * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

    if blur_score < 50:
        image_quality = "Low (blurry image)"
    else:
        image_quality = "Good"

    # ---------------- Advisory ----------------
    advice = ADVICE.get(best_class, "Consult agriculture expert.")

    # ---------------- Response ----------------
    return jsonify({
        "crop": crop_name,
        "disease": best_class,
        "confidence": best_conf,
        "reliability": reliability,
        "health_status": health_status,

        "top3": top3,

        "confidence_margin": confidence_margin,
        "uncertainty": uncertainty,
        "image_quality": image_quality,
        "advice": advice,

        "model_info": {
            "model": "EfficientNetB0",
            "input_size": "224x224",
            "dataset": "PlantVillage"
        }
    })


if __name__ == "__main__":
    app.run(debug=True)
