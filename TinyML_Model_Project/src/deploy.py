import tensorflow as tf

# Load trained model and quantize for TinyML
# model = tf.keras.models.load_model("models/full_model.h5")

converter = tf.lite.TFLiteConverter.from_saved_model("models/")  # Placeholder
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open("models/tinyml_degradation.tflite", "wb") as f:
    f.write(tflite_model)

print("Deployed to TFLite for EV edge devices.")
