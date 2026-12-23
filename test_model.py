import tensorflow as tf
import json

model = tf.keras.models.load_model(
    "animal_model.keras",
    compile=False
)

with open("class_names.json") as f:
    classes = json.load(f)

print("MODEL LOADED SUCCESSFULLY")
print("Input:", model.input_shape)
print("Output:", model.output_shape)
print("Classes:", classes)