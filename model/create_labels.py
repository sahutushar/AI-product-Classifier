import tensorflow as tf
import json
import os

dataset_path = "dataset"

if not os.path.exists(dataset_path):
    print("❌ Dataset folder not found")
    exit()

data = tf.keras.preprocessing.image_dataset_from_directory(
    dataset_path,
    image_size=(224, 224),
    batch_size=32
)

class_names = data.class_names
print("Class Names:", class_names)

os.makedirs("model", exist_ok=True)

with open("model/labels.json", "w") as f:
    json.dump(class_names, f)

print("✅ labels.json created successfully inside model folder")
