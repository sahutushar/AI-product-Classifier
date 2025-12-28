import tensorflow as tf
import json
import os

# Set random seeds for reproducibility
tf.keras.utils.set_random_seed(42)
tf.config.experimental.enable_op_determinism()

dataset_path = "dataset"

if not os.path.exists(dataset_path):
    print("❌ Dataset folder not found")
    exit()

# More efficient way to get class names - just read directory names
class_names = sorted([d for d in os.listdir(dataset_path) 
                     if os.path.isdir(os.path.join(dataset_path, d))])
print("Class Names:", class_names)

os.makedirs("model", exist_ok=True)

with open("model/labels.json", "w") as f:
    json.dump(class_names, f)

print("✅ labels.json created successfully inside model folder")
