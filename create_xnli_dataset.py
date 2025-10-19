# create_xnli_dataset.py
from datasets import load_dataset
import os

# Create dataset folder if it doesn't exist
os.makedirs("datasets", exist_ok=True)

# Load the XNLI dataset (English version; you can change "en" to another language)
dataset = load_dataset("xnli", "en")

print("Dataset splits loaded:")
print(dataset)

# Save the training and validation splits as CSV
train_path = "datasets/xnli_train.csv"
val_path = "datasets/xnli_val.csv"

print(f"Saving training set to {train_path} ...")
dataset["train"].to_csv(train_path, index=False)

print(f"Saving validation set to {val_path} ...")
dataset["validation"].to_csv(val_path, index=False)

print("✅ Dataset files created successfully!")
