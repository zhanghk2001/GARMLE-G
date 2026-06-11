import os
import json
import time
import gc
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TextClassificationPipeline

# Model and path configuration
MODEL_PATH = "path/to/finetuned/bioclinicalbert"
LABEL_NAMES = ["label_1", "label_2", "label_3"]

# Device setup
pipeline_device_idx = 0 if torch.cuda.is_available() else -1
model_device_str = "cuda" if pipeline_device_idx == 0 else "cpu"

# Load model
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH,
    num_labels=len(LABEL_NAMES)
).to(model_device_str)

model.config.id2label = {i: label for i, label in enumerate(LABEL_NAMES)}
model.config.label2id = {v: k for k, v in model.config.id2label.items()}

# Define pipeline
classifier = TextClassificationPipeline(
    model=model,
    tokenizer=tokenizer,
    framework="pt",
    device=pipeline_device_idx,
    return_all_scores=True,
    function_to_apply="sigmoid",
    top_k=None
)

# Inference function for a single text
def predict_diagnosis(input_text):
    tokenizer_max_len = tokenizer.model_max_length
    effective_max_length = min(tokenizer_max_len, 512)

    outputs = classifier(
        input_text,
        truncation=True,
        padding=True,
        max_length=effective_max_length
    )

    if outputs and isinstance(outputs[0], list):
        scores = outputs[0]
        best_pred = max(scores, key=lambda x: x['score'])
        return best_pred["label"], float(best_pred["score"])
    else:
        return None, None

# Process one batch
def process_batch(file_list, input_folder):
    updated_count = 0
    processed_files = []

    for filename in file_list:
        file_path = os.path.join(input_folder, filename)

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"Unable to read {filename}: {e}")
            continue

        # Use the textualized EHR content stored under key "0"
        input_text = str(data.get("0", "")).strip()
        if not input_text:
            print(f"{filename} is missing key '0' or contains empty text; skipped.")
            continue

        # Model inference
        diagnosis, possibility = predict_diagnosis(input_text)
        if diagnosis is None:
            print(f"Inference failed for {filename}; skipped.")
            continue

        possibility = round(possibility, 4)
        # Write diagnosis results back to JSON
        data["diagnosis"] = diagnosis
        data["possibility"] = possibility

        try:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            updated_count += 1
            processed_files.append(file_path)
            print(f"Updated: {filename} -> diagnosis={diagnosis}, possibility={possibility:.4f}")
        except Exception as e:
            print(f"Unable to write {filename}: {e}")

    # Keep only hypertension samples for the downstream retrieval experiment
    for file_path in processed_files:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("diagnosis") != "hypertension":
                os.remove(file_path)
                print(f"Removed non-hypertension file: {os.path.basename(file_path)}")
        except Exception as e:
            print(f"Deletion check failed for {file_path}: {e}")

    print(f"\nBatch complete: {updated_count} JSON files updated successfully.")

# Main function with batched processing
def process_json_folder(input_folder, batch_size=10, interval=30):
    all_files = [f for f in os.listdir(input_folder) if f.lower().endswith(".json")]
    total = len(all_files)
    print(f"Found {total} JSON files.")

    for i in range(0, total, batch_size):
        batch_files = all_files[i:i+batch_size]
        print(f"\nProcessing batch {i//batch_size + 1} with {len(batch_files)} files...")
        process_batch(batch_files, input_folder)

        # Clear CUDA memory and Python garbage between batches
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # No waiting is needed after the last batch
        if i + batch_size < total:
            print(f"Waiting {interval} seconds before continuing...")
            time.sleep(interval)

# Usage example
if __name__ == "__main__":
    input_folder = "path/to/ehr_json_folder"
    process_json_folder(input_folder, batch_size=10, interval=30)
