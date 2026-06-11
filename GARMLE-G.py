import os
import json
import pandas as pd
from chromadb import PersistentClient
from transformers import AutoTokenizer, AutoModel
import torch

# ==== Load model ====
# If BGE-M3 has been downloaded locally, set MODEL_NAME to the local model path, e.g. "path/to/local/bge-m3".
MODEL_NAME = "BAAI/bge-m3"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.eval()

# ==== Embedding function ====
class BGEM3EmbeddingFunction:
    def __call__(self, input: list[str]) -> list[list[float]]:
        embeddings = []
        for text in input:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=4096).to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            cls_embedding = outputs.last_hidden_state[:, 0, :]
            embeddings.append(cls_embedding.squeeze(0).cpu().tolist())
        return embeddings

embedding_function = BGEM3EmbeddingFunction()

# ==== ChromaDB connection ====
CHROMA_DB_PATH = "path/to/your/chromadb"

client = PersistentClient(path=CHROMA_DB_PATH)
collection = client.get_or_create_collection(
    name='htn_cad',
    embedding_function=embedding_function,
    metadata={"hnsw:space": "cosine"}
)

# ==== Configuration ====
input_folder = "path/to/ehr_json_folder"
ground_truth_path = "path/to/ground_truth.json"
output_csv = "path/to/retrieval_evaluation_results.csv"

lambda_val = 3
weights = {str(i): 1 / (1 + lambda_val * i) for i in range(3)}  # i ∈ {0,1,2}
top_k = 10

# ==== Load ground truth ====
with open(ground_truth_path, "r", encoding="utf-8") as f:
    truth_data = json.load(f)


# ==== Statistics and result containers ====
per_file_results = []
deleted_files = 0
processed_files = 0

# ==== Iterate over files ====
for filename in os.listdir(input_folder):
    if not filename.endswith(".json"):
        continue

    input_path = os.path.join(input_folder, filename)

    if filename not in truth_data:
        print(f"Skipped file not found in ground truth: {filename}")
        continue

    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    processed_files += 1
    matched_ids = set(str(x) for x in truth_data[filename])

    # === Build the query vector by weighted fusion of sections 0/1/2 ===
    final_vec = None
    for key, weight in weights.items():
        if key not in data:
            continue
        if key == "0":
            diagnosis = data.get("diagnosis", "")
            text = diagnosis + "\n" + data["0"]
        else:
            text = data[key]

        vec = torch.tensor(embedding_function([text])[0])
        final_vec = vec * weight if final_vec is None else final_vec + vec * weight

    if final_vec is None:
        print(f"{filename} has no available text keys ('0'/'1'/'2'); skipped.")
        continue

    # Normalize before querying
    final_vec = torch.nn.functional.normalize(final_vec.unsqueeze(0), p=2, dim=1).squeeze(0).tolist()

    results = collection.query(
        query_embeddings=[final_vec],
        n_results=top_k,
        include=["documents", "metadatas"]
    )

    # === Evaluate using ranked retrieval results ===
    top10_ids = [str(x) for x in results['ids'][0]]

    precision_at_1 = int(len(top10_ids) >= 1 and top10_ids[0] in matched_ids)
    precision_at_3 = sum(1 for rid in top10_ids[:3]  if rid in matched_ids) / 3
    precision_at_5 = sum(1 for rid in top10_ids[:5]  if rid in matched_ids) / 5
    precision_at_10 = sum(1 for rid in top10_ids[:10] if rid in matched_ids) / 10
    hits_at_3 = 1 if any(rid in matched_ids for rid in top10_ids[:3]) else 0

    reciprocal_rank = 0.0
    for rank, rid in enumerate(top10_ids, start=1):
        if rid in matched_ids:
            reciprocal_rank = 1 / rank
            break

    per_file_results.append({
        "file": filename,
        "precision_at_1": precision_at_1,
        "precision_at_3": precision_at_3,
        "precision_at_5": precision_at_5,
        "precision_at_10": precision_at_10,
        "hits_at_3": hits_at_3,
        "reciprocal_rank": reciprocal_rank
    })

# ==== Summarize evaluation results ====
df_after = pd.DataFrame(per_file_results)

print("\nOverall evaluation results:")
print(f"Total Queries:         {len(df_after)}")
if not df_after.empty:
    print(f"Average Precision@1:   {df_after['precision_at_1'].mean():.4f}")
    print(f"Average Precision@3:   {df_after['precision_at_3'].mean():.4f}")
    print(f"Average Precision@5:   {df_after['precision_at_5'].mean():.4f}")
    print(f"Average Precision@10:  {df_after['precision_at_10'].mean():.4f}")
    print(f"Average HITS@3:        {df_after['hits_at_3'].mean():.4f}")
    print(f"Mean Reciprocal Rank:  {df_after['reciprocal_rank'].mean():.4f}")
else:
    print("No available samples; averages cannot be calculated.")

output_dir = os.path.dirname(output_csv)
if output_dir:
    os.makedirs(output_dir, exist_ok=True)
df_after.to_csv(output_csv, index=False, encoding="utf-8-sig")
print(f"\nEvaluation results saved to: {output_csv}")

print(f"\nNumber of files without ground truth: {deleted_files}")
print(f"Number of successfully evaluated files: {processed_files}")

