
from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR / "processed_data" / "python_documents.jsonl"
)

OUTPUT_FILE = (
    BASE_DIR / "processed_data" / "python_documents_cleaned.jsonl"
)

# Load documents
with INPUT_FILE.open("r", encoding="utf-8") as file:
    documents = [json.loads(line) for line in file]

cleaned_documents = []

removed_index = 0
removed_empty = 0

short_documents = []
large_documents = []

for document in documents:

    content = document["content"].strip()

    filename = Path(document["file_path"]).name

    # Remove general index pages
    if filename.startswith("genindex"):
        removed_index += 1
        continue

    # Remove empty documents
    if not content:
        removed_empty += 1
        continue

    # Identify short documents
    if len(content) < 200:
        short_documents.append(document)

    # Identify unusually large documents
    if len(content) > 500000:
        large_documents.append(document)

    cleaned_documents.append(document)

# Save cleaned dataset
with OUTPUT_FILE.open("w", encoding="utf-8") as file:

    for document in cleaned_documents:

        file.write(
            json.dumps(document, ensure_ascii=False) + "\n"
        )

# Display cleaning report
print("\n===== DATASET CLEANING =====")

print("Original documents:", len(documents))
print("Removed index pages:", removed_index)
print("Removed empty documents:", removed_empty)
print("Remaining documents:", len(cleaned_documents))

print("\n===== SHORT DOCUMENTS =====")

for document in short_documents:
    print(
        document["file_path"],
        "| Characters:",
        len(document["content"])
    )

print("\n===== LARGE DOCUMENTS =====")

for document in large_documents:
    print(
        document["file_path"],
        "| Characters:",
        len(document["content"])
    )

print("\n===== FINAL STATISTICS =====")

print(
    "Total characters:",
    sum(len(doc["content"]) for doc in cleaned_documents)
)

print("Saved to:", OUTPUT_FILE)

print("\nDataset cleaning completed!")
