from pathlib import Path
import json
import sys
from collections import Counter
from statistics import mean


BASE_DIR = Path(__file__).resolve().parents[2]

DATASET = BASE_DIR / "processed_data" / (
    sys.argv[1] if len(sys.argv) > 1
    else "python_documents_cleaned.jsonl"
)

print("Validating dataset:", DATASET.name)

if not DATASET.is_file():
    raise FileNotFoundError(DATASET)

documents = []
invalid_records = 0

required_fields = {
    "document_id",
    "organization",
    "title",
    "version",
    "source_url",
    "file_path",
    "format",
    "content"
}

with DATASET.open("r", encoding="utf-8") as file:

    for line_number, line in enumerate(file, 1):

        try:

            document = json.loads(line)

            if not isinstance(document, dict):
                raise ValueError("Invalid record type")

            if not required_fields.issubset(document):
                raise ValueError("Missing required fields")

            if not all(
                isinstance(document[key], str)
                for key in required_fields
            ):
                raise ValueError("Invalid field type")

            documents.append(document)

        except (ValueError, TypeError) as error:

            invalid_records += 1

            print(f"Invalid line {line_number}: {error}")


if not documents:
    raise ValueError("No valid documents found")


empty_documents = [
    doc for doc in documents
    if not doc["content"].strip()
]

document_ids = [
    doc["document_id"] for doc in documents
]

duplicate_ids = len(document_ids) - len(set(document_ids))

contents = [
    doc["content"] for doc in documents
]

duplicate_contents = len(contents) - len(set(contents))

lengths = [
    len(doc["content"]) for doc in documents
]

short_documents = [
    doc for doc in documents
    if len(doc["content"].strip()) < 200
]

index_pages = [
    doc for doc in documents
    if Path(doc["file_path"]).name.startswith("genindex")
]

organizations = Counter(
    doc["organization"] for doc in documents
)

generated_api_documents = [
    doc for doc in documents
    if doc.get("has_generated_api", False)
]


print("\n===== DATASET VALIDATION =====")

print("Dataset:", DATASET.name)
print("Valid records:", len(documents))
print("Invalid records:", invalid_records)
print("Empty documents:", len(empty_documents))
print("Duplicate IDs:", duplicate_ids)
print("Duplicate contents:", duplicate_contents)
print("Short documents:", len(short_documents))
print("General index pages:", len(index_pages))
print("Generated API references:", len(generated_api_documents))


print("\n===== DOCUMENT STATISTICS =====")

print("Minimum characters:", min(lengths))
print("Maximum characters:", max(lengths))
print("Average characters:", round(mean(lengths)))
print("Total characters:", sum(lengths))

print("\nOrganizations:", dict(organizations))


print("\n===== SAMPLE DOCUMENT =====")

sample = documents[0]

print("Title:", sample["title"])
print("Version:", sample["version"])
print("Source:", sample["source_url"])
print("Content:", sample["content"][:500])

print("\nValidation completed!")