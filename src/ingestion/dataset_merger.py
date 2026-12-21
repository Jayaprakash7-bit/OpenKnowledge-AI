
from pathlib import Path
from collections import Counter
import json
import re


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "processed_data"

OUTPUT_FILE = DATA_DIR / "combined_documents.jsonl"

REVIEW_FILE = DATA_DIR / "excluded_documents.jsonl"


INPUT_FILES = {
    "Python": "python_documents_cleaned.jsonl",
    "FastAPI": "fastapi_documents.jsonl",
    "PyTorch": "pytorch_documents.jsonl",
    "Scikit-learn": "sklearn_documents.jsonl"
}


SKIP_NAMES = {
    "governance",
    "documentation_team",
    "maintainers",
    "maintainers_emeritus",
    "institutional_support",
    "testimonials",
    "translation-banner",
    "_llm-test",
    "newsletter",
    "presentations"
}


SKIP_FOLDERS = {
    "_templates",
    "templates",
    "testimonials"
}


EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA70-\U0001FAFF"
    "]+"
)


def clean_content(content, document_format):

    # Remove Markdown front matter
    if document_format == "md":

        content = re.sub(
            r"\A---\r?\n[\s\S]*?\r?\n---\r?\n",
            "",
            content,
            count=1
        )

    # Preserve RST content because indentation and
    # directives may contain important code examples.
    if document_format == "rst":
        return content.strip()

    # Preserve fenced code and inline code
    parts = re.split(
        r"(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]+`)",
        content
    )

    for index, part in enumerate(parts):

        if index % 2 == 0:

            parts[index] = EMOJI_PATTERN.sub(
                "",
                part
            )

    return "".join(parts).strip()


def exclusion_reason(document):

    file_path = Path(document["file_path"])

    if file_path.stem.lower() in SKIP_NAMES:
        return "Non-technical document"

    if any(
        part.lower() in SKIP_FOLDERS
        for part in file_path.parts
    ):
        return "Documentation template"

    # Keep the large Python changelog outside
    # the initial retrieval dataset.
    if (
        document["organization"] == "Python"
        and file_path.name == "changelog.html"
    ):
        return "Large historical changelog"

    if not document["content"].strip():
        return "Empty document"

    return None


documents = []
excluded_documents = []

seen_ids = set()

organization_counts = Counter()
excluded_counts = Counter()

original_count = 0


for organization, filename in INPUT_FILES.items():

    input_file = DATA_DIR / filename

    if not input_file.is_file():
        raise FileNotFoundError(input_file)

    print(f"\nProcessing {organization}")

    with input_file.open("r", encoding="utf-8") as file:

        for line in file:

            document = json.loads(line)

            original_count += 1

            if document["organization"] != organization:

                raise ValueError(
                    f"Unexpected organization in {filename}"
                )

            reason = exclusion_reason(document)

            if document["document_id"] in seen_ids:
                reason = "Duplicate document ID"

            if reason:

                excluded_documents.append({
                    **document,
                    "exclusion_reason": reason
                })

                excluded_counts[organization] += 1

                continue

            document["content"] = clean_content(
                document["content"],
                document["format"]
            )

            if not document["content"].strip():

                excluded_documents.append({
                    **document,
                    "exclusion_reason": "Empty after cleaning"
                })

                excluded_counts[organization] += 1

                continue

            # Mark documents containing generated API references
            document["requires_api_review"] = bool(
                document.get("has_generated_api", False)
            )

            seen_ids.add(document["document_id"])

            documents.append(document)

            organization_counts[organization] += 1


# Save combined dataset
with OUTPUT_FILE.open("w", encoding="utf-8") as file:

    for document in documents:

        file.write(
            json.dumps(document, ensure_ascii=False)
            + "\n"
        )


# Preserve excluded documents for future review
with REVIEW_FILE.open("w", encoding="utf-8") as file:

    for document in excluded_documents:

        file.write(
            json.dumps(document, ensure_ascii=False)
            + "\n"
        )


print("\n===== DATASET MERGING REPORT =====")

print("Original documents:", original_count)
print("Excluded documents:", len(excluded_documents))
print("Combined documents:", len(documents))

print("\n===== DOCUMENTS BY ORGANIZATION =====")

for organization, count in organization_counts.items():

    print(f"{organization}: {count}")


print("\n===== EXCLUDED DOCUMENTS =====")

for organization, count in excluded_counts.items():

    print(f"{organization}: {count}")


print("\n===== FINAL STATISTICS =====")

print(
    "Total characters:",
    sum(len(doc["content"]) for doc in documents)
)

print(
    "Documents requiring API review:",
    sum(
        doc["requires_api_review"]
        for doc in documents
    )
)

print("Combined dataset:", OUTPUT_FILE)
print("Excluded documents:", REVIEW_FILE)

print("\nDataset merging completed!")
