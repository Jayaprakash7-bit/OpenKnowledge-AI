from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer
import json
import hashlib
import re

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "processed_data" / "combined_documents.jsonl"
OUTPUT_FILE = BASE_DIR / "processed_data" / "chunks.jsonl"

MODEL_NAME = "BAAI/bge-small-en-v1.5"

CHUNK_SIZE = 350
CHUNK_OVERLAP = 50

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=True
)


def split_sections(text, title):

    sections = []
    current_heading = title
    current_lines = []
    inside_code = False

    for line in text.splitlines(keepends=True):

        if line.strip().startswith("```"):
            inside_code = not inside_code

        heading = re.match(r"^#{1,6}\s+(.+)", line)

        if heading and not inside_code:

            if current_lines:
                sections.append(
                    (current_heading, "".join(current_lines))
                )

            current_heading = heading.group(1).strip()
            current_lines = []

        current_lines.append(line)

    if current_lines:
        sections.append(
            (current_heading, "".join(current_lines))
        )

    return sections


def chunk_text(text):

    offsets = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        verbose=False
    )["offset_mapping"]

    if not offsets:
        return

    start = 0

    while start < len(offsets):

        end = min(start + CHUNK_SIZE, len(offsets))

        start_char = offsets[start][0]
        end_char = offsets[end - 1][1]

        content = text[start_char:end_char]

        if content.strip():
            yield content, end - start

        if end == len(offsets):
            break

        start = end - CHUNK_OVERLAP


document_count = 0
chunk_count = 0

organization_counts = Counter()

with INPUT_FILE.open("r", encoding="utf-8") as input_file:

    with OUTPUT_FILE.open("w", encoding="utf-8") as output_file:

        for line in input_file:

            document = json.loads(line)

            document_count += 1
            chunk_number = 0

            sections = split_sections(
                document["content"],
                document["title"]
            )

            for heading, section_content in sections:

                for content, token_count in chunk_text(section_content):

                    chunk_number += 1

                    chunk_id = hashlib.sha256(
                        (
                            document["document_id"]
                            + str(chunk_number)
                        ).encode("utf-8")
                    ).hexdigest()

                    chunk = {
                        "chunk_id": chunk_id,
                        "document_id": document["document_id"],
                        "organization": document["organization"],
                        "title": document["title"],
                        "heading": heading,
                        "version": document["version"],
                        "source_url": document["source_url"],
                        "file_path": document["file_path"],
                        "chunk_number": chunk_number,
                        "token_count": token_count,
                        "requires_api_review": document.get(
                            "requires_api_review", False
                        ),
                        "content": content
                    }

                    output_file.write(
                        json.dumps(chunk, ensure_ascii=False) + "\n"
                    )

                    chunk_count += 1

                    organization_counts[
                        document["organization"]
                    ] += 1

            if document_count % 50 == 0:
                print(f"Processed {document_count} documents")


print("\n===== CHUNKING REPORT =====")
print("Total documents:", document_count)
print("Total chunks:", chunk_count)
print("Chunk size:", CHUNK_SIZE)
print("Chunk overlap:", CHUNK_OVERLAP)

print("\n===== CHUNKS BY ORGANIZATION =====")

for organization, count in organization_counts.items():
    print(f"{organization}: {count}")

print("\nSaved to:", OUTPUT_FILE)
print("Document chunking completed!")