
from pathlib import Path
from bs4 import BeautifulSoup
from markdownify import markdownify as md
import json
import hashlib

# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data" / "Python_document"
OUTPUT_DIR = BASE_DIR / "processed_data"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "python_documents.jsonl"

# Skip unnecessary pages
SKIP_FILES = {
    "404.html",
    "search.html",
    "genindex.html",
    "py-modindex.html"
}

# Locate documentation root
doc_root = next(
    (
        file.parent
        for file in DATA_DIR.rglob("index.html")
        if (file.parent / "tutorial").is_dir()
    ),
    None
)

if doc_root is None:
    raise ValueError("Documentation root not found")

html_files = sorted(doc_root.rglob("*.html"))

print("Total HTML files:", len(html_files))


def extract_document(file_path):

    if file_path.name in SKIP_FILES:
        return None

    html = file_path.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "lxml")

    title = (
        soup.title.get_text(strip=True)
        if soup.title
        else file_path.stem
    )

    main_content = (
        soup.select_one('div[role="main"]')
        or soup.find("main")
        or soup.select_one("div.body")
    )

    if main_content is None:
        return None

    for tag in main_content.select(
        "script, style, nav, footer, header, a.headerlink"
    ):
        tag.decompose()

    content = md(
        str(main_content),
        heading_style="ATX"
    ).strip()

    if not content:
        return None

    relative_path = file_path.relative_to(
        doc_root
    ).as_posix()

    source_url = (
        "https://docs.python.org/3.15/"
        + relative_path
    )

    document_id = hashlib.sha256(
        source_url.encode("utf-8")
    ).hexdigest()

    return {
        "document_id": document_id,
        "organization": "Python",
        "title": title,
        "version": "3.15.3",
        "source_url": source_url,
        "file_path": relative_path,
        "format": "html",
        "content": content
    }


successful = 0
skipped = 0
failed = 0

with OUTPUT_FILE.open("w", encoding="utf-8") as output:

    for index, file_path in enumerate(html_files, 1):

        try:
            document = extract_document(file_path)

            if document is None:
                skipped += 1
                continue

            output.write(
                json.dumps(document, ensure_ascii=False)
                + "\n"
            )

            successful += 1

            print(
                f"[{index}/{len(html_files)}] "
                f"Extracted: {file_path.name}"
            )

        except Exception as error:
            failed += 1
            print(f"Error: {file_path.name}: {error}")

print("\nExtraction completed!")
print("Total files:", len(html_files))
print("Successful:", successful)
print("Skipped:", skipped)
print("Failed:", failed)
print("Saved to:", OUTPUT_FILE)
