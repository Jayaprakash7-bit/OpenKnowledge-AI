
from pathlib import Path
import json
import hashlib
import re
import subprocess
import html

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

REPO_DIR = BASE_DIR / "Data" / "FastAPI_document"

DATA_DIR = REPO_DIR / "docs" / "en" / "docs"

OUTPUT_DIR = BASE_DIR / "processed_data"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "fastapi_documents.jsonl"

# Identify repository version using Git commit
version = subprocess.check_output(
    ["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"],
    text=True
).strip()

# Pages excluded from technical retrieval
SKIP_FILES = {
    "agent-banner.md",
    "fastapi-people.md",
    "external-links.md",
    "help-fastapi.md",
    "release-notes.md",
    "_llm-test.md",
    "translation-banner.md",
    "newsletter.md"
}
# External code reference pattern
CODE_PATTERN = re.compile(
    r"\{\*\s*(.*?)\s*\*\}"
)

missing_references = []

resolved_references = 0



def resolve_code_references(content, file_path):

    def replace_reference(match):

        global resolved_references

        reference = match.group(1).strip()
        reference_path = reference.split()[0]

        allowed_roots = [
            (REPO_DIR / "docs_src").resolve(),
            (REPO_DIR / "fastapi").resolve()
        ]

        code_path = None

        for directory in ("docs_src", "fastapi"):

            marker = directory + "/"

            if marker in reference_path:

                relative_path = reference_path.split(
                    marker, 1
                )[1]

                code_path = (
                    REPO_DIR / directory / relative_path
                ).resolve()

                break

        if (
            code_path is None
            or not any(
                code_path.is_relative_to(root)
                for root in allowed_roots
            )
            or not code_path.is_file()
        ):

            missing_references.append(
                (str(file_path), reference)
            )

            return match.group(0)

        code = code_path.read_text(encoding="utf-8")

        # Handle requested source line ranges
        line_range = re.search(
            r"\bln\[(\d+):(\d+)\]",
            reference
        )

        if line_range:

            start = int(line_range.group(1))
            end = int(line_range.group(2))

            code = "\n".join(
                code.splitlines()[start - 1:end]
            )

        language_map = {
            ".py": "python",
            ".json": "json",
            ".sh": "bash",
            ".yaml": "yaml",
            ".yml": "yaml",
            ".toml": "toml",
            ".txt": "text",
            ".html": "html",
            ".js": "javascript"
        }

        language = language_map.get(
            code_path.suffix, "text"
        )

        resolved_references += 1

        return (
            f"\n```{language}\n"
            f"{code.rstrip()}\n"
            "```\n"
        )

    return CODE_PATTERN.sub(
        replace_reference,
        content
    )


def clean_markdown(content):

    # Preserve fenced code blocks while cleaning prose
    parts = re.split(
        r"(```[\s\S]*?```)",
        content
    )

    for index, part in enumerate(parts):

        if part.startswith("```"):

            # Remove terminal styling only from console blocks
            if re.match(r"```(?:console|shell|bash)\b", part):

                part = re.sub(
                    r"</?(?:font|span|u|b)\b[^>]*>",
                    "",
                    part
                )

                parts[index] = html.unescape(part)

            continue

        # Remove heading attributes
        part = re.sub(
            r"(?m)^(#{1,6}\s+.*?)\s+\{\s*#[^}]+\}\s*$",
            r"\1",
            part
        )

        # Convert admonition markers
        part = re.sub(
            r"(?m)^\s*///\s*(tip|note|warning|info|danger|important)\b",
            lambda match: f"\n**{match.group(1).title()}:**",
            part
        )

        part = re.sub(
            r"(?m)^[ \t]*///[ \t]*$",
            "",
            part
        )

        # Remove terminal HTML wrappers
        part = re.sub(
            r'<div class="termy">|</div>',
            "",
            part
        )

        # Remove excessive blank lines
        part = re.sub(
            r"\n{3,}",
            "\n\n",
            part
        )

        parts[index] = part

    return "".join(parts).strip()


def extract_document(file_path):

    if file_path.name in SKIP_FILES:
        return None

    content = file_path.read_text(
        encoding="utf-8"
    )

    content = resolve_code_references(
        content,
        file_path
    )

    content = clean_markdown(content)

    if not content:
        return None

    # Extract document title
    title_match = re.search(
        r"^#\s+(.+)$",
        content,
        re.MULTILINE
    )

    title = (
        title_match.group(1).strip()
        if title_match
        else file_path.stem
    )

    relative_path = file_path.relative_to(
        DATA_DIR
    ).as_posix()

    # Construct documentation URL
    url_path = relative_path.removesuffix(".md")

    if url_path == "index":
        url_path = ""

    elif url_path.endswith("/index"):
        url_path = url_path.removesuffix("/index")

    source_url = (
        "https://fastapi.tiangolo.com/"
        + url_path.strip("/")
    ).rstrip("/") + "/"

    document_id = hashlib.sha256(
        source_url.encode("utf-8")
    ).hexdigest()

    return {
        "document_id": document_id,
        "organization": "FastAPI",
        "title": title,
        "version": version,
        "source_url": source_url,
        "file_path": relative_path,
        "format": "markdown",
        "content": content
    }


# Locate Markdown documents
markdown_files = sorted(
    DATA_DIR.rglob("*.md")
)

print("Total Markdown files:", len(markdown_files))

successful = 0
skipped = 0
failed = 0

with OUTPUT_FILE.open(
    "w", encoding="utf-8"
) as output:

    for index, file_path in enumerate(
        markdown_files, 1
    ):

        try:

            document = extract_document(file_path)

            if document is None:

                skipped += 1
                continue

            output.write(
                json.dumps(
                    document,
                    ensure_ascii=False
                ) + "\n"
            )

            successful += 1

            print(
                f"[{index}/{len(markdown_files)}] "
                f"Extracted: {file_path.name}"
            )

        except Exception as error:

            failed += 1

            print(
                f"Error: {file_path.name}: {error}"
            )


print("\n===== FASTAPI EXTRACTION REPORT =====")

print("Total files:", len(markdown_files))
print("Successful:", successful)
print("Skipped:", skipped)
print("Failed:", failed)
print("Resolved code references:", resolved_references)
print("Unresolved references:", len(missing_references))
print("Git commit:", version)
print("Saved to:", OUTPUT_FILE)

if missing_references:

    print("\n===== UNRESOLVED REFERENCES =====")

    for filename, reference in missing_references[:10]:

        print("File:", filename)
        print("Reference:", reference)
        print()

print("\nFastAPI extraction completed!")
