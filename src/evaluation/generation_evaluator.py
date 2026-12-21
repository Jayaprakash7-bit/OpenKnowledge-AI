import json
import re
import time
from pathlib import Path
from src.generation.rag_generator import RAGGenerator

BASE_DIR = Path(__file__).resolve().parents[2]

TEST_CASES = [
    ("python", "What is the difference between a list and tuple?"),
    ("fastapi", "How do I create a GET endpoint in FastAPI?"),
    ("pytorch", "Explain automatic differentiation using Python."),
    ("scikit-learn", "What is Random Forest classification?"),
    ("all", "What is the refund policy of fictional company Zentarix?")
]


def evaluate():

    generator = RAGGenerator()
    report = []

    output = BASE_DIR / "processed_data" / "generation_evaluation.json"

    for organization, question in TEST_CASES:

        start = time.perf_counter()

        result = generator.generate(question, organization)

        latency = time.perf_counter() - start

        answer_text = re.sub(
            r"```[\s\S]*?```|`[^`]*`",
            "",
            result["answer"]
        )

        citations = {
            int(number)
            for group in re.findall(
                r"\[(\d+(?:\s*,\s*\d+)*)\]",
                answer_text
            )
            for number in group.split(",")
        }

        available_ids = {
            source["id"]
            for source in result["sources"]
        }

        invalid = citations - available_ids
        report.append({
            "organization": organization,
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
            "response_time": round(latency, 2),
            "citation_present": bool(citations),
            "invalid_citations": sorted(invalid),
            "human_review": {
                "correctness": None,
                "groundedness": None,
                "completeness": None
            }
        })

        output.write_text(
            json.dumps(report, indent=4, ensure_ascii=False),
            encoding="utf-8"
        )

        print(f"\nQuestion: {question}")
        print(f"Response time: {latency:.2f} seconds")
        print(f"Citations found: {len(citations)}")
        print(f"Invalid citation IDs: {len(invalid)}")
        print(f"Answer: {result['answer']}")

    print("\nGeneration Evaluation")

    print(f"Total questions: {len(report)}")

    print(
        "Average response time:",
        round(
            sum(item["response_time"] for item in report)
            / len(report), 2
        ),
        "seconds"
    )

    print(f"Saved to: {output}")


if __name__ == "__main__":
    evaluate()