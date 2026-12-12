
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "datasets" / "questions.json"

WEB_PATH = BASE_DIR / "docs" / "assets" / "questions.json"


with open(DATASET_PATH, "r", encoding="utf-8") as file:
    questions = json.load(file)


additional = [

    (
        "Artificial Intelligence",
        "Which field focuses on creating intelligent systems?",
        "Artificial Intelligence.",
        ["artificial intelligence"],
        "artificial_intelligence.txt"
    ),

    (
        "Artificial Intelligence",
        "What type of learning uses unlabeled data?",
        "Unsupervised Learning.",
        ["unsupervised learning"],
        "artificial_intelligence.txt"
    ),

    (
        "Artificial Intelligence",
        "What is Machine Learning a subset of?",
        "Artificial Intelligence.",
        ["artificial intelligence"],
        "artificial_intelligence.txt"
    ),

    (
        "Artificial Intelligence",
        "What does Machine Learning learn from data?",
        "Patterns.",
        ["patterns"],
        "artificial_intelligence.txt"
    ),

    (
        "Artificial Intelligence",
        "Which learning method uses rewards and penalties?",
        "Reinforcement Learning.",
        ["reinforcement learning"],
        "artificial_intelligence.txt"
    ),

    (
        "Artificial Intelligence",
        "Which learning method uses neural networks with multiple layers?",
        "Deep Learning.",
        ["deep learning"],
        "artificial_intelligence.txt"
    ),

    (
        "Artificial Intelligence",
        "What kind of datasets does supervised learning use?",
        "Labeled training datasets.",
        ["labeled"],
        "artificial_intelligence.txt"
    ),

    (
        "Artificial Intelligence",
        "What does reinforcement learning train?",
        "Intelligent agents.",
        ["intelligent agents"],
        "artificial_intelligence.txt"
    ),

    (
        "Programming",
        "Which language provides the structure of web pages?",
        "HTML.",
        ["html"],
        "programming.txt"
    ),

    (
        "Programming",
        "Which language adds interactive behavior to websites?",
        "JavaScript.",
        ["javascript"],
        "programming.txt"
    ),

    (
        "Programming",
        "What is polymorphism?",
        "Different implementations sharing a common interface.",
        ["implementations", "interface"],
        "programming.txt"
    ),

    (
        "Programming",
        "Which programming concept combines data and methods?",
        "Encapsulation.",
        ["encapsulation"],
        "programming.txt"
    ),

    (
        "Programming",
        "Which concept allows classes to acquire properties and methods?",
        "Inheritance.",
        ["inheritance"],
        "programming.txt"
    ),

    (
        "Programming",
        "Is Python a high-level programming language?",
        "Yes, Python is a high-level programming language.",
        ["python", "high level"],
        "programming.txt"
    ),

    (
        "Programming",
        "What does CSS control?",
        "The visual presentation of web pages.",
        ["visual", "presentation"],
        "programming.txt"
    ),

    (
        "Programming",
        "Which language supports object-oriented programming?",
        "C++.",
        ["c++"],
        "programming.txt"
    ),

    (
        "RAG",
        "What does a retriever select?",
        "Relevant passages for a user question.",
        ["relevant", "passages"],
        "rag_systems.txt"
    ),

    (
        "RAG",
        "What does retrieval recall measure?",
        "How many relevant items were successfully retrieved.",
        ["relevant", "retrieved"],
        "rag_systems.txt"
    ),

    (
        "RAG",
        "Which technique divides documents into smaller passages?",
        "Document chunking.",
        ["chunking"],
        "rag_systems.txt"
    ),

    (
        "RAG",
        "What represents text as numerical vectors?",
        "Embeddings.",
        ["embeddings"],
        "rag_systems.txt"
    ),

    (
        "RAG",
        "What generates answers using retrieved context?",
        "A language model.",
        ["language model"],
        "rag_systems.txt"
    ),

    (
        "RAG",
        "What helps users trace answers to source passages?",
        "Citations.",
        ["citations"],
        "rag_systems.txt"
    ),

    (
        "RAG",
        "Which metric measures similarity between vectors?",
        "Cosine similarity.",
        ["cosine similarity"],
        "rag_systems.txt"
    ),

    (
        "RAG",
        "Which two processes are combined in RAG?",
        "Information retrieval and language model generation.",
        ["retrieval", "generation"],
        "rag_systems.txt"
    )

]


existing_questions = {
    item["question"].strip().lower()
    for item in questions
}

next_id = max(
    (item["id"] for item in questions),
    default=0
) + 1


for category, question, answer, keywords, source in additional:

    if question.strip().lower() in existing_questions:
        continue

    questions.append({

        "id": next_id,

        "category": category,

        "question": question,

        "expected_answer": answer,

        "keywords": keywords,

        "sources": [source],

        "answerable": True

    })

    existing_questions.add(question.strip().lower())

    next_id += 1


out_of_context = [

    "What is the distance between Earth and Mars?",

    "Who founded Microsoft?",

    "What is the largest ocean in the world?",

    "When was the Eiffel Tower constructed?",

    "What is the chemical formula of glucose?",

    "Who discovered penicillin?"

]


for question in out_of_context:

    if question.strip().lower() in existing_questions:
        continue

    questions.append({

        "id": next_id,

        "category": "Out of Context",

        "question": question,

        "expected_answer":
            "Information not found in the uploaded documents.",

        "keywords": [],

        "sources": [],

        "answerable": False

    })

    existing_questions.add(question.strip().lower())

    next_id += 1


for path in [DATASET_PATH, WEB_PATH]:

    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            questions,
            file,
            indent=4,
            ensure_ascii=False
        )


print("=" * 50)

print("RAG INSIGHT — DATASET EXPANSION")

print("=" * 50)

print(f"Total questions: {len(questions)}")

print(
    "Answerable:",
    sum(item["answerable"] for item in questions)
)

print(
    "Unanswerable:",
    sum(not item["answerable"] for item in questions)
)

print("Python and browser datasets synchronized.")
