from dotenv import load_dotenv
load_dotenv()

from evalutation import evaluate_rag
from src.pipeline import RAGPipeline



pipeline = RAGPipeline("data/documents.txt")
pipeline.build()

while True:
    q = input("\n Ask: ")
    if q.lower() in ["exit", "quit"]:
        break

    result = pipeline.ask(q)

    print("\n Answer:")
    print(result["answer"])

    print("\n Running RAGAS Evaluation...")
    scores = evaluate_rag(result)

    print("\n RAGAS Scores:")
    print(scores)
    print(result)
