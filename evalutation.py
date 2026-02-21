from ragas import evaluate
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision
from datasets import Dataset
from langchain_openai import ChatOpenAI

evaluator_llm = ChatOpenAI(model="gpt-4o-mini")


def evaluate_rag(sample):
    data = {
        "question": [sample["question"]],
        "answer": [sample["answer"]],
        "contexts": [sample["contexts"]]
    }

    dataset = Dataset.from_dict(data)

    result = evaluate(
        dataset,
        metrics=[
            Faithfulness(),
            AnswerRelevancy(),
        ],
        llm=evaluator_llm
    )
    return result
