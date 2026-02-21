from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS


class VectoreStoreBuilder:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings()

    def build(self, docs):
        return FAISS.from_documents(docs, self.embeddings)
