
class RetrieverBuilder:
    def __init__(self, vectorstore, k: int = 1):
        self.vectorstore = vectorstore
        self.k = k

    def build(self):
        return self.vectorstore.as_retriever(
            search_kwargs={"k": self.k}
        )
