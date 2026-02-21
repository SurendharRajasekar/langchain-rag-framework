from src.loader import TextLoader
from src.splitter import TextSplitter
from src.vectorstore import VectoreStoreBuilder
from src.retriever import RetrieverBuilder
from src.generator import Generator


class RAGPipeline:
    def __init__(self, file_path):
        self.loader = TextLoader(file_path)
        self.splitter = TextSplitter()
        self.vector_builder = VectoreStoreBuilder()
        self.generator = Generator()

    def build(self):
        text = self.loader.load()
        docs = self.splitter.split(text)

        vectorstore = self.vector_builder.build(docs)
        self.retriever = RetrieverBuilder(vectorstore).build()

        self.chain = self.generator.build_chain(self.retriever)

    def ask(self, question):
        docs = self.retriever.invoke(question)
        answer = self.chain.invoke(question)

        context = [d.page_content for d in docs]

        return {
            "question": question,
            "answer": answer,
            "contexts": context
        }
