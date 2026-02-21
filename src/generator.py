from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


class Generator:
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o-mini")

        self.prompt = ChatPromptTemplate.from_template("""
        Answer ONLY using the context below.
        if answer is NOT in context, say "I dont know."
                                                       
        Context:
        {context}
                                                       
        Question:
        {question}
         """)

        self.parser = StrOutputParser()

    def build_chain(self, retriever):
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        return (
            {"context": retriever | format_docs, "question": lambda x: x}
            | self.prompt
            | self.llm
            | self.parser
        )
