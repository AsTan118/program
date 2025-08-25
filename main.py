from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever
import time

model = OllamaLLM(model="llama3.2")

template = """
You are an expert in answering questions about a university information system.

Here are some relevant document excerpts:
{reviews}

Here is the question to answer: {question}
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

while True:
    print("\n\n-------------------------------")
    question = input("Ask your question (q to quit): ")
    print("\n\n")
    if question == "q":
        break

    # --- Measure runtime ---
    start_time = time.time()

    # ✅ Use invoke instead of get_relevant_documents
    docs = retriever.invoke(question)

    # Combine text for model input
    reviews = "\n\n".join([
        f"From {d.metadata.get('file', 'unknown')} page {d.metadata.get('page', '?')}:\n{d.page_content}"
        for d in docs
    ])

    # Generate answer
    result = chain.invoke({"reviews": reviews, "question": question})

    end_time = time.time()
    runtime = end_time - start_time

    # --- Output ---
    print("📝 Answer:\n")
    print(result)

    print(f"\n⏱ Runtime: {runtime:.2f} seconds")
