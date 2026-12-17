from retriever import retrieve_documents
import os
from mistralai.client import Mistral
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

def save_response_as_markdown(question: str, api_response: str) -> Path:
    MARKDOWN_FILE = "./outputs/baseline2.md"
    path = Path(MARKDOWN_FILE)
    content = f"# Question\n\n{question}\n\n## Answer\n\n{api_response}\n"
    path.write_text(content, encoding="utf-8")
    return path




def build_context(documents):
    tempstring = ""
    for i, doc in enumerate(documents):
        tempstring += f"Document {i+1} \n" + f"Title: {doc["title"]} \n" + f"Text: {doc["text"]} \n\n"

    return tempstring



def baseline2(query):
    documents = retrieve_documents(query, 5)
    context = build_context(documents)

    prompt = f"""
    Instructions

    Answer the question using the provided documents. Give a concise answer without additional explanation.

    Context
    {context}


    Question
    {query}
    """


    client = Mistral(api_key=os.getenv("MISTRAL_API_KEY"))

    response = client.chat.complete(
        model="mistral-small-latest",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
    )

    return response.choices[0].message.content


query = "When was Echosmith formed?"

if __name__ == "__main__":
    baseline2_response = baseline2(query)
    save_response_as_markdown(query, baseline2_response)
