from retriever import retrieve_documents
import os
from mistralai.client import Mistral
from pathlib import Path
import json
from pydantic import BaseModel
from dotenv import load_dotenv
from typing import Literal

load_dotenv()

class Decomposition(BaseModel):
    sub_questions: list[str]
    retrieval_query: str
    retrieval_method: Literal["sparse", "dense"]

def save_response_as_markdown(question: str, api_response: str) -> Path:
    MARKDOWN_FILE = "./outputs/baseline3.md"
    path = Path(MARKDOWN_FILE)
    content = f"# Question

{question}

## Answer

{api_response}
"
    path.write_text(content, encoding="utf-8")
    return path




def build_context(documents):
    tempstring = ""
    for i, doc in enumerate(documents):
        tempstring += f"Document {i+1} 
" + f"Title: {doc["title"]} 
" + f"Text: {doc["text"]} 

"

    return tempstring


def least_to_most(query):
    prompt = f"""
        You are a question decomposition system for multi-hop
        question answering.
    
        Break down the given question into a sequence of simpler
        sub-questions that can be answered individually and
        sequentially.
    
        Instructions:
        - Do not answer any of the questions.
        - Generate the minimum number of sub-questions necessary.
        - Order sub-questions so that dependencies are resolved first.
        - If a sub-question depends on a previous answer, use
        [ANSWER_1], [ANSWER_2], etc. as placeholders.
        - If the original question does not require decomposition,
        return it as a single sub-question.
        - Return the ordered sub-questions in the sub_questions field of the provided schema.
        - Do not include explanations or Markdown formatting.
    
        Example:
    
        Question:
        Which university did the author of The Hobbit attend?
    
        Output:
        [
            "Who is the author of The Hobbit?",
            "Which university did [ANSWER_1] attend?"
        ]
    
        Question:
        {query}
    
        Output:
    """
    
    client = Mistral(api_key=os.getenv("MISTRAL_API_KEY"))
    
    response = client.chat.parse(
        model="mistral-small-latest",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format=Decomposition
    )

    return response.choices[0].message.parsed.sub_questions

def answer_question(question, context):
    prompt = f"""
    Instructions

    Answer the question using the provided documents. Give a concise answer without additional explanation.

    Context
    {context}


    Question
    {question}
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

def final_api_call(query, documents_dict, context):

    for key, value in documents_dict.items():
        context += f"""
            

            Question: {value["question"]}
            Answer: {value["answer"]}
            

        """

    
    ans = answer_question(query, context)

    return ans


def baseline3(query):
    # this is now a list, since the ai returns valid json 
    least_to_most_decomposition = least_to_most(query)

    documents_dict = {}
    context_docs = ""
    for i, question in enumerate(least_to_most_decomposition):
        for key, value in documents_dict.items():
            ans = value["answer"]
            question = question.replace(f"[ANSWER_{key}]", ans)
        docs = retrieve_documents(question, k=5)
        context = build_context(docs)
        context_docs += context
        answer = answer_question(question, context)
        
        documents_dict[i+1] = {
            "question": question, 
            "context": context, 
            "answer": answer
        }

    final_answer = final_api_call(query, documents_dict, context_docs)

    print(final_answer)

    return final_answer


###
query = "Which network aired the television series whose third-season finale was titled 'Human Error'?"
baseline3_response = baseline3(query)
save_response_as_markdown(query, baseline3_response)
