"""
Ablation: entity-only query rewriting.

Same least-to-most pipeline as main_method, except retrieval strings are
limited to entities and keywords already in the sub-question (or resolved
answers). No synonyms and no reformulation.
"""

from retriever import retrieve_documents
import os
from mistralai.client import Mistral
from pathlib import Path
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

class Decomposition(BaseModel):
    answer_target: str
    sub_questions: list[str]
    retrieval_query: str

class IntermediateHop(BaseModel):
    answer: str
    retrieval_query: str


def save_response_as_markdown(question: str, api_response: str) -> Path:
    MARKDOWN_FILE = "./outputs/ablation_entity_rewrite.md"
    path = Path(MARKDOWN_FILE)
    content = f"# Question\n\n{question}\n\n## Answer\n\n{api_response}\n"
    path.write_text(content, encoding="utf-8")
    return path


def build_context(documents):
    tempstring = ""
    for i, doc in enumerate(documents):
        tempstring += f"Document {i+1} \n" + f"Title: {doc["title"]} \n" + f"Text: {doc["text"]} \n\n"

    return tempstring


def least_to_most(query):
    prompt = f"""
        You are a question decomposition and query rewriting system
        for multi-hop question answering.

        Break down the given question into a sequence of simpler
        sub-questions that can be answered individually and
        sequentially.

        Decomposition instructions:
        - Do not answer any of the questions.
        - State exactly what the original question asks for in answer_target.
          Include constraints such as "other", "former", or a specified year.
        - Make the final sub-question ask for that target. Earlier sub-questions
          should resolve the facts needed to ask it.
        - Before returning the plan, check that answering all sub-questions
          would be enough to answer the original question.
        - Generate the minimum number of sub-questions necessary.
        - Order sub-questions so that dependencies are resolved first.
        - If a sub-question depends on a previous answer, use
        [ANSWER_1], [ANSWER_2], etc. as placeholders.
        - Use a single sub-question only if it preserves the full original request.
        - Return the ordered sub-questions in the sub_questions field.

        Query rewriting instructions:
        - Rewrite only the first sub-question into a BM25 query made
        solely of named entities, titles, and keywords that already
        appear in that sub-question.
        - This is entity extraction only.
        - Do not paraphrase.
        - Do not add synonyms.
        - Do not reformulate the sub-question into new wording.
        - Do not introduce terms that are not already in the sub-question.
        - Store the extracted query in the retrieval_query field.
        - Do not rewrite subsequent sub-questions yet.

        Do not include explanations or Markdown formatting.

        Example:

        Question:
        Which university did the author of The Hobbit attend?

        Output:
        {{
            "answer_target": "the university attended by the author of The Hobbit",
            "sub_questions": [
                "Who is the author of The Hobbit?",
                "Which university did [ANSWER_1] attend?"
            ],
            "retrieval_query": "author The Hobbit"
        }}

        Hypothetical example:

        Question:
        Which other city, besides Elmport, hosted the festival founded by Dana Vale?

        Output:
        {{
            "answer_target": "a city besides Elmport that hosted the festival founded by Dana Vale",
            "sub_questions": [
                "Which festival was founded by Dana Vale?",
                "Which other city, besides Elmport, hosted [ANSWER_1]?"
            ],
            "retrieval_query": "Dana Vale festival founder"
        }}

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

    return response.choices[0].message.parsed


def answer_and_rewrite(question, context, next_question, history):

    prompt = f"""
        You are a question answering and query rewriting system
        for multi-hop question answering.

        Your task is to answer the current sub-question using the
        retrieved documents and generate a retrieval query for the
        next sub-question by entity extraction only.

        Answering instructions:
        - Answer the current sub-question using the provided documents
        and previous question-answer history.
        - Give a concise and factual answer.
        - Do not introduce unsupported information.
        - If the answer cannot be determined, return "Unknown".

        Query rewriting instructions:
        - Build a BM25 query for the next sub-question from named
        entities, titles, and keywords only.
        - Use the current answer and earlier answers to resolve only the
          placeholders that the next sub-question actually references,
          then keep those resolved strings as entities.
        - If a referenced answer is Unknown, omit that placeholder and
          keep the known search terms. Do not guess a replacement.
        - Use only terms that appear in the next sub-question or in
        those resolved answers.
        - Do not paraphrase.
        - Do not add synonyms.
        - Do not reformulate the sub-question into new wording.
        - Do not introduce terms that are not already present.
        - Do not insert a guessed answer to the next sub-question
        into the query.

        Return the answer in the answer field and the extracted
        query in the retrieval_query field.

        Do not include explanations or Markdown formatting.

        Previous question-answer history:
        {history}

        Retrieved documents:
        {context}

        Current sub-question:
        {question}

        Next sub-question:
        {next_question}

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
        response_format=IntermediateHop
    )

    return response.choices[0].message.parsed


def answer_question(question, context, *, answer_target=None):
    instructions = (
        "Answer the question using the provided documents. "
        "Give a concise answer without additional explanation."
    )
    if answer_target is not None:
        instructions = f"""
        Answer the original question using the evidence.
        Return only the requested entity or value: {answer_target}.
        Apply every constraint in the original question.
        If it asks for one item, return one item.
        If the evidence does not support the requested answer, return Unknown.
        """

    prompt = f"""
    Instructions

    {instructions}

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

def final_api_call(query, documents_dict, context, *, answer_target):

    for key, value in documents_dict.items():
        context += f"""
            \n
            Question: {value["question"]}
            Answer: {value["answer"]}
            \n
        """

    ans = answer_question(query, context, answer_target=answer_target)

    return ans


def ablation_entity_rewrite(query):
    least_to_most_decomposition = least_to_most(query)
    retrieval_query = least_to_most_decomposition.retrieval_query
    sub_qs = least_to_most_decomposition.sub_questions

    documents_dict = {}
    context_docs = ""
    for i, question in enumerate(sub_qs):
        for key, value in documents_dict.items():
            ans = value["answer"]
            question = question.replace(f"[ANSWER_{key}]", ans)

        print(f"Hop: {i+1}", flush=True)
        print(f"Sub-question: {question}", flush=True)
        print(f"Entity query: {retrieval_query}", flush=True)

        docs = retrieve_documents(retrieval_query, k=3)
        context = build_context(docs)
        context_docs += context

        if i < len(sub_qs)-1:
            intermediate_answer = answer_and_rewrite(question, context, sub_qs[i+1], documents_dict)
            answer = intermediate_answer.answer
            retrieval_query = intermediate_answer.retrieval_query
        else:
            answer = answer_question(question, context)

        documents_dict[i+1] = {
            "question": question,
            "answer": answer
        }

    final_answer = final_api_call(
        query,
        documents_dict,
        context_docs,
        answer_target=least_to_most_decomposition.answer_target,
    )

    print(final_answer)

    return final_answer


query = "Which network aired the television series whose third-season finale was titled 'Human Error'?"

if __name__ == "__main__":
    ablation_response = ablation_entity_rewrite(query)
    save_response_as_markdown(query, ablation_response)
