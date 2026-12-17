from mistralai.client import Mistral
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


# Initialize the Mistral client
API_KEY = os.getenv("MISTRAL_API_KEY")
client = Mistral(api_key=API_KEY)

# Save the API response as a markdown file
def save_response_as_markdown(question: str, api_response: str) -> Path:
  MARKDOWN_FILE = "./outputs/baseline1.md"
  path = Path(MARKDOWN_FILE)
  content = f"# Question\n\n{question}\n\n## Answer\n\n{api_response}\n"
  path.write_text(content, encoding="utf-8")
  return path


# Send a prompt to Mistral API and get a response
def basic_prompt(question):
    prompt = (
        "Answer the following question concisely. "
        "Return only the answer, without explanation.\n\n"
        f"Question: {question}"
    )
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






# ----------- Main Script -----------

question = '''Peter Marc Jacobson is best known as the co-creator of the popular sitcom
"The Nanny", which he created and wrote with his then wife an actress born in
which year ?'''

if __name__ == "__main__":
    baseline1_response = basic_prompt(question)
    save_response_as_markdown(question, baseline1_response)
    print(f"Question: {question}")
    print("saved the response to outputs/baseline1.md")
