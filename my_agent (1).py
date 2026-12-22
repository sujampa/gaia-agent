"""My final agent for the Hugging Face Agents Course (Unit 4).

Runs on my own computer:
  python my_agent.py 1        answer 1 question (a test)
  python my_agent.py 20       answer all 20 (skips the ones already answered)
  python my_agent.py submit   send the saved answers for a score

Answers are saved in answers.json, so it is safe to stop and continue later.
"""

import getpass
import io
import json
import os
import re
import sys
from urllib.parse import unquote, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from markdownify import markdownify
from smolagents import CodeAgent, OpenAIServerModel, VisitWebpageTool, tool

ANSWERS_FILE = "answers.json"

API_URL = "https://agents-course-unit4-scoring.hf.space"
TEXT_FILES = (".txt", ".py", ".csv", ".json", ".jsonl", ".md", ".xml", ".html")

# ---------------------------------------------------------------- 1. THE MODEL
# The key is typed in when the program starts, never written in this file.


class SafeModel(OpenAIServerModel):
    """Same model, but an empty reply becomes empty text instead of a crash."""

    def generate(self, *args, **kwargs):
        message = super().generate(*args, **kwargs)
        message.content = message.content or ""
        return message


def make_model():
    key = os.getenv("MODEL_API_KEY")
    if not key:
        raise RuntimeError("The API key is missing.")
    # Google's Gemini by default. Any OpenAI-compatible service also works.
    return SafeModel(
        model_id=os.getenv("MODEL_ID", "gemini-3.8-flash"),
        api_base=os.getenv(
            "MODEL_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"
        ),
        api_key=key,
        client_kwargs={"timeout": 120, "max_retries": 2},  # do not wait forever
        requests_per_minute=8,  # go slowly, because free plans limit speed
    )


# ---------------------------------------------------------------- 2. THE TOOLS
# The agent reads each description below to decide when to use the tool.


# This test's questions and answers have been posted online. Copying them would make
# the score meaningless, so pages that contain them are hidden from the agent.
CURRENT = {"task_id": "", "question": ""}
LEAK_SITES = ("huggingface.co", "hf.space", "hf.co")
BLOCKED = "Blocked: this page may contain the test's answers. Find the facts from a real source."


def words_of(text: str) -> list:
    return re.findall(r"\w+", text.lower())


def is_leak(url: str, text: str = "") -> bool:
    host = (urlparse(url).hostname or "").lower()
    if any(host == site or host.endswith("." + site) for site in LEAK_SITES):
        return True
    if re.search(r"gaia[-_ ]?benchmark", url + " " + text, flags=re.IGNORECASE):
        return True
    if CURRENT["task_id"] and CURRENT["task_id"] in url + text:
        return True
    # A page repeating 12 words in a row from the question is probably a copy of the test.
    question, page = words_of(CURRENT["question"]), " ".join(words_of(text))
    return any(" ".join(question[i : i + 12]) in page for i in range(len(question) - 11))


WIKI_API = "https://en.wikipedia.org/w/api.php"
# Wikipedia asks programs to say who they are, and refuses the ones that do not.
WIKI_HEADERS = {
    "User-Agent": "GaiaStudentAgent/1.0 (https://huggingface.co/learn/agents-course; student project)"
}


def ask_wikipedia(**params):
    params.update(format="json", formatversion=2)
    reply = requests.get(WIKI_API, params=params, headers=WIKI_HEADERS, timeout=30)
    reply.raise_for_status()
    return reply.json()


@tool
def wikipedia_search(query: str) -> str:
    """Finds the titles of English Wikipedia pages about a subject.

    Args:
        query: A few keywords, for example "Mercedes Sosa".
    """
    try:
        found = ask_wikipedia(action="query", list="search", srsearch=query, srlimit=8)
        titles = [row["title"] for row in found["query"]["search"]]
        return "\n".join(titles) or "No pages found. Try fewer words."
    except Exception as error:
        return f"Wikipedia search failed: {error}"


def wiki_text(html: str) -> str:
    """Turns a Wikipedia page into clean text, without its menu and edit links."""
    soup = BeautifulSoup(html, "html.parser")
    for junk in soup.select("#toc, .toc, .mw-editsection, style, script, sup.reference"):
        junk.decompose()
    text = markdownify(str(soup), strip=["a", "img"], heading_style="ATX")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def cut_section(text: str, wanted: str) -> str:
    """Returns one section, including the smaller sections inside it."""
    headings = list(re.finditer(r"^(#+) +(.+?)\s*$", text, flags=re.MULTILINE))
    for exact in (True, False):
        for heading in headings:
            name = heading.group(2).strip("*_ ").lower()
            if name == wanted.lower() or (not exact and wanted.lower() in name):
                for later in headings:
                    if later.start() > heading.start() and len(later.group(1)) <= len(heading.group(1)):
                        return text[heading.start() : later.start()]
                return text[heading.start() :]
    return ""


@tool
def wikipedia_page(title: str, section: str = "") -> str:
    """Gets an English Wikipedia page. Without a section you get the list of
    sections and the introduction. With a section you get ALL of that section,
    including its tables. Always print the whole result, never a slice of it.

    Args:
        title: The exact page title, for example "Mercedes Sosa".
        section: A name from the section list, for example "Discography". Use "all" for the whole page.
    """
    try:
        found = ask_wikipedia(action="parse", page=title, prop="text", redirects=1)
        if "error" in found:
            return f"{found['error'].get('info')} Use wikipedia_search to find the title."
        text = wiki_text(found["parse"]["text"])
    except Exception as error:
        return f"Wikipedia page failed: {error}"
    if section.lower() == "all":
        return text[:45000]
    names = re.findall(r"^#+ +(.+?)\s*$", text, flags=re.MULTILINE)
    menu = "Sections you can ask for: " + "; ".join(names)
    if section:
        return cut_section(text, section)[:45000] or f"No section called {section}. {menu}"
    return f"{menu}\n\n{re.split(r'^#+ ', text, maxsplit=1, flags=re.MULTILINE)[0][:8000]}"


@tool
def web_search(query: str) -> str:
    """Searches the web. Returns titles, links and short descriptions.

    Args:
        query: A few keywords.
    """
    with_link, without_link = {}, []
    for engine in ("duckduckgo", "bing", "yahoo", "mojeek", "auto"):
        try:
            rows = DDGS(timeout=15).text(query, max_results=8, backend=engine)
        except Exception:  # this engine is busy or found nothing, so try the next one
            continue
        for row in rows:
            link = str(row.get("href", ""))
            entry = f"{row.get('title')}\n{row.get('body')}"
            if is_leak(link, entry):
                continue
            if link.startswith("http"):
                with_link.setdefault(link, f"{link}\n{entry}")
            else:  # some engines return links that cannot be opened
                without_link.append(entry)
        if len(with_link) >= 5:
            break
    results = list(with_link.values()) or without_link
    return "\n\n".join(results[:10]) or "No results. Try fewer or different words."


@tool
def visit_webpage(url: str) -> str:
    """Opens a web page and returns its text.

    Args:
        url: The full address, starting with https://
    """
    match = re.match(r"https?://en\.(?:m\.)?wikipedia\.org/wiki/([^?#]+)", url)
    if match:
        return wikipedia_page(unquote(match.group(1)).replace("_", " "), "all")
    if is_leak(url):
        return BLOCKED
    text = VisitWebpageTool(max_output_length=20000).forward(url)
    return BLOCKED if is_leak(url, text) else text


@tool
def youtube_transcript(url: str) -> str:
    """Gets the spoken words of a YouTube video. It cannot see the picture.

    Args:
        url: The full YouTube link.
    """
    from youtube_transcript_api import YouTubeTranscriptApi

    match = re.search(r"(?:v=|youtu\.be/|shorts/)([\w-]{11})", url)
    if not match:
        return "No video id found in that link."
    try:
        lines = YouTubeTranscriptApi().fetch(match.group(1))
        return " ".join(line.text for line in lines)
    except Exception as error:
        return f"Transcript not available ({type(error).__name__}). Try a web search."


@tool
def watch_youtube(url: str, question: str) -> str:
    """Watches a YouTube video (picture and sound) and answers a question about it.

    Args:
        url: The full YouTube link.
        question: Exactly what to look or listen for.
    """
    try:
        reply = requests.post(
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{os.environ['MODEL_ID']}:generateContent",
            headers={"x-goog-api-key": os.environ["MODEL_API_KEY"]},
            json={"contents": [{"parts": [{"file_data": {"file_uri": url}}, {"text": question}]}]},
            timeout=180,
        )
        if not reply.ok:
            return f"Could not watch the video ({reply.status_code}): {reply.text[:300]}"
        parts = reply.json()["candidates"][0]["content"]["parts"]
        return "\n".join(part.get("text", "") for part in parts)
    except Exception as error:
        return f"Could not watch the video ({type(error).__name__}). Try youtube_transcript."


# ---------------------------------------------------------------- 3. THE AGENT

RULES = """Answer the question below. Check facts with your tools; do not guess
when you can look something up. If a tool fails, try a different approach.
For Wikipedia, open the page first, then ask for the section you need by name.
Never search for this question's answer key or for the test it comes from.
Do not repeat a search or page you already tried. As soon as you have the facts,
work out the answer and call final_answer.

Your final answer is graded by exact match, so call final_answer with ONLY the answer:
- a number, OR as few words as possible, OR a comma separated list
- numbers: no thousands commas, and no units such as $ or % unless asked for
- text: no articles, no abbreviations, no full sentence
- lists: put one space after each comma
- if the question asks for a specific format, follow the question
- never write "FINAL ANSWER" or any explanation
"""


def clean(answer) -> str:
    """Turns whatever the agent returned into a plain answer."""
    if isinstance(answer, (list, tuple)):
        answer = ", ".join(str(item) for item in answer)
    text = re.sub(r"^\s*final answer\s*:\s*", "", str(answer), flags=re.IGNORECASE)
    return text.strip().strip('"').strip()


def read_attachment(item: dict) -> str:
    """Downloads a question's file and returns it as text for the prompt."""
    name = item.get("file_name")
    if not name:
        return ""
    try:
        reply = requests.get(f"{API_URL}/files/{item['task_id']}", timeout=60)
        reply.raise_for_status()
        if name.lower().endswith((".xlsx", ".xls")):
            sheets = pd.read_excel(io.BytesIO(reply.content), sheet_name=None)
            body = "\n\n".join(f"Sheet {n}:\n{s.to_csv(index=False)}" for n, s in sheets.items())
        elif name.lower().endswith(TEXT_FILES):
            body = reply.text
        else:
            return f"\n\n(The attached file {name} is a type you cannot open.)"
        return f"\n\nContents of the attached file {name}:\n{body[:40000]}"
    except Exception as error:
        return f"\n\n(The attached file {name} could not be read: {type(error).__name__}.)"


def answer_question(item: dict) -> str:
    CURRENT.update(task_id=item["task_id"], question=item["question"])
    agent = CodeAgent(
        tools=[
            web_search,
            visit_webpage,
            wikipedia_search,
            wikipedia_page,
            youtube_transcript,
            watch_youtube,
        ],
        model=make_model(),
        additional_authorized_imports=["pandas", "json", "csv"],
        code_block_tags="markdown",
        max_steps=15,
        return_full_result=True,
    )
    result = agent.run(f"{RULES}\nQuestion: {item['question']}{read_attachment(item)}")
    if result.state != "success":  # out of steps: its answer would only be a guess
        raise RuntimeError("The agent ran out of steps before finding an answer.")
    return clean(result.output)


# ---------------------------------------------------------------- 4. RUN AND SUBMIT


def load_answers():
    if os.path.exists(ANSWERS_FILE):
        with open(ANSWERS_FILE, encoding="utf-8") as file:
            saved = json.load(file)
        # Keep only answers found by this version, which cannot see leaked answers.
        return {key: row for key, row in saved.items() if row.get("own_work")}
    return {}


def save_answers(answers):
    with open(ANSWERS_FILE, "w", encoding="utf-8") as file:
        json.dump(answers, file, indent=2, ensure_ascii=False)


def get_working_key():
    """Asks for the key, then checks it with one tiny request."""
    key = os.getenv("MODEL_API_KEY", "")
    if not key:
        print("Paste your Gemini API key and press Enter (nothing will appear as you paste).")
        print("In the VS Code terminal, RIGHT-CLICK to paste. Ctrl+V may not work here.")
        typed = getpass.getpass("Key: ")
        key = "".join(c for c in typed if c.isascii() and c.isprintable() and c != " ")
    print(f"Key received: {len(key)} characters.")
    if len(key) < 20:
        print("That is too short, so the paste did not work. Run the command again and right-click to paste.")
        return False
    os.environ["MODEL_API_KEY"] = key
    for model_id in dict.fromkeys([os.getenv("MODEL_ID", "gemini-3.8-flash"), "gemini-3.5-flash-lite"]):
        os.environ["MODEL_ID"] = model_id
        print(f"Checking {model_id} (up to 45 seconds)...")
        try:
            reply = requests.post(
                make_model().client_kwargs["base_url"].rstrip("/") + "/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": model_id, "messages": [{"role": "user", "content": "Say hi"}]},
                timeout=45,
            )
        except requests.RequestException as error:
            print(f"No reply from {model_id} ({type(error).__name__}).")
            continue
        if reply.ok:
            print(f"Key check: OK, using {model_id}")
            return True
        print(f"{model_id} refused ({reply.status_code}). The service said:")
        print(reply.text.replace(key, "[key hidden]")[:600] or "(no explanation)")
    print("Key check FAILED: no model answered.")
    return False


def explain(error):
    """Finds the service's own explanation inside an error."""
    cause = error
    while cause is not None:
        reply = getattr(cause, "response", None)
        if reply is not None:
            return f"{error} | Service said: {reply.text[:500]}"
        cause = cause.__cause__ or cause.__context__
    return str(error)[:500]


def run(how_many):
    if not get_working_key():
        return
    reply = requests.get(f"{API_URL}/questions", timeout=30)
    reply.raise_for_status()
    answers = load_answers()
    for number, item in enumerate(reply.json()[:how_many], start=1):
        if item["task_id"] in answers:
            print(f"Question {number}: already answered, skipping.")
            continue
        print(f"\n=== Question {number} of {how_many} ===")
        try:
            answer = answer_question(item)
        except Exception as error:  # one failure must not stop the other questions
            print(f"Question {number} failed: {explain(error)}")
            continue
        answers[item["task_id"]] = {"question": item["question"], "answer": answer, "own_work": True}
        print(f"Answer saved: {answer}")
        save_answers(answers)
    print(f"\n{len(answers)} answer(s) saved in {ANSWERS_FILE}. Run again to retry any that failed.")


def submit():
    answers = load_answers()
    if not answers:
        print("There are no saved answers yet. Run the agent first.")
        return
    username = input("Your Hugging Face username: ").strip()
    code_link = input("Public link to your code (for example your GitHub repository): ").strip()
    if not username or not code_link.startswith("https://"):
        print("Not submitted: a username and a link starting with https:// are needed.")
        return
    if input(f"Submit {len(answers)} answer(s) as {username}? (yes/no): ").strip().lower() != "yes":
        print("Not submitted.")
        return
    reply = requests.post(
        f"{API_URL}/submit",
        json={
            "username": username,
            "agent_code": code_link,
            "answers": [
                {"task_id": task_id, "submitted_answer": row["answer"]}
                for task_id, row in answers.items()
            ],
        },
        timeout=60,
    )
    if not reply.ok:
        print(f"Submission failed ({reply.status_code}): {reply.text[:300]}")
        return
    result = reply.json()
    print(f"Score: {result.get('score')}% ({result.get('correct_count')}/{result.get('total_attempted')} correct)")
    print(result.get("message", ""))


if __name__ == "__main__":
    choice = sys.argv[1] if len(sys.argv) > 1 else "1"
    if choice == "submit":
        submit()
    elif choice.isdigit() and 1 <= int(choice) <= 20:
        run(int(choice))
    else:
        print("Use a number from 1 to 20, or the word submit.")
