import re

from bs4 import BeautifulSoup

PAGE_HEADER = re.compile(
    r"^(January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, \d{4}"
    r"( Chair(man|woman)? \w+[’']s Press Conference( Call)? FINAL)?$"
)
TITLE = re.compile(r"^Transcript of Chair(man|woman)? \w+[’']s Press Conference( Call)?$")
PAGE_NUMBER = re.compile(r"^Page \d+ of \d+$")
SPEAKER = re.compile(r"^((?:CHAIR(?:MAN|WOMAN)? )?[A-Z][A-Z’'\-]+(?: [A-Z][A-Z’'\-]+){1,3})\.(?:\s+|$)")


def normalize(text):
    for old, new in [("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("‑", "-"), ("\xa0", " ")]:
        text = text.replace(old, new)
    return text


def parse_statement(html):
    article = BeautifulSoup(html, "lxml").select_one("#article")
    paragraphs = [p.get_text(" ", strip=True) for p in article.find_all("p")]
    release_time = None
    policy = []
    for paragraph in paragraphs:
        if paragraph.startswith("For release at"):
            release_time = release_time or paragraph.removeprefix("For release at").strip()
        if paragraph.startswith("Voting for"):
            break
        if not re.match(r"^(For release|Share$|Federal Reserve issues)", paragraph):
            policy.append(paragraph)
    return normalize(" ".join(policy)), release_time


def parse_transcript(pages):
    turns = []
    for page in pages:
        for line in page.split("\n"):
            line = line.strip()
            if not line or PAGE_HEADER.match(line) or PAGE_NUMBER.match(line) or TITLE.match(line):
                continue
            match = SPEAKER.match(line)
            if match:
                turns.append({"speaker": match.group(1), "text": line[match.end():].strip()})
            elif turns:
                space = "" if turns[-1]["text"].endswith("-") else " "
                turns[-1]["text"] = (turns[-1]["text"] + space + line).strip()
    return turns


def chair_speech(turns):
    opening, answers = [], []
    seen_reporter = False
    for turn in turns:
        if not turn["speaker"].startswith("CHAIR"):
            seen_reporter = True
        elif seen_reporter:
            answers.append(normalize(turn["text"]))
        else:
            opening.append(normalize(turn["text"]))
    return opening, answers


def count_mentions(rule, texts):
    # Kalshi's rule: the exact word, its plural or possessive; hyphenated compounds do not count
    total = 0
    for term in rule.split("|"):
        words = normalize(term).split()
        body = r"\s+".join(re.escape(word) for word in words)
        suffix = r"(?:'s|s'|es|s|')?" if re.match(r".*\w$", words[-1]) else r"(?:'s)?"
        pattern = re.compile(r"(?<![\w\-])" + body + suffix + r"(?![\w\-])", re.I)
        total += sum(len(pattern.findall(text)) for text in texts)
    return total
