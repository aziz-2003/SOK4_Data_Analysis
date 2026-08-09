import re
from functools import lru_cache
from bs4 import Tag
import time
import random
import requests
from bs4 import BeautifulSoup

from src import config


# ---------------------------------------------------------------------------
# Text normalization + rule-matching helpers (shared by all labelers)
# ---------------------------------------------------------------------------

# Curly quotes / dashes that show up in scraped forum text -> ASCII equivalents.
_PUNCT_MAP = {
    "’": "'", "‘": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "…": "...",
}
_PUNCT_RE = re.compile("|".join(re.escape(k) for k in _PUNCT_MAP))

_RE_REPEAT_PUNCT = re.compile(config.FRUSTRATION_REPEAT_PUNCT)
_RE_ELONGATION = re.compile(config.FRUSTRATION_ELONGATION)
_RE_CAPS = re.compile(config.FRUSTRATION_CAPS)

# Strip rendered Scratch code blocks: [Scratch code] ... [/Scratch code]
_OPEN, _CLOSE = config.CODE_BLOCK_MARKERS
_RE_CODE_BLOCK = re.compile(
    re.escape(_OPEN) + r".*?" + re.escape(_CLOSE), re.DOTALL
)

# Word token for the frequent-term overview: letters plus internal apostrophes.
_RE_WORD = re.compile(r"[a-z]+(?:'[a-z]+)*")


def normalize_text(text):
    """Lowercase + straighten curly quotes for stable phrase matching.

    Caps-lock detection uses the ORIGINAL text, so keep the raw string too
    when a labeler needs both.
    """
    if text is None or (isinstance(text, float)):
        return ""
    text = _PUNCT_RE.sub(lambda m: _PUNCT_MAP[m.group()], str(text))
    return text.lower()


def matched_phrases(normalized_text, phrases):
    """Return the subset of `phrases` that occur in already-normalized text."""
    return [p for p in phrases if p in normalized_text]


@lru_cache(maxsize=None)
def _keyword_re(keyword):
    """Word-boundary regex for one keyword/phrase (cached: the topic rule lists
    are matched against every thread)."""
    return re.compile(r"\b" + re.escape(keyword) + r"\b")


def matched_keywords(normalized_text, keywords):
    """Word-boundary variant of `matched_phrases`, for the RQ1 topic rules.

    Domain vocabulary is short enough that bare substring matching misfires:
    "list" hits "listen", "pen" hits "happen", "run" hits "running out of
    ideas". Multi-word entries ("cloud variable") are matched as
    boundary-delimited phrases.
    """
    return [k for k in keywords if _keyword_re(k).search(normalized_text)]


def tokenize_words(normalized_text, min_len=1, stopwords=frozenset()):
    """Word tokens from normalized text, for the frequent-term overview.

    Keeps internal apostrophes so "don't" survives as one token, then drops
    tokens shorter than `min_len` and anything in `stopwords` (compared with
    apostrophes stripped, so "don't" matches the stopword "dont").
    """
    tokens = _RE_WORD.findall(normalized_text)
    out = []
    for tok in tokens:
        bare = tok.replace("'", "")
        if len(bare) < min_len or bare in stopwords or tok in stopwords:
            continue
        out.append(tok)
    return out


def detect_frustration(text):
    """Binary frustration detector: phrase hit OR punctuation/caps/elongation.

    `text` is the RAW post text (caps-lock check needs original casing).
    Scratch code blocks are stripped first so code punctuation / caps don't
    read as emotion. Returns (is_frustration: bool, reasons: list[str]).
    """
    if text is None or isinstance(text, float):
        return False, []

    raw = _RE_CODE_BLOCK.sub(" ", str(text))
    norm = normalize_text(raw)
    reasons = []

    hits = matched_phrases(norm, config.FRUSTRATION_PHRASES)
    if hits:
        reasons.append("phrase:" + ";".join(hits[:3]))

    if _RE_REPEAT_PUNCT.search(raw):
        reasons.append("repeat_punct")
    if _RE_ELONGATION.search(raw):
        reasons.append("elongation")
    # a lone caps token is usually a technical term / single emphasis, not
    # shouting -> require multiple caps runs
    if len(_RE_CAPS.findall(raw)) >= config.FRUSTRATION_CAPS_MIN_RUNS:
        reasons.append("caps")

    return (len(reasons) > 0), reasons

def detect_emotions(text):
    """RQ3 emotion labeling: multi-label over the paper's four categories.

    Returns (labels: list[str], reasons: dict[label -> list[str]]). A post that
    matches nothing gets the Unclear / Neutral fallback. Scratch code blocks are
    stripped first, same as for frustration — punctuation and caps inside
    rendered code are not emotional signals.
    """
    if text is None or isinstance(text, float):
        return [config.EMOTION_FALLBACK], {}

    raw = _RE_CODE_BLOCK.sub(" ", str(text))
    norm = normalize_text(raw)
    labels = {}

    hits = matched_keywords(norm, config.CONFUSION_PHRASES)
    if hits:
        labels["Confusion"] = hits

    is_frust, why = detect_frustration(text)
    if is_frust:
        labels["Frustration"] = why

    hits = matched_keywords(norm, config.GRATITUDE_PHRASES)
    if hits:
        labels["Gratitude / Positive Reaction"] = hits

    if not labels:
        return [config.EMOTION_FALLBACK], {}
    return list(labels.keys()), labels


def has_at_least_n_replies(row,n):
    replies_cell = row.find("td", class_="tc2")

    if replies_cell is None:
        return False

    replies_text = replies_cell.get_text(strip=True)

    try:
        replies_count = int(replies_text)
    except ValueError:
        return False

    return replies_count >= n

def _parse_translate(transform):
    """
    Extract translate(x, y) values from SVG transform attributes.
    """
    if not transform:
        return 0.0, 0.0

    total_x = 0.0
    total_y = 0.0

    # Matches translate(x y) or translate(x, y)
    matches = re.finditer(
        r"translate\s*\(\s*([-\d.]+)(?:[ ,]+([-\d.]+))?",
        transform
    )

    for match in matches:
        total_x += float(match.group(1))
        total_y += float(match.group(2) or 0)

    return total_x, total_y


def _absolute_svg_position(tag):
    """
    Calculate approximate absolute x/y position of an SVG <text> tag.
    """
    x = float(tag.get("x", 0) or 0)
    y = float(tag.get("y", 0) or 0)

    dx, dy = _parse_translate(tag.get("transform", ""))
    x += dx
    y += dy

    parent = tag.parent

    while parent and isinstance(parent, Tag):
        dx, dy = _parse_translate(parent.get("transform", ""))
        x += dx
        y += dy

        if parent.name == "svg":
            break

        parent = parent.parent

    return x, y


def format_scratch_block(block, y_threshold=18, indent_size=2):
    """
    Convert a Scratch forum code block into readable text.

    Works with rendered Scratchblocks SVG.
    Falls back to normal text extraction if no SVG is found.
    """

    svg = block.find("svg")

    # Fallback if the block is not rendered as SVG
    if svg is None:
        return block.get_text("\n", strip=True)

    items = []

    for text_tag in svg.find_all("text"):
        text = text_tag.get_text(" ", strip=True)

        if not text:
            continue

        x, y = _absolute_svg_position(text_tag)

        items.append({
            "text": text,
            "x": x,
            "y": y
        })

    if not items:
        return block.get_text(" ", strip=True)

    # Sort by vertical position, then horizontal position
    items.sort(key=lambda item: (item["y"], item["x"]))

    lines = []

    for item in items:
        added = False

        for line in lines:
            if abs(line["y"] - item["y"]) <= y_threshold:
                line["items"].append(item)
                added = True
                break

        if not added:
            lines.append({
                "y": item["y"],
                "items": [item]
            })

    output_lines = []

    for line in lines:
        line_items = sorted(line["items"], key=lambda item: item["x"])

        min_x = min(item["x"] for item in line_items)

        # Rough indentation based on visual x position
        indent_level = max(0, int((min_x - 10) // 16))
        indent = " " * (indent_level * indent_size)

        line_text = " ".join(item["text"] for item in line_items)

        output_lines.append(indent + line_text)

    return "\n".join(output_lines)

def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(?<!\s)(https?://)", r" \1", text)
    return text.strip()


def extract_clean_post_text(post_body):
    # make a copy, so we don't destroy original soup
    post_copy = BeautifulSoup(str(post_body), "lxml")

    # replace Scratch code blocks with readable text
    for block in post_copy.find_all("pre", class_="blocks"):
        readable_code = format_scratch_block(block)
        block.replace_with(
            "\n[Scratch code]\n"
            + readable_code
            + "\n[/Scratch code]\n"
        )

    # remove quoted previous messages
    for quote in post_copy.find_all("blockquote"):
        quote.decompose()

    text = post_copy.get_text(" ", strip=True)
    return clean_text(text)