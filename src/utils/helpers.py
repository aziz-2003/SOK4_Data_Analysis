import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from bs4 import BeautifulSoup, Tag

# ---------------------------------------------------------------------------
# Text normalization + rule-matching helpers (shared by all labelers)
# ---------------------------------------------------------------------------

# Curly quotes / dashes that show up in scraped forum text -> ASCII equivalents.
_PUNCT_MAP = {
    "’": "'", "‘": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "…": "...",
}
_PUNCT_RE = re.compile("|".join(re.escape(k) for k in _PUNCT_MAP))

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


# ---------------------------------------------------------------------------
# LLM-labeler shared plumbing (outcome_labeling.py, emotion_detection.py,
# reply_type_llm.py): a per-thread transcript builder and a content-hash JSON
# cache, factored out here so the three LLM passes don't each reimplement them.
# ---------------------------------------------------------------------------

def build_thread_transcript(thread_posts):
    """Title + initial post + every reply, chronological, each reply tagged
    by who wrote it. The full view an LLM gets of a thread — it applies the
    OP-priority / last-signal-wins style reasoning itself from this text.
    """
    posts = thread_posts.sort_values("post_order")
    initial = posts[posts["is_initial_post"]].iloc[0]
    replies = posts[~posts["is_initial_post"]]

    lines = [f"Thread title: {initial.get('title')}", "",
             f"[OP - initial post] {initial.get('post')}", ""]
    for _, row in replies.iterrows():
        tag = "[OP - reply]" if bool(row.get("is_op_post", False)) else "[another user]"
        lines.append(f"{tag} {row['post']}")
    return "\n".join(lines)


def content_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_json_cache(path):
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_json_cache(path, cache):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2), encoding="utf-8")


_groq_client = None
_groq_client_lock = threading.Lock()


def get_groq_client(feature_description):
    """Lazily construct one Groq client (reused across calls, including
    concurrently from parallel_cached_map's worker threads — the lock only
    guards first-time construction, not each request), raising a clear
    RuntimeError if GROQ_API_KEY isn't set. `feature_description`
    customizes the error message, e.g. "Outcome labeling"."""
    global _groq_client
    if _groq_client is None:
        with _groq_client_lock:
            if _groq_client is None:  # re-check: another thread may have won the race
                import os

                if not os.environ.get("GROQ_API_KEY"):
                    raise RuntimeError(
                        f"GROQ_API_KEY is not set. {feature_description} runs on an "
                        f"LLM (Groq) — get a free key at console.groq.com and run "
                        f"e.g. `GROQ_API_KEY=... python -m src.main analyze`."
                    )
                from groq import Groq
                _groq_client = Groq()
    return _groq_client


def parallel_map(fn, items, max_workers=5):
    """Run fn(item) for every item concurrently via a thread pool — these
    are I/O-bound HTTP calls (waiting on Groq), not CPU-bound, so threading
    helps despite the GIL. Returns results in the same order as `items`
    (ThreadPoolExecutor.map already guarantees this); an exception from any
    single call propagates when its result is consumed, same as it would
    have serially.
    """
    if not items:
        return []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(fn, items))


def parallel_cached_map(fetch_fn, items, key_fn, cache_path, max_workers=5):
    """Content-hash-cached version of parallel_map: only cache MISSES are
    sent to fetch_fn (in parallel); cache HITS are returned straight from
    disk. Returns one result per item, in input order.

    The cache is loaded once, updated in memory as parallel results come
    back, and saved once at the end — never read-modify-write per item.
    That matters here specifically because concurrent writers doing their
    own load-then-save would silently lose each other's entries (thread A
    loads the cache, thread B loads the same snapshot, both add their own
    entry and save — whichever saves last wins, dropping the other's write).
    Batching the cache I/O around the parallel section avoids that race
    entirely rather than needing a lock around every entry.
    """
    cache = load_json_cache(cache_path)
    keys = [content_hash(key_fn(item)) for item in items]
    missing_keys = sorted({k for k in keys if k not in cache})

    if missing_keys:
        key_to_item = {}
        for k, item in zip(keys, items):
            key_to_item.setdefault(k, item)
        missing_items = [key_to_item[k] for k in missing_keys]

        results = parallel_map(fetch_fn, missing_items, max_workers=max_workers)
        for k, res in zip(missing_keys, results):
            cache[k] = res
        save_json_cache(cache_path, cache)

    return [cache[k] for k in keys]


def call_groq_json(model, system_prompt, user_content, schema_model,
                    max_completion_tokens, feature_description,
                    retries=5, rate_limit_retries=40):
    """Call Groq with JSON-object structured output.

    Uses loose `json_object` mode, not strict `json_schema` mode: strict
    mode is only supported by Groq's gpt-oss reasoning models, which spend
    ~1000+ hidden reasoning tokens per call — fine for a handful of calls,
    but it burns through the free-tier TPM budget almost immediately at
    real corpus sizes (300 topics x ~9 replies each). Every system prompt
    using this function explicitly says "Respond with a JSON object..." so
    json_object mode has what it needs; schema_model.model_validate_json
    below still catches a malformed response (missing/wrong-type fields)
    and the retry loop covers it, so this isn't unchecked — the schema is
    verified client-side, just not enforced server-side.

    Rate-limit (429) failures get a much larger retry budget
    (rate_limit_retries) than other failures (retries): running
    parallel_cached_map workers against a free-tier tokens-per-minute
    budget means hitting the ceiling partway through a large batch is
    routine, not an edge case (confirmed empirically with both a
    reasoning model and a plain one — the account's TPM budget is the
    hard constraint, not the model), and it's guaranteed-recoverable by
    waiting, unlike a genuinely malformed generation. Each wait honors
    Groq's own suggested retry time (see _backoff_seconds) plus jitter, so
    concurrent workers that all get rate-limited together don't then all
    retry in lockstep and collide again.
    Returns a parsed instance of `schema_model` (a pydantic BaseModel).
    """
    import random
    import time

    from groq import RateLimitError

    client = get_groq_client(feature_description)

    rate_limit_hits = 0
    generation_failures = 0
    while True:
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=0,
                max_completion_tokens=max_completion_tokens,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
            )
            return schema_model.model_validate_json(response.choices[0].message.content)
        except RateLimitError as exc:
            rate_limit_hits += 1
            if rate_limit_hits > rate_limit_retries:
                raise
            time.sleep(_backoff_seconds(exc) + random.uniform(0, 1))
        except Exception as exc:
            generation_failures += 1
            if generation_failures > retries:
                raise
            time.sleep(_backoff_seconds(exc) + random.uniform(0, 1))


def _backoff_seconds(exc):
    """How long to wait before retrying a failed Groq call. Rate-limit
    (429) errors carry Groq's own suggested wait — either a Retry-After
    response header or embedded in the error message ("Please try again in
    1.2675s") — honor that plus a safety margin rather than guessing;
    parallel_cached_map workers hit this routinely on the free-tier
    tokens-per-minute budget, not just as a rare edge case, so getting the
    wait right (not just "some" wait) matters for not wasting retries.
    Other failures (occasional empty/invalid generation) get a short fixed
    pause instead.
    """
    response = getattr(exc, "response", None)
    if response is not None:
        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                return float(retry_after) + 0.5
            except ValueError:
                pass
    match = re.search(r"try again in ([\d.]+)s", str(exc))
    if match:
        return float(match.group(1)) + 0.5
    return 1.5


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
