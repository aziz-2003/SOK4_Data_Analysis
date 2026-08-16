import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

from bs4 import BeautifulSoup, Tag

_PUNCT_MAP = {
    "’": "'", "‘": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "…": "...",
}
_PUNCT_RE = re.compile("|".join(re.escape(k) for k in _PUNCT_MAP))

_RE_WORD = re.compile(r"[a-z]+(?:'[a-z]+)*")


def normalize_text(text):
    if text is None or (isinstance(text, float)):
        return ""
    text = _PUNCT_RE.sub(lambda m: _PUNCT_MAP[m.group()], str(text))
    return text.lower()


def matched_phrases(normalized_text, phrases):
    return [p for p in phrases if p in normalized_text]


@lru_cache(maxsize=None)
def _keyword_re(keyword):
    return re.compile(r"\b" + re.escape(keyword) + r"\b")


def matched_keywords(normalized_text, keywords):
    return [k for k in keywords if _keyword_re(k).search(normalized_text)]


def tokenize_words(normalized_text, min_len=1, stopwords=frozenset()):
    tokens = _RE_WORD.findall(normalized_text)
    out = []
    for tok in tokens:
        bare = tok.replace("'", "")
        if len(bare) < min_len or bare in stopwords or tok in stopwords:
            continue
        out.append(tok)
    return out


def build_thread_transcript(thread_posts):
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
    global _groq_client
    if _groq_client is None:
        with _groq_client_lock:
            if _groq_client is None:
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
    if not items:
        return []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(fn, items))


def parallel_cached_map(fetch_fn, items, key_fn, cache_path, max_workers=5,
                        save_every=10, progress=True):
    cache = load_json_cache(cache_path)
    keys = [content_hash(key_fn(item)) for item in items]
    missing_keys = sorted({k for k in keys if k not in cache})

    if not missing_keys:
        return [cache[k] for k in keys]

    key_to_item = {}
    for k, item in zip(keys, items):
        key_to_item.setdefault(k, item)

    total = len(missing_keys)
    if progress:
        print(f"{cache_path}: {len(cache)} cached, {total} to fetch", flush=True)

    lock = threading.Lock()
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(fetch_fn, key_to_item[k]): k for k in missing_keys
        }
        try:
            for future in as_completed(futures):
                key = futures[future]
                result = future.result()
                with lock:
                    cache[key] = result
                    done += 1
                    if done % save_every == 0:
                        save_json_cache(cache_path, cache)
                        if progress:
                            print(f"  {done}/{total} labeled", flush=True)
        except BaseException:
            for pending in futures:
                pending.cancel()
            with lock:
                save_json_cache(cache_path, cache)
            if progress:
                print(f"  interrupted after {done}/{total} — progress saved to "
                      f"{cache_path}, rerun to resume", flush=True)
            raise
        finally:
            with lock:
                save_json_cache(cache_path, cache)

    if progress and done % save_every:
        print(f"  {done}/{total} labeled", flush=True)
    return [cache[k] for k in keys]


def call_groq_json(model, system_prompt, user_content, schema_model,
                    max_completion_tokens, feature_description,
                    retries=5, rate_limit_retries=40):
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
    if not transform:
        return 0.0, 0.0

    total_x = 0.0
    total_y = 0.0

    matches = re.finditer(
        r"translate\s*\(\s*([-\d.]+)(?:[ ,]+([-\d.]+))?",
        transform
    )

    for match in matches:
        total_x += float(match.group(1))
        total_y += float(match.group(2) or 0)

    return total_x, total_y


def _absolute_svg_position(tag):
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
    svg = block.find("svg")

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
    post_copy = BeautifulSoup(str(post_body), "lxml")

    for block in post_copy.find_all("pre", class_="blocks"):
        readable_code = format_scratch_block(block)
        block.replace_with(
            "\n[Scratch code]\n"
            + readable_code
            + "\n[/Scratch code]\n"
        )

    for quote in post_copy.find_all("blockquote"):
        quote.decompose()

    text = post_copy.get_text(" ", strip=True)
    return clean_text(text)
