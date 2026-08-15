"""
Common-problem discovery via semantic clustering (project documentation Priority 1).

Complements, not replaces, the keyword-based "Scratch concept" categories in
commun_problems.py. Pipeline: title + initial post -> embeddings -> KMeans ->
representative discussions -> human-assigned label. Only ever touches
topic_id/title/post — never outcome, reply_types, or frustration, which is
what keeps this leak-free (project documentation section 25): build_clustering_corpus is
the sole entry point that reads the full labeled-posts frame, and it
immediately projects down to a three-column frame before anything else in
this module runs.

Cluster identity is not stable across re-scrapes (new/removed threads shift
KMeans' geometry and arbitrary cluster indexing), so the human-assigned
labels in data/cluster_labels.csv are keyed to a corpus+k+model signature and
reset (not silently carried over) whenever that signature changes.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src import config
from src.analysis.commun_problems import problem_text


class EmbeddingUnavailableError(Exception):
    """Raised when the embedding model can't be loaded (e.g. no internet on
    first run, or sentence-transformers isn't installed)."""


def _content_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_clustering_corpus(posts_labeled):
    """One row per thread: topic_id, title, clustering_text.

    clustering_text is title + initial post only (via commun_problems's
    problem_text, reused rather than reimplemented). This is the only
    function in the module that reads the full labeled-posts frame; every
    other function here only ever sees this narrow projection, a list of
    strings, or an embedding array — so outcome/reply-type/frustration
    columns have no path into the clustering input.
    """
    initials = posts_labeled[posts_labeled["is_initial_post"]].copy()
    initials["clustering_text"] = initials.apply(
        lambda row: problem_text(row.get("title"), row.get("post")), axis=1
    )
    return (
        initials[["topic_id", "title", "clustering_text"]]
        .sort_values("topic_id")
        .reset_index(drop=True)
    )


def _cache_path(model_name, cache_dir):
    safe_name = model_name.replace("/", "__")
    return Path(cache_dir) / f"{safe_name}.npz"


def _load_cache(path):
    if not path.exists():
        return {}
    data = np.load(path)
    return dict(zip(data["hashes"].tolist(), data["vectors"]))


def _save_cache(path, cache):
    if not cache:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    hashes = np.array(list(cache.keys()), dtype="<U64")
    vectors = np.stack(list(cache.values())).astype(np.float32)
    np.savez_compressed(path, hashes=hashes, vectors=vectors)


def embed_texts(texts, model_name=config.EMBEDDING_MODEL_NAME,
                 cache_dir=config.EMBEDDING_CACHE_DIR):
    """Embed each text with a SentenceTransformer, caching by content hash
    (not by topic_id, which is reassigned on every re-scrape).

    Raises EmbeddingUnavailableError if the model can't be loaded, so callers
    can degrade gracefully instead of crashing the pipeline.
    """
    cache_path = _cache_path(model_name, cache_dir)
    cache = _load_cache(cache_path)

    hashes = [_content_hash(t) for t in texts]
    missing_hashes = sorted({h for h in hashes if h not in cache})

    if missing_hashes:
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name)
        except Exception as exc:
            raise EmbeddingUnavailableError(
                f"could not load embedding model {model_name!r}: {exc}"
            ) from exc

        hash_to_text = {}
        for h, t in zip(hashes, texts):
            hash_to_text.setdefault(h, t)
        missing_texts = [hash_to_text[h] for h in missing_hashes]
        vectors = model.encode(missing_texts, show_progress_bar=False)
        for h, v in zip(missing_hashes, vectors):
            cache[h] = np.asarray(v, dtype=np.float32)
        _save_cache(cache_path, cache)

    return np.stack([cache[h] for h in hashes])


def sweep_k(embeddings, k_values=None, random_state=config.PROBLEM_CLUSTER_RANDOM_STATE):
    """For each candidate k, fit KMeans and report silhouette + cluster
    sizes. Does NOT pick a "best" k — project documentation explicitly forbids choosing k
    by argmax(silhouette) alone; that judgment call, informed by this report
    plus representative_discussions, belongs to a human.
    """
    if k_values is None:
        k_values = config.PROBLEM_CLUSTER_K_RANGE
    n = len(embeddings)
    if n < 3:
        return pd.DataFrame(columns=["k", "silhouette", "cluster_sizes"])

    candidates = sorted({min(max(k, 2), n - 1) for k in k_values})
    rows = []
    for k in candidates:
        model = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
        labels = model.fit_predict(embeddings)
        sil = silhouette_score(embeddings, labels) if len(set(labels)) > 1 else float("nan")
        sizes = pd.Series(labels).value_counts().sort_index().tolist()
        rows.append({"k": k, "silhouette": round(float(sil), 3), "cluster_sizes": sizes})
    return pd.DataFrame(rows)


def representative_discussions(topic_ids, titles, texts, embeddings, labels, centers,
                               n=config.PROBLEM_CLUSTER_N_REPRESENTATIVES):
    """Per cluster, the n discussions closest to that cluster's centroid —
    the artifact a human reads to judge semantic coherence and assign a
    label."""
    topic_ids = list(topic_ids)
    titles = list(titles)
    texts = list(texts)
    labels = np.asarray(labels)

    rows = []
    for cid in sorted(set(labels.tolist())):
        idx = np.where(labels == cid)[0]
        dists = np.linalg.norm(embeddings[idx] - centers[cid], axis=1)
        order = idx[np.argsort(dists)][:n]
        rows.append({
            "cluster_id": int(cid),
            "cluster_size": int(len(idx)),
            "representative_topic_ids": [topic_ids[i] for i in order],
            "representative_titles": [titles[i] for i in order],
            "representative_texts": [texts[i] for i in order],
        })
    return pd.DataFrame(rows).sort_values("cluster_id").reset_index(drop=True)


def cluster_signature(topic_ids, k, model_name):
    """Hash of the corpus + k + model. The staleness key for the hand-written
    label sheet: if any of these change, cluster N no longer refers to the
    same population of threads, so old labels must not carry over silently.
    """
    payload = f"{sorted(int(t) for t in topic_ids)}|{k}|{model_name}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_cluster_label_sheet(path=None):
    """Return the hand-labeled cluster sheet, or None if it doesn't exist
    yet."""
    path = Path(path or config.CLUSTER_LABELS_PATH)
    if not path.exists():
        return None
    return pd.read_csv(path, dtype=str).fillna("")


def write_cluster_label_sheet(reps, signature, out_path=None):
    """Refresh-or-no-op: if the sheet already matches this exact
    corpus+k+model signature, leave it untouched (so hand-written labels
    survive a repeat run); otherwise regenerate it from scratch with blank
    labels, since carrying old label text across a signature change would
    misleadingly imply cluster N means the same thing it used to.
    """
    path = Path(out_path or config.CLUSTER_LABELS_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)

    existing = read_cluster_label_sheet(path)
    if existing is not None and len(existing) and (existing["corpus_signature"] == signature).all():
        labeled = existing["problem_label"].astype(str).str.strip().ne("").sum()
        print(f"{path}: cluster labels already up to date "
              f"({labeled}/{len(existing)} clusters labeled)")
        return str(path)

    if existing is not None and len(existing):
        print(f"{path}: corpus/k/model changed since the labels were written — "
              f"resetting to blank. Re-label after reading representative_texts.")

    sheet = reps.copy()
    sheet["problem_label"] = ""
    sheet["corpus_signature"] = signature
    for col in ("representative_topic_ids", "representative_titles", "representative_texts"):
        sheet[col] = sheet[col].apply(lambda v: "; ".join(str(x) for x in v))
    sheet.to_csv(path, index=False)
    print(f"wrote {path} — fill in problem_label per cluster after reading representative_texts")
    return str(path)


def cluster_all_problems(posts_labeled, k=None):
    """One row per thread: topic_id, cluster_id, problem_label.

    The clustering equivalent of commun_problems.label_all_problems. Falls
    back to cluster_id=-1 / PROBLEM_CLUSTER_INSUFFICIENT_DATA_LABEL when
    there isn't enough data or the embedding model isn't available, so
    `analyze` always completes rather than crashing on a missing model
    download or a too-small corpus.
    """
    corpus = build_clustering_corpus(posts_labeled)

    def _placeholder():
        return pd.DataFrame({
            "topic_id": corpus["topic_id"],
            "cluster_id": -1,
            "problem_label": config.PROBLEM_CLUSTER_INSUFFICIENT_DATA_LABEL,
        })

    if len(corpus) < config.PROBLEM_CLUSTER_MIN_THREADS:
        print(f"problem clustering: only {len(corpus)} threads (< "
              f"{config.PROBLEM_CLUSTER_MIN_THREADS}) — skipping; every thread "
              f"labeled '{config.PROBLEM_CLUSTER_INSUFFICIENT_DATA_LABEL}'.")
        return _placeholder()

    try:
        embeddings = embed_texts(corpus["clustering_text"].tolist())
    except EmbeddingUnavailableError as exc:
        print(f"problem clustering: embedding model unavailable ({exc}) — "
              f"skipping. Run `python -m src.main cluster-inspect` once with "
              f"internet access to download it.")
        return _placeholder()

    k = k or config.PROBLEM_CLUSTER_K
    k = min(max(k, 2), len(corpus) - 1)
    model = KMeans(n_clusters=k, random_state=config.PROBLEM_CLUSTER_RANDOM_STATE, n_init="auto")
    labels = model.fit_predict(embeddings)

    reps = representative_discussions(
        corpus["topic_id"], corpus["title"], corpus["clustering_text"],
        embeddings, labels, model.cluster_centers_,
    )
    sig = cluster_signature(corpus["topic_id"], k, config.EMBEDDING_MODEL_NAME)
    write_cluster_label_sheet(reps, sig)
    label_sheet = read_cluster_label_sheet()

    label_map = {}
    if label_sheet is not None and len(label_sheet) and (label_sheet["corpus_signature"] == sig).all():
        for _, row in label_sheet.iterrows():
            label = row["problem_label"].strip()
            if label:
                label_map[int(row["cluster_id"])] = label

    problem_labels = [
        label_map.get(int(c), config.CLUSTER_LABEL_PLACEHOLDER.format(cluster_id=int(c)))
        for c in labels
    ]
    return pd.DataFrame({
        "topic_id": corpus["topic_id"].to_numpy(),
        "cluster_id": labels,
        "problem_label": problem_labels,
    })


if __name__ == "__main__":
    from src.preprocessing.clean_posts import load_structured_posts

    posts = load_structured_posts("data/sample_topics.csv", "data/sample_each_topic.csv")
    clusters = cluster_all_problems(posts)
    print("threads:", len(clusters))
    print(clusters["problem_label"].value_counts())
