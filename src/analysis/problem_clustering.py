import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src import config
from src.analysis.commun_problems import problem_text


class EmbeddingUnavailableError(Exception):
    pass


def _content_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_clustering_corpus(posts_labeled):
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
    cache_path = _cache_path(model_name, cache_dir)
    cache = _load_cache(cache_path)

    hashes = [_content_hash(t) for t in texts]
    missing_hashes = sorted({h for h in hashes if h not in cache})

    if missing_hashes:
        print(f"embed_texts: loading model {model_name} (downloads on first run)...")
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
        print(f"embed_texts: encoding {len(missing_texts)} texts...")
        vectors = model.encode(missing_texts, show_progress_bar=False)
        for h, v in zip(missing_hashes, vectors):
            cache[h] = np.asarray(v, dtype=np.float32)
        _save_cache(cache_path, cache)
        print("embed_texts: done, cached to disk.")

    return np.stack([cache[h] for h in hashes])


def sweep_k(embeddings, k_values=None, random_state=config.PROBLEM_CLUSTER_RANDOM_STATE):
    if k_values is None:
        k_values = config.PROBLEM_CLUSTER_K_RANGE
    n = len(embeddings)
    if n < 3:
        return pd.DataFrame(columns=["k", "silhouette", "cluster_sizes"])

    candidates = sorted({min(max(k, 2), n - 1) for k in k_values})
    rows = []
    for i, k in enumerate(candidates, start=1):
        model = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
        labels = model.fit_predict(embeddings)
        sil = silhouette_score(embeddings, labels) if len(set(labels)) > 1 else float("nan")
        sizes = pd.Series(labels).value_counts().sort_index().tolist()
        rows.append({"k": k, "silhouette": round(float(sil), 3), "cluster_sizes": sizes})
        print(f"sweep_k: {i}/{len(candidates)} done (k={k}, silhouette={round(float(sil), 3)})")
    return pd.DataFrame(rows)


def representative_discussions(topic_ids, titles, texts, embeddings, labels, centers,
                               n=config.PROBLEM_CLUSTER_N_REPRESENTATIVES):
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
    payload = f"{sorted(int(t) for t in topic_ids)}|{k}|{model_name}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_cluster_label_sheet(path=None):
    path = Path(path or config.CLUSTER_LABELS_PATH)
    if not path.exists():
        return None
    return pd.read_csv(path, dtype=str).fillna("")


def write_cluster_label_sheet(reps, signature, out_path=None):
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
