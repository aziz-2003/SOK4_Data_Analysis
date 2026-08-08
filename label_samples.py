#!/usr/bin/env python
"""
Throwaway manual-labeling tool for data/validation_sample.csv.

Per sampled post it asks the per-post labels (reply-type, frustration). The
thread-level OUTCOME is asked at the END of each thread, AFTER printing the full
thread, because solved/unsolved is a whole-thread judgment — you can't make it
from the opening question alone.

Saves after every answer (so `q` to quit and resume later is safe) and deletes
ITSELF once all rows are fully labeled.

Run:   .venv/bin/python label_samples.py
"""

import os
import sys
import textwrap

import pandas as pd

CSV = "data/validation_sample.csv"
FULL = "data/labeled_posts.csv"  # full threads, for outcome context (optional)

REPLY_TYPES = [
    "Concrete Suggestion",
    "Explanation",
    "Clarification Question",
    "Encouragement / Positive Reaction",
    "Off-topic / Unclear",
]
OUTCOMES = ["solved", "unsolved", "unclear"]

LINE = "=" * 78


def _empty(v):
    return v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == ""


def ask_choice(prompt, options, allow_multi=False):
    """Return a '; '-joined string of chosen names, '' to skip, or None to quit."""
    menu = "  ".join(f"[{i+1}] {name}" for i, name in enumerate(options))
    while True:
        print(menu)
        hint = "numbers (space/comma separated)" if allow_multi else "a number"
        raw = input(f"{prompt} — enter {hint}, ENTER=skip, q=quit: ").strip()
        if raw == "":
            return ""
        if raw.lower() == "q":
            return None
        try:
            idxs = [int(x) for x in raw.replace(",", " ").split()]
            picked = [options[i - 1] for i in idxs if 1 <= i <= len(options)]
            if not picked:
                raise ValueError
            if not allow_multi:
                return picked[0]
            seen, out = set(), []
            for p in picked:
                if p not in seen:
                    seen.add(p); out.append(p)
            return "; ".join(out)
        except (ValueError, IndexError):
            print("  ! invalid — try again\n")


def ask_bool(prompt):
    """Return 'True'/'False', '' to skip, or None to quit."""
    while True:
        raw = input(f"{prompt} [y/n, ENTER=skip, q=quit]: ").strip().lower()
        if raw == "":
            return ""
        if raw == "q":
            return None
        if raw in {"y", "yes"}:
            return "True"
        if raw in {"n", "no"}:
            return "False"
        print("  ! please answer y or n")


def print_full_thread(full_df, tid):
    """Print the whole thread so the coder can judge the outcome."""
    if full_df is None:
        print("(full thread text unavailable — judge from the sampled posts above)")
        return
    thread = full_df[full_df["topic_id"].astype(str) == str(tid)].sort_values("post_order")
    print(f"\n--- FULL THREAD {tid} ({len(thread)} posts) "
          "-------------------------------------------")
    for _, r in thread.iterrows():
        tag = "OP*" if str(r.get("is_op_post")).lower() == "true" else "   "
        body = textwrap.shorten(str(r["post"]).replace("\n", " "), width=150,
                                placeholder=" …")
        print(f"  [{r['post_order']:>2}] {tag} {r['user']}: {body}")
    print("-" * 78)


def main():
    if not os.path.exists(CSV):
        sys.exit(f"Cannot find {CSV}. Run `python -m src.main analyze --sample` first.")

    df = pd.read_csv(CSV, dtype=str).fillna("")
    for col in ("gold_outcome", "gold_reply_types", "gold_frustration"):
        if col not in df.columns:
            df[col] = ""

    full_df = pd.read_csv(FULL, dtype=str).fillna("") if os.path.exists(FULL) else None

    # last sampled row index per thread -> where we ask the outcome
    last_idx_of_thread = {tid: sub.index[-1] for tid, sub in df.groupby("topic_id")}
    total = len(df)

    print(f"\n{LINE}\nManual labeling — {total} sampled posts. "
          f"Answers save automatically. Ctrl-C or 'q' to stop & resume later.\n{LINE}")

    quit_now = False
    for pos, (idx, row) in enumerate(df.iterrows(), start=1):
        if quit_now:
            break
        is_initial = str(row["is_initial_post"]).strip().lower() == "true"
        tid = row["topic_id"]
        is_last_of_thread = idx == last_idx_of_thread[tid]

        need_reply = (not is_initial) and _empty(row["gold_reply_types"])
        need_frust = _empty(row["gold_frustration"])
        need_outcome = is_last_of_thread and _empty(row["gold_outcome"])
        if not (need_reply or need_frust or need_outcome):
            continue

        # per-post questions
        if need_reply or need_frust:
            print(f"\n{LINE}\n[{pos}/{total}]  topic {tid}  |  post #{row['post_order']}  |  "
                  f"{'INITIAL POST' if is_initial else 'reply'}  |  user: {row['user']}\n{LINE}")
            print(textwrap.fill(str(row["post"]), width=78) or "(empty post)")
            print("-" * 78)
            if not is_initial:
                print(f"auto reply-types:  {row['auto_reply_types'] or '(none)'}")
            print(f"auto frustration:  {row['auto_frustration']}")
            print("-" * 78)

        if need_reply:
            ans = ask_choice("REPLY TYPE(S)", REPLY_TYPES, allow_multi=True)
            if ans is None:
                quit_now = True
            else:
                df.at[idx, "gold_reply_types"] = ans
                df.to_csv(CSV, index=False)

        if need_frust and not quit_now:
            ans = ask_bool("FRUSTRATION?")
            if ans is None:
                quit_now = True
            else:
                df.at[idx, "gold_frustration"] = ans
                df.to_csv(CSV, index=False)

        # thread-level outcome, asked once we've reached the thread's last post
        if need_outcome and not quit_now:
            print(f"\n{LINE}\nTHREAD {tid} — decide the OUTCOME now that you've seen it.")
            print_full_thread(full_df, tid)
            print(f"auto outcome: {row['auto_outcome_thread']}")
            ans = ask_choice(f"THREAD OUTCOME for topic {tid}", OUTCOMES)
            if ans is None:
                quit_now = True
            elif ans != "":
                df.loc[df["topic_id"] == tid, "gold_outcome"] = ans
                df.to_csv(CSV, index=False)

    df.to_csv(CSV, index=False)

    # fully labeled? (reply-types only required on replies)
    done = True
    for _, row in df.iterrows():
        is_initial = str(row["is_initial_post"]).strip().lower() == "true"
        if _empty(row["gold_outcome"]) or _empty(row["gold_frustration"]):
            done = False; break
        if not is_initial and _empty(row["gold_reply_types"]):
            done = False; break

    print(f"\n{LINE}")
    if done:
        print(f"All {total} rows labeled and saved to {CSV}.")
        print("Score the rules with:  "
              ".venv/bin/python -c \"from src.analysis.validation import "
              "compute_agreement as a; print(a())\"")
        try:
            os.remove(__file__)
            print("Deleted this program (label_samples.py). Done.")
        except OSError as e:
            print(f"(Could not self-delete: {e} — remove label_samples.py manually.)")
    else:
        print(f"Progress saved to {CSV}. Re-run to resume where you left off "
              "(labeled rows are skipped).")
    print(LINE)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Progress is saved — re-run to resume.")
