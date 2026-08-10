# Data_Analysis_SO4K

Data analysis project for the Scratch forum (#stackoverflow4kids).

This branch (`omar`) turns the repository from a pair of scrapers into a complete,
end-to-end research pipeline: it collects threads from the Scratch *Help with
Scripts* forum, labels every thread and every post with rule-based labelers,
correlates those labels with how the thread ended, and writes out tables,
figures and a manual-validation sheet. Three notebooks present the answers to
the paper's three research questions.

---

## 1. Research questions

| RQ | Question | Where it is answered |
|----|----------|----------------------|
| **RQ1** | Which programming problems do children ask about most often, and how do those problem types differ in reply volume and solved rate? | `src/analysis/commun_problems.py`, `notebooks/01_common_problems.ipynb` |
| **RQ2** | What kinds of replies do children give each other, and which kinds go with a higher solved rate? | `src/analysis/interaction_analysis.py`, `notebooks/02_interaction_outcomes.ipynb` |
| **RQ3** | Which emotional expressions appear in the threads, and how do they differ between solved and unsolved discussions? | `src/analysis/emotion_detection.py`, `notebooks/03_emotion_detection.ipynb` |

---

## 2. How to run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# stage 1 — collect (writes data/topics.csv + data/each_topic.csv)
.venv/bin/python -m src.main scrape --max-topics 100

# stage 2 — label, analyse, plot, export the validation sheet
.venv/bin/python -m src.main analyze

# small-batch variants for development
.venv/bin/python -m src.main scrape  --max-topics 8 --sample
.venv/bin/python -m src.main analyze --sample

# optional: hand reply-type labeling to Claude Haiku 4.5 instead of the rules
ANTHROPIC_API_KEY=... .venv/bin/python -m src.main analyze --reply-labeler llm
```

`analyze` prints every correlation table, writes `data/labeled_posts.csv` and
`data/thread_features.csv`, saves eight figures under `data/results/`, and
prints rule-vs-manual agreement.

Manual coding of the validation sheet is done with the standalone
`label_samples.py`, which walks a coder through the sampled posts, asks the
thread-level outcome after printing the whole thread, saves after every answer,
and deletes itself once the sheet is fully coded.

Note: `data/` is gitignored, so a fresh clone has to re-scrape before
`analyze` will run.

---

## 3. Pipeline architecture

```
scrape ──> topics_scraper.py      thread rows from /discuss/7  (min_replies=5)
       └─> each_topic_scraper.py  every post of every thread, page by page
                │
                ▼
analyze ──> preprocessing/clean_posts.py    tidy post frame, dedup, URL strip,
                │                           is_initial_post / is_op_post flags
                ├─> commun_problems.py      RQ1: problem topic + request type   (per thread)
                ├─> outcome_labeling.py     solved / unsolved / unclear         (per thread)
                ├─> interaction_analysis.py RQ2: reply types                    (per reply)
                ├─> emotion_detection.py    RQ3: emotions + frustration         (per post)
                │
                ▼
            pipeline.py             joins everything into thread_features.csv
                ├─> correlation_analysis.py  11 summary tables + Wilson CIs
                ├─> plots.py                 8 PNG figures
                └─> validation.py            gold-label sheet + agreement scores
```

Every rule — every phrase list, keyword set, regex and threshold — lives in one
place, `src/config.py`, with the reasoning for each choice written next to it.
The labelers themselves contain only matching logic. That is what makes a
single label family swappable for an LLM pass without touching the analysis
code, which is exactly how `reply_type_llm.py` plugs in.

---

## 4. The label sets

**Problem topics (RQ1, multi-label, 13 + fallback).** Nine are the block-palette
names children read in the editor every day — Motion, Looks, Sound, Events,
Control, Sensing, Operators, Variables, My Blocks — plus four the corpus needs
but the palette has no name for: Clones, Saving progress, Project runs slow,
Scratch website problems. Fallback: *Other / Unclear*. Naming them after the
palette rather than after software-engineering concepts is deliberate: the study
wants children's difficulties as children state them, and a taxonomy of "control
flow" and "API questions" would put the adult framing straight back in.

**Request types (RQ1).** Debugging Problem, Question About Blocks, Project
Feedback, General Help Request (also the fallback).

**Thread outcome.** solved / unsolved / unclear, from confirmation phrases in
the replies. Two rules matter: the original poster's confirmation outweighs
anyone else's, and the *last* signal wins, so an early "that worked" followed by
"it still doesn't work" ends up unsolved. A bare "thanks" is deliberately not a
solved signal — gratitude without confirmation is the study's known false
positive.

**Reply types (RQ2, multi-label, 6).** The paper's five — Concrete Suggestion,
Explanation, Clarification Question, Encouragement / Positive Reaction,
Off-topic / Unclear — plus a sixth, **OP Follow-up**, assigned structurally
rather than by phrase (see §6).

**Emotions (RQ3, multi-label, 4).** Confusion, Frustration, Gratitude /
Positive Reaction, and Unclear / Neutral as the fallback. Applied to every post,
then counted per thread, which is the aggregation the paper actually uses.
Frustration additionally fires on repeated punctuation (`???`, `!!!`), letter
elongation and caps-lock shouting, not only on phrases.

---

## 5. What the corpus says

100 threads, 1,014 posts, 914 replies, mean 9.1 replies per thread.
Outcomes: **23 solved, 18 unsolved, 59 unclear**.

**RQ1 — most common problem types** (multi-label, so rows overlap):

| Problem topic | Threads | Solved rate | 95% CI | Mean replies |
|---|---|---|---|---|
| Motion | 32 | 0.28 | [0.16, 0.45] | 8.3 |
| Looks | 28 | 0.18 | [0.08, 0.36] | 7.3 |
| Sensing | 20 | 0.25 | [0.11, 0.47] | 8.4 |
| Variables | 18 | 0.17 | [0.06, 0.39] | 9.6 |
| Control | 17 | 0.18 | [0.06, 0.41] | 8.2 |
| Events | 16 | 0.25 | [0.10, 0.49] | 7.8 |
| Operators | 15 | 0.13 | [0.04, 0.38] | 8.3 |
| Scratch website problems | 14 | 0.07 | [0.01, 0.32] | 7.4 |
| Clones | 12 | 0.50 | [0.25, 0.75] | 8.7 |
| Saving progress | 8 | 0.25 | [0.07, 0.59] | 12.4 |
| My Blocks | 7 | 0.43 | [0.16, 0.75] | 16.1 |
| Project runs slow | 7 | 0.29 | [0.08, 0.64] | 7.4 |
| Sound | 6 | 0.50 | [0.19, 0.81] | 13.3 |

The pattern the study is after — much discussion, little resolution — shows up
in *Scratch website problems* (lowest solved rate, highest unsolved rate at
0.36) and in *My Blocks* / *Saving progress*, which draw the most replies per
thread. Every confidence interval is wide; at 6–32 threads per group these are
directions, not effects.

**RQ2 — reply types** (914 replies): Concrete Suggestion 361, OP Follow-up 290,
Off-topic / Unclear 224, Clarification Question 112, Explanation 89,
Encouragement 46.

| Reply type present in thread | Threads | Solved | Unsolved | Unclear |
|---|---|---|---|---|
| Encouragement / Positive Reaction | 34 | 0.32 | 0.15 | 0.53 |
| Explanation | 54 | 0.30 | 0.22 | 0.48 |
| Concrete Suggestion | 94 | 0.25 | 0.18 | 0.57 |
| OP Follow-up | 96 | 0.24 | 0.19 | 0.57 |
| Off-topic / Unclear | 80 | 0.20 | 0.18 | 0.63 |
| Clarification Question | 62 | 0.16 | 0.27 | 0.57 |

Threads containing an explanation or an encouraging reply end solved more often
than threads that only get suggestions; threads needing clarification questions
end unsolved most often (0.27) — consistent with the question having been
unclear to begin with. Unsolved threads are also the longest (mean 12.2 replies
vs 8.9 for solved), so more discussion is not more resolution.

**RQ3 — emotions** (share of threads showing at least one signal):

| Emotion | Solved | Unsolved | Unclear |
|---|---|---|---|
| Confusion | 0.74 | 0.89 | 0.63 |
| Frustration | 0.39 | 0.78 | 0.29 |
| Gratitude / Positive | 0.74 | 0.67 | 0.49 |

Frustration is the clearest signal in the corpus: it appears in 78% of unsolved
threads against 39% of solved ones. Gratitude leans the other way. Presence is
reported alongside raw counts because unsolved threads are longer and would
otherwise accumulate more of every signal by length alone.

---

## 6. Design decisions worth knowing

**A sixth reply-type label, applied structurally.** 32% of replies are the
asker talking back — clarifying, reporting whether a fix worked, posting their
browser version. Those posts carry no support type because they are not
support, and folding them into *Off-topic / Unclear* both inflated that
category and hid a real feature of how children use the forum. `OP Follow-up`
is therefore assigned by *who wrote the post* (`is_op_post`), not by wording,
and it is additive: an asker who also answers keeps their support label. It
answers "who is speaking", not "what help was given" — which is why sitting it
next to the paper's five is defensible rather than a taxonomy violation. Its
share is flat across outcomes (0.26 / 0.27 / 0.26), so it is noise to outcome
prediction, not a predictor — a null result worth stating.

**The fallback rate went 67% → 44% → 24.5%** across three rounds of rule work:
first two structural rules (a reply containing a Scratch script is concrete
help whatever its prose says; an otherwise-unmatched reply with a question mark
is a clarification question), then strong clarification phrases that fire
without a "?", then the OP Follow-up split. What is left is 224 replies:
54 are three words or fewer (genuine "+1"/"same" noise), the rest are mostly
conversational or non-English.

**Three data-quality bugs found and fixed.** `post_order` was being reset on
every page of a paginated thread, which gave every page its own post 1 — that
duplicated threads downstream and scrambled the conversation order the outcome
labeler depends on. Sorting posts by `topic_id` alone used pandas' unstable
quicksort and shuffled posts *within* threads. And initial-post detection
compared against the per-thread minimum `post_order`, flagging one row per page;
it now selects a single first row per thread, which cannot duplicate even if
`post_order` is ever non-unique again.

**Wilson score confidence intervals** on every solved rate. With 6–32 threads
per group, "Clones is 50% solved" is 6 threads out of 12, and a bare percentage
invites reading that as a finding. Wilson rather than the normal approximation
because it stays inside [0, 1] at these sample sizes; no scipy needed.

**Preprocessing follows the paper's §3.2** — URLs stripped (they add no topical
or emotional signal and otherwise dominate the term counts), whitespace
normalized, empty posts dropped. One- and two-word posts are deliberately
*kept*: "thanks", "Nice!", "bump" are short but carry exactly the outcome and
emotion signal the labelers look for.

**An LLM labeler is wired in but not used for the reported numbers.**
`reply_type_llm.py` is a drop-in replacement for the rule-based reply-type
labeler using Claude Haiku 4.5 with structured outputs (one boolean per label,
so every label is explicitly decided and nothing needs parsing), a cached system
prompt, and a Batch API path for the full corpus. It exists because
Clarification Question and Encouragement are semantic judgments that keywords
reach poorly. Everything reported above is rule-based and therefore fully
deterministic and auditable.

---

## 7. Validation

`analyze` exports `data/validation_sample.csv` — 40 replies and 10 initial
posts, over-weighting replies because reply-type is the noisiest labeler — with
blank `gold_*` columns for a human coder, and refuses to overwrite a sheet that
already contains manual coding. Current agreement against the coded sheet:

| Task | n | Score |
|---|---|---|
| Outcome (thread-level) | 45 | accuracy **1.00** |
| Frustration (binary) | 44 | accuracy **0.96** |
| Reply type (multi-label) | 40 | micro-F1 **0.60** (P 0.63 / R 0.57, exact match 0.45) |

Outcome and frustration labeling are solid. Reply type is where the rules
struggle, which is the honest result and the reason the LLM path exists.

---

## 8. Stated limitations

These are properties of the study design, documented in the code and in the
notebooks' *Notes on validity* sections rather than left implicit:

- **Sampling threshold.** Only threads with ≥5 replies are collected, because
  RQ2 is about the support children give each other and an unanswered thread
  contains none. The consequence is real: reply counts are truncated from below
  so per-topic differences are compressed, threads nobody answered are absent
  entirely (the corpus cannot say which problems get *ignored*), and solved
  rates sit above the forum's true rate. `min_replies` is a parameter, so an
  unfiltered sample is one argument away.
- **Corpus size.** 100 threads from one subforum over a recent window. Group
  denominators are small; every rate is reported with a CI for that reason.
- **Rule-based labeling** is transparent and reproducible but shallow — it
  matches phrasing, not meaning.
- **59 of 100 threads are `unclear`.** Children frequently stop replying once
  their problem is fixed, so the absence of a confirmation phrase is not
  evidence the problem went unsolved.

---

## 9. Open items

The three research questions are implemented end to end, all three notebooks
execute cleanly on the full corpus, and both CLI stages run. Two things are not
finished:

1. **The agreement scores in §7 are computed against a stale snapshot.** The
   `auto_*` columns were frozen into `validation_sample.csv` when the sheet was
   exported, and the labeler has changed since (structural rules, then OP
   Follow-up). 6 of the 40 gold replies now get different rule labels, and no
   gold label uses `OP Follow-up` at all. Getting a clean score needs the auto
   columns refreshed in place — and, for the sixth label, those 40 replies
   re-coded.
2. **Inter-coder reliability was never measured.** `validation.py` supports it
   (two coders fill a copy each, agreement between them is the reliability
   figure), but only one coder has coded the sheet, so the number reported is
   rules-vs-one-human, not human-vs-human.

---

## 10. Commits on this branch

| Commit | What it added |
|---|---|
| `d8ad8a3` | Rule-based labeling pipeline: outcome, reply type, emotion + correlation analysis |
| `e1941dc` | RQ1 common-problems analysis: topic labeling, solved rate, reply volume |
| `6a4d63d` | Thread-duplication fix, four-label RQ3 emotions, higher RQ2 recall, Wilson CIs |
| `aae6a24` | Kept the 5-reply sampling threshold, documented as a stated limitation |
| `5000cea` | OP Follow-up reply type: separates the asker's replies from support |

Created by Claude 
