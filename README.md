# Data_Analysis_SO4K

## Setup

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Outcome, reply-type, and emotion labeling run on an LLM (Groq, free tier).
Get a free key at console.groq.com and set it before running `analyze` or
`cluster-inspect`:

```bash
# Windows PowerShell
$env:GROQ_API_KEY = "your_key_here"
# macOS/Linux
export GROQ_API_KEY="your_key_here"
```

## Run end-to-end

```bash
# 1. Scrape threads from the Scratch forum -> data/topics.csv, data/each_topic.csv
python -m src.main scrape --max-topics 100

# 2. (optional) Pick k for problem clustering and hand-label the clusters
python -m src.main cluster-inspect
#    -> edit data/cluster_labels.csv's problem_label column

# 3. Run the full labeling + analysis pipeline
python -m src.main analyze
#    -> data/labeled_posts.csv, data/thread_features.csv
#    -> data/results/*.png
#    -> data/validation_sample.csv
```

Small-batch variants for faster iteration (writes to `data/sample_*.csv`):

```bash
python -m src.main scrape --max-topics 10 --sample
python -m src.main cluster-inspect --sample
python -m src.main analyze --sample
```

## Manual validation (optional)

```bash
python label_samples.py
```

Walks you through the sampled posts in `data/validation_sample.csv` and asks
for gold labels (outcome, reply type, frustration/confusion/happiness).
`analyze` prints agreement against whatever's filled in.
