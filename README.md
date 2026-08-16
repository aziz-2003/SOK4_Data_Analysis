# Data_Analysis_SO4K

This project analyzes discussions from the Scratch forum to identify common programming problems, their solved rate, reply types, and emotions.

## Setup

```bash
python -m venv .venv
```

### Windows

```bash
.venv\Scripts\activate
```

### macOS / Linux

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

The analysis uses an LLM through **Groq** to classify each thread's problem topic, outcome, reply types, and emotions.

Create a free API key at `console.groq.com` and set it before running the analysis.

### Windows PowerShell

```powershell
$env:GROQ_API_KEY = "your_key_here"
```

### macOS / Linux

```bash
export GROQ_API_KEY="your_key_here"
```

---

## Run the Project

```bash
python -m src.main all
```

It runs four stages:

```text
[1/4] scrape the topic list from the Scratch forum
[2/4] scrape every post of each topic
[3/4] label each thread's problem with the LLM
[4/4] outcome, reply-type and emotion labeling + analysis
```

Options:

| flag | default | meaning |
| --- | --- | --- |
| `--max-topics` | `300` | how many topics to collect |
| `--min-replies` | `2` | only keep topics with at least this many replies |
| `--skip-scrape` | off | reuse the existing CSVs instead of scraping again |

If data is already scraped, re-run without collecting it again:

```bash
python -m src.main all --skip-scrape
```
