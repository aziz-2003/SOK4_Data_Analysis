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

The analysis uses an LLM through **Groq** for outcome, reply-type, and emotion classification.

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

### 1. Scrape Scratch Forum Topics

Scrape discussions from the Scratch forum:

```bash
python -m src.main scrape --max-topics 100
```

This creates:

```text
data/topics.csv
data/each_topic.csv
```

---

### 2. Cluster the Topics into Common Problems

Run the clustering step:

```bash
python -m src.main cluster-inspect
```

The discussions are grouped according to similar programming problems.

This creates:

```text
data/cluster_labels.csv
```

---

### 3. Label the Clusters Manually

Open:

```text
data/cluster_labels.csv
```

For every generated cluster, manually fill in the:

```text
problem_label
```

column with a meaningful name describing the common problem represented by that cluster.

For example:

```text
Collision Detection
Clones and Sprites
Scrolling and Camera
Variables and Lists
Events and Timing
```

Save the file when all clusters have been labeled.

---

### 4. Run the Analysis

After the clusters have been manually labeled, run:

```bash
python -m src.main analyze
```