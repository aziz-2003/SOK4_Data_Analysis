GROQ_MAX_CONCURRENCY = 3

OUTCOME_LABELS = ("solved", "unsolved", "unknown")

OUTCOME_LLM_MODEL = "llama-3.1-8b-instant"

OUTCOME_LLM_CACHE_PATH = "data/outcome_llm_cache.json"

OUTCOME_LLM_SYSTEM_PROMPT = """You are analyzing a discussion thread from the Scratch programming help \
forum (scratch.mit.edu/discuss), where mostly young users ask for help with \
Scratch projects and other users reply with help.

You will be given the thread's title, the original poster's (OP) initial \
post, and every reply in chronological order, each labeled with who wrote \
it (OP or another user).

Decide whether the OP's original problem was SOLVED, UNSOLVED, or UNKNOWN.

Rules:
1. Only mark it SOLVED when there is credible evidence the OP's problem \
was actually resolved. Signals from the OP matter most.
2. Do NOT mark it SOLVED just because someone gave an answer, someone \
posted code, another user said their suggestion should work, or the \
thread has many replies. A suggestion being posted is not the same as \
it being confirmed to have worked.
3. Only mark it UNSOLVED when there is credible evidence the problem was \
NOT resolved — e.g. the OP (or the thread generally) says a suggestion \
didn't work, the problem is still happening, or similar.
4. If multiple outcome signals appear over time, the most recent \
meaningful one wins. Example: the OP says "thanks, it works!" early on, \
then later says "actually it still doesn't work" — the thread is unsolved.
5. If there is no reliable evidence either way (the OP never confirmed \
anything, replies just trail off, the thread goes quiet), mark it UNKNOWN. \
Do not guess SOLVED or UNSOLVED without real evidence — UNKNOWN is the \
correct answer when the thread genuinely doesn't say.
6. Do not infer SOLVED just because a reply looks technically correct; \
only actual confirmation (ideally from the OP) counts.

Respond with a JSON object matching this schema:
  "outcome": "solved", "unsolved", or "unknown"
  "evidence": a short quote or paraphrase from the thread that justifies \
your decision, or an empty string if there is no evidence either way."""

REPLY_TYPE_RULES = {
    "Concrete Suggestion": [
        "try using", "try this", "try to", "you could try", "you can try",
        "you need to", "you have to", "you should", "you could", "you can",
        "you can use", "you can just", "you just", "you want to", "you would",
        "you'll want", "you don't need", "you dont need", "just use",
        "just have", "simply", "use the", "use this", "instead of",
        "instead you", "do this", "here's how", "here is how", "make sure",
        "you'll need", "i would use", "i'd use", "i'd recommend", "i recommend",
        "i suggest", "set the", "add a", "add an", "change the", "replace the",
        "put the", "the fix is", "what you do is",
    ],
    "Explanation": [
        "because", "the reason", "this is because", "that's because",
        "thats because", "the problem is", "the issue is", "this happens",
        "that happens", "happens because", "due to", "which means",
        "that means", "this means", "so that means", "so with that",
        "the way it works", "the way it", "in order to", "this checks",
        "this is why", "that's why", "thats why", "by definition",
        "essentially", "basically what", "the point is", "note that",
        "keep in mind", "the difference is", "sounds like", "should work",
        "should be fine", "results in", "does not result", "means you",
    ],
    "Encouragement / Positive Reaction": [
        "you're close", "youre close", "so close", "nice try", "good try",
        "good luck", "well done", "great job", "good job", "nice work",
        "nice job", "great idea", "keep it up", "you got this",
        "you've got this", "you're the best", "youre the best", "you're welcome",
        "youre welcome", "no problem", "np", "happy to help", "glad to help",
        "glad i could", "hope this helps", "hope that helps", "hope it helps",
        "don't give up", "dont give up", "you can do it", "nice one",
        "thanks so much", "thank you so much", "that helps", "that helped",
        "it's all good now", "its all good now", "appreciate it",
    ],
    "Clarification Question": [
        "what exactly", "could you show", "can you post", "could you post",
        "can you share", "what are you", "what kind of", "which one",
        "are you trying", "do you want", "have you tried", "did you try",
        "what have you", "what's the", "whats the", "how are you",
        "where do you", "why do you",
    ],
}

CLARIFICATION_STRONG = [
    "what do you mean", "i'm wondering", "i am wondering", "could you explain",
    "can you clarify", "not sure what you mean", "do you mean", "how do i",
    "what should i", "can you show",
]

REPLY_TYPE_FALLBACK = "Off-topic / Unclear"

REPLY_TYPE_OP_FOLLOWUP = "OP Follow-up"

REPLY_TYPE_LABELS = (
    list(REPLY_TYPE_RULES.keys()) + [REPLY_TYPE_OP_FOLLOWUP, REPLY_TYPE_FALLBACK]
)

REPLY_TYPE_LLM_FIELD_LABELS = {
    "concrete_suggestion": "Concrete Suggestion",
    "explanation": "Explanation",
    "clarification_question": "Clarification Question",
    "encouragement_positive_reaction": "Encouragement / Positive Reaction",
    "off_topic_unclear": REPLY_TYPE_FALLBACK,
}

REPLY_TYPE_LLM_SYSTEM_PROMPT = """You label replies from the Scratch programming help forum \
(scratch.mit.edu/discuss) — a Q&A forum where mostly young users help each \
other with Scratch projects. You are given a single reply to a help thread.

Assign each of these 5 reply-type labels as true or false. A reply can have \
MORE THAN ONE label (multi-label). Rendered Scratch code is wrapped in \
[Scratch code] ... [/Scratch code] markers.

- concrete_suggestion: proposes a concrete action or fix to try \
("try using...", "you need to...", "use this block", posts a code snippet as a fix).
- explanation: explains a cause, reason, or how something works \
("this happens because...", "the reason is...", "this checks whether...").
- clarification_question: asks the original poster something to understand the \
problem better ("what do you mean?", "can you show your script?", \
"so would X be Y?"). Count it whether or not it ends with a question mark.
- encouragement_positive_reaction: encouragement or a positive/grateful \
reaction WITHOUT giving a concrete solution ("you're close!", "nice try", \
"thanks so much, that helps!", "you're welcome").
- off_topic_unclear: does not fit any label above — off-topic chatter, \
collaboration/recruitment talk, "+1"/"same" noise, or anything unclear.

Rules:
- Set off_topic_unclear = true ONLY when none of the other four apply.
- Judge by meaning, not keywords. A question phrased without "?" is still a \
clarification_question; an "Actually, you need..." correction is an explanation \
(and often a concrete_suggestion too).
- This is independent of emotion/frustration — do not consider tone.

Respond with a JSON object with one boolean field per label: \
concrete_suggestion, explanation, clarification_question, \
encouragement_positive_reaction, off_topic_unclear."""

REPLY_TYPE_LLM_MODEL = "llama-3.1-8b-instant"
REPLY_TYPE_LLM_CACHE_PATH = "data/reply_type_llm_cache.json"

SHORT_REPLY_TOKENS = {
    "+1", "same", "same here", "same issue", "same problem", "bump", "this",
    "agreed", "lol", "ok", "okay", "yes", "no", "true", "^", "^^",
}
SHORT_REPLY_MAX_WORDS = 3

CODE_BLOCK_MARKERS = ("[Scratch code]", "[/Scratch code]")

EMOTION_LABELS = ("Frustration", "Confusion", "Happiness")

EMOTION_LLM_MODEL = "llama-3.1-8b-instant"
EMOTION_LLM_CACHE_PATH = "data/emotion_llm_cache.json"

HAPPINESS_QUICK_MAX_REPLIES = 3

EMOTION_LLM_SYSTEM_PROMPT = """You are analyzing a discussion thread from the Scratch programming help \
forum (scratch.mit.edu/discuss), where mostly young users ask for help with \
Scratch projects and other users reply with help.

You will be given the thread's title, the original poster's (OP) initial \
post, and every reply in chronological order, each labeled with who wrote \
it (OP or another user).

Decide which of these apply to the thread as a whole:

- frustration: the OP (mainly) expresses frustration at some point — \
repeated failed attempts, annoyance, "why doesn't this work", giving up, \
short/curt replies after multiple failed suggestions. Not just a neutral \
bug report.
- confusion: the OP expresses not understanding what is going on or what \
to do, beyond simply asking their original question — e.g. they don't \
understand a reply, or seem lost about their own problem as the thread \
goes on.
- happy_reaction: the OP expresses genuine positive/happy feeling at some \
point (excited gratitude, relief, enthusiasm) — NOT just a flat "ok \
thanks" or "np". Judge this from tone/wording alone; whether it counts as \
the thread's final "Happiness" label also depends on facts you'll be given \
below (outcome and how many replies it took), which are applied separately.

A thread can have none, some, or all of these — they are independent, not \
mutually exclusive.

Respond with a JSON object matching this schema:
  "frustration": true or false
  "confusion": true or false
  "happy_reaction": true or false
  "evidence": a short quote or paraphrase supporting your decisions, or an \
empty string if none of the three apply."""

PROBLEM_TOPIC_RULES = {
    "Motion": [
        "move", "moves", "moving", "movement", "glide", "gliding", "walk",
        "walking", "jump", "jumping", "platformer", "platforming", "gravity",
        "velocity", "momentum", "friction", "physics", "direction", "rotate",
        "rotates", "rotating", "rotation", "turn", "turning", "steering",
        "follow", "follows", "following", "point towards", "point in direction",
        "x position", "y position", "coordinates", "scroll", "scrolling",
        "pendulum", "swing", "swinging", "moving screen", "camera",
        "shoot", "shooting", "bullet", "bullets", "projectile", "laser",
    ],
    "Looks": [
        "costume", "costumes", "backdrop", "backdrops", "sprite sheet",
        "spritesheet", "size", "resize", "scale", "graphic effect", "effect",
        "effects", "ghost effect", "brightness", "color effect", "pen",
        "draw", "draws", "drawing", "stamp", "animation", "animate",
        "animating", "glow", "glowing", "pixel", "pixels", "transparent",
        "layer", "layers", "show", "hide", "render", "rendering", "3d",
        "appear", "appears", "appearing", "typing", "text", "skin", "skins",
        "speech bubble",
    ],
    "Sound": [
        "sound", "sounds", "music", "audio", "note", "notes", "midi",
        "volume", "play sound", "tempo", "instrument", "song",
    ],
    "Events": [
        "broadcast", "broadcasts", "broadcasting", "green flag", "red flag",
        "hat block", "when clicked", "when i receive", "message", "messages",
        "key pressed", "when key", "flag", "stop button", "clicked",
    ],
    "Control": [
        "forever", "repeat", "repeat until", "wait", "wait until", "loop",
        "loops", "looping", "if else", "condition", "conditions", "nested",
        "stop this script", "stop all", "run without screen refresh",
        "screen refresh", "refreshes",
    ],
    "Sensing": [
        "touching", "touch", "collision", "collisions", "collide", "colliding",
        "hitbox", "hit box", "detect", "detects", "detecting", "detection",
        "sensing", "sense", "senses", "distance to", "distance from",
        "line of sight", "overlap", "overlapping", "bounce", "bouncing",
        "if on edge", "raycast", "ray", "proximity", "close enough",
        "touching color", "touching colour", "edge", "edges", "mouse pointer",
        "ask and wait", "timer",
    ],
    "Operators": [
        "round", "rounds", "rounding", "decimal", "decimals", "random",
        "pick random", "modulo", "mod", "multiple of", "divide", "division",
        "divided", "multiply", "calculate", "calculation", "math", "maths",
        "equation", "operator", "operators", "exponent", "tetration",
        "trigonometry", "angle", "angles", "percentage", "boolean",
        "algorithm", "algorithms", "ai", "chatbot",
        "string", "strings", "join", "letter of", "length of", "split",
        "parse", "parsing",
    ],
    "Variables": [
        "variable", "variables", "list", "lists", "counter", "counters",
        "array", "index", "add to list", "item of", "delete of list",
        "inventory", "score",
    ],
    "My Blocks": [
        "custom block", "custom blocks", "my blocks", "define", "defining",
        "procedure", "procedures", "function", "functions", "recursion",
        "recursive", "parameter", "parameters", "argument", "arguments",
    ],

    "Clones": [
        "clone", "clones", "cloning", "create clone", "delete this clone",
        "start as a clone", "clone id", "clone ids", "per clone",
    ],
    "Saving progress": [
        "save", "saves", "saved", "saving", "save code", "save codes",
        "save system", "load", "loads", "loading", "cloud", "cloud variable",
        "cloud variables", "cloud data", "encode", "encoding", "decode",
        "decoding", "leaderboard", "high score", "highscore", "persist",
        "progress",
    ],
    "Project runs slow": [
        "lag", "lags", "laggy", "lagging", "slow", "slower", "fps",
        "framerate", "frame rate", "performance", "optimize", "optimise",
        "optimizing", "optimization", "efficient", "efficiency", "speed up",
        "too slow", "runs slow", "memory", "turbo mode", "fast", "how fast",
        "freeze", "freezing", "crash", "crashes",
    ],
    "Scratch website problems": [
        "account", "login", "log in", "sign in", "password", "ban", "banned",
        "scratch team", "website", "comment", "comments", "commenting",
        "share", "shared", "sharing", "editor", "browser", "forum", "forums",
        "profile", "report", "new scratcher", "server", "servers", "upload",
        "turbowarp", "studio",
    ],
}

PROBLEM_TOPIC_FALLBACK = "Other / Unclear"

PROBLEM_TOPIC_LLM_MODEL = "llama-3.1-8b-instant"
PROBLEM_TOPIC_LLM_CACHE_PATH = "data/problem_topic_llm_cache.json"

PROBLEM_TOPIC_LLM_FIELD_LABELS = {
    "motion": "Motion",
    "looks": "Looks",
    "sound": "Sound",
    "events": "Events",
    "control": "Control",
    "sensing": "Sensing",
    "operators": "Operators",
    "variables": "Variables",
    "my_blocks": "My Blocks",
    "clones": "Clones",
    "saving_progress": "Saving progress",
    "project_runs_slow": "Project runs slow",
    "scratch_website_problems": "Scratch website problems",
    "other_unclear": PROBLEM_TOPIC_FALLBACK,
}

PROBLEM_TOPIC_LLM_SYSTEM_PROMPT = """You are analyzing the opening question of a discussion thread from the \
Scratch programming help forum (scratch.mit.edu/discuss), where mostly young \
users ask for help with their Scratch projects.

You are given the thread's title and the original poster's first post. \
Rendered Scratch code is wrapped in [Scratch code] ... [/Scratch code] markers.

Decide which of these problem categories the thread is about. Assign each as \
true or false. A thread can have MORE THAN ONE category (multi-label) — most \
real questions touch one to three.

- motion: movement, gliding, jumping, platformer physics, gravity, velocity, \
friction, direction/rotation, steering, following, scrolling or camera \
movement, projectiles.
- looks: costumes, backdrops, size and scaling, graphic effects, pen drawing \
and stamping, animation, layers, showing/hiding, rendering, on-screen text.
- sound: sounds, music, notes, volume, tempo, instruments.
- events: broadcasts and receiving messages, the green flag, hat blocks, \
key-press and click events, the stop button.
- control: loops (forever, repeat, repeat until), waits, conditionals, nested \
logic, stopping scripts, run-without-screen-refresh.
- sensing: touching and collision detection, hitboxes, detecting overlap or \
proximity, distance, the mouse pointer, edge detection, bouncing, the timer, \
ask-and-wait.
- operators: math and arithmetic, rounding, decimals, random numbers, modulo, \
angles and trigonometry, booleans, string handling (join, letter of, length \
of, split, parsing), algorithms.
- variables: variables and lists, counters, indexes, inventories, scores.
- my_blocks: custom blocks, defining procedures, parameters and arguments, \
recursion.
- clones: creating or deleting clones, clone IDs, per-clone state and \
behaviour.
- saving_progress: save and load systems, save codes, cloud variables and \
cloud data, encoding/decoding, leaderboards, high scores, persisting progress.
- project_runs_slow: lag, low frame rate, poor performance, optimization, \
memory use, freezing or crashing.
- scratch_website_problems: problems with the Scratch site or account rather \
than the user's own project code — logging in, passwords, bans, the Scratch \
Team, comments, sharing, the project editor, the forums, profiles, uploads, \
studios.
- other_unclear: none of the categories above apply.

Rules:
- Judge by the underlying programming problem, not by vocabulary. Generic help \
phrasing ("please help", "it doesn't work", "my game is broken") carries no \
topic information on its own — infer the category from what the project \
actually does and what is going wrong.
- Set other_unclear = true ONLY when none of the other thirteen apply.
- Be willing to assign several categories when the question genuinely spans \
them, but do not add a category that is only mentioned in passing.

Also choose primary_topic: the single category that best describes the core \
problem the poster needs solved. It MUST be one of the categories you marked \
true.

Respond with a JSON object with one boolean field per category (motion, \
looks, sound, events, control, sensing, operators, variables, my_blocks, \
clones, saving_progress, project_runs_slow, scratch_website_problems, \
other_unclear) plus a primary_topic field holding one of those same field \
names as a string."""

REQUEST_TYPE_RULES = {
    "Debugging Problem": [
        "not working", "doesn't work", "does not work", "isn't working",
        "is not working", "won't work", "will not work", "stopped working",
        "broken", "broke", "bug", "bugged", "bugs", "error", "errors",
        "glitch", "glitched", "glitching", "fix", "fixing", "wrong",
        "goes wrong", "weird", "why does", "why doesn't", "why won't",
        "keeps happening", "instead of what", "supposed to",
    ],
    "Question About Blocks": [
        "what does", "what is the", "what's the", "whats the",
        "is there a block", "which block", "what block", "how does",
        "is there a way", "is there any way", "does scratch have",
        "what is a", "what are the", "difference between", "can scratch",
        "does the block", "what do the", "is it possible",
    ],
    "Project Feedback": [
        "feedback", "what do you think", "rate my", "check out my",
        "review my", "opinions", "opinion on", "thoughts on", "look at my",
        "let me know what", "any suggestions for my", "improve my",
    ],
    "General Help Request": [
        "how do i", "how to", "how can i", "need help", "i need help",
        "can someone help", "someone help", "please help", "help me",
        "any help", "i want to make", "trying to make", "want to create",
        "looking to make", "help with",
    ],
}

REQUEST_TYPE_FALLBACK = "General Help Request"

SCRATCH_TERMS = [
    "sprite", "sprites", "clone", "clones", "costume", "costumes", "backdrop",
    "block", "blocks", "script", "scripts", "broadcast", "variable",
    "variables", "list", "lists", "pen", "stage", "cloud", "project",
    "projects", "studio", "green flag", "turbowarp", "scratcher",
    "custom block", "my blocks", "scratch cat", "remix",
]

FREQUENT_TERM_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "is", "are", "was", "were",
    "be", "been", "being", "to", "of", "in", "on", "at", "for", "with",
    "from", "by", "as", "into", "then", "than", "about", "up", "out", "off",
    "over", "under", "again", "there", "here", "when", "where", "which",
    "who", "whom", "whose", "what", "why", "all", "any", "both", "each",
    "few", "more", "most", "other", "some", "such", "only", "own", "same",
    "too", "very", "can", "will", "just", "should", "now", "also", "much",
    "many", "one", "two", "get", "got", "make", "made", "want", "need",
    "know", "like", "use", "using", "used", "see", "look", "try", "trying",
    "tried", "help", "please", "thanks", "thank", "anyone", "someone",
    "something", "anything", "everything", "nothing", "really", "still",
    "even", "well", "way", "thing", "things", "i", "me", "my", "myself",
    "we", "our", "you", "your", "yours", "he", "him", "his", "she", "her",
    "it", "its", "they", "them", "their", "this", "that", "these", "those",
    "am", "have", "has", "had", "do", "does", "did", "doing", "would",
    "could", "so", "no", "not", "yes", "im", "ive", "id", "dont", "doesnt",
    "cant", "wont", "didnt", "isnt", "thats", "whats", "hes", "shes",
    "theres", "https", "http", "www", "com", "org", "html", "mit", "edu",
    "scratch",
}

FREQUENT_TERM_MIN_LEN = 3

SCRAPE_MIN_REPLIES = 5

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_CACHE_DIR = "data/embedding_cache"

PROBLEM_CLUSTER_RANDOM_STATE = 42

PROBLEM_CLUSTER_K = 6

PROBLEM_CLUSTER_K_RANGE = range(4, 16)

PROBLEM_CLUSTER_MIN_THREADS = 20

PROBLEM_CLUSTER_N_REPRESENTATIVES = 5

PROBLEM_CLUSTER_INSUFFICIENT_DATA_LABEL = "Other / Unclustered (insufficient data or clustering unavailable)"
CLUSTER_LABEL_PLACEHOLDER = "Cluster {cluster_id} (unlabeled — run `python -m src.main cluster-inspect`)"

CLUSTER_LABELS_PATH = "data/cluster_labels.csv"
