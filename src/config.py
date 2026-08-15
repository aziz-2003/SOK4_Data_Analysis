"""
Central rule configuration for the SO4K labeling pipeline.

Everything here is deliberately kept as plain phrase/pattern lists so the
rule-based labelers stay transparent, deterministic and reproducible (the
approach the paper prescribes: "labels are first suggested automatically using
keyword and punctuation rules", then manually spot-checked).

Because each labeler reads its rules from this module, swapping a label
family between a rule-based pass and an LLM pass (outcome, reply-type, and
emotion are all LLM-based by default now, via Groq's free tier) is a
drop-in change here, not a rewrite of the analysis code.

Phrase matching convention: text is normalized (lowercased, curly quotes ->
straight) before matching, and phrases are matched as substrings. Keep phrases
lowercase and apostrophe-normalized to match `normalize_text` in
src/utils/helpers.py.
"""

# How many Groq calls the outcome/reply-type/emotion batch labelers run at
# once (see src.utils.helpers.parallel_cached_map). Cache hits never count
# against this — only fresh calls do. Kept conservative rather than maxed
# out: too high risks tripping the free-tier rate limit, which just turns
# into retries (see call_groq_json) rather than a hard failure, but is
# still slower than a well-chosen number. Raise this if a 300-topic run
# isn't hitting rate limits and you want it faster; lower it if you see
# repeated retry messages.
GROQ_MAX_CONCURRENCY = 5

# ---------------------------------------------------------------------------
# 1. Thread OUTCOME (solved / unsolved / unknown) — LLM-classified
# ---------------------------------------------------------------------------
# See src/analysis/outcome_labeling.py. Classified by an LLM (Groq, free
# tier) reading the whole thread, not keyword matching — keyword rules could
# only catch threads where the resolution was stated in one of a fixed list
# of phrases, and silently missed everything implied instead.
#
# Three-way by deliberate choice: "unsolved" requires actual evidence the
# problem was NOT resolved (an explicit "still doesn't work"-style signal);
# threads with no evidence either way — which observationally is most of
# them, since children often just stop replying once something's fixed —
# get "unknown" instead of being silently folded into "unsolved". This
# keeps "confirmed still broken" distinguishable from "we don't know",
# which matters for e.g. downstream reporting: those are different claims.

OUTCOME_LABELS = ("solved", "unsolved", "unknown")

OUTCOME_LLM_MODEL = "llama-3.1-8b-instant"  # no reasoning-token overhead; ~10x cheaper per call in TPM budget than a gpt-oss reasoning model

# Cached per-thread by content hash (data/outcome_llm_cache.json) since
# `analyze` is re-run often during iteration and re-classifying every thread
# every time would be wasteful — see outcome_labeling.py.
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

# ---------------------------------------------------------------------------
# 2. REPLY-TYPE rules (multi-label, 5 paper labels)
# ---------------------------------------------------------------------------
# A reply can match several labels. If none match, the labeler falls back to
# "Off-topic / Unclear". "Clarification Question" additionally requires a
# question mark (handled in the labeler), not just a phrase hit.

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
    # "Clarification Question" phrases here are hints that additionally require
    # a '?' (see the labeler). Strong forms that fire WITHOUT a '?' live in
    # CLARIFICATION_STRONG below.
    "Clarification Question": [
        "what exactly", "could you show", "can you post", "could you post",
        "can you share", "what are you", "what kind of", "which one",
        "are you trying", "do you want", "have you tried", "did you try",
        "what have you", "what's the", "whats the", "how are you",
        "where do you", "why do you",
    ],
}

# Clarification phrases strong enough to count as a question even without a '?'
# (informal forum style often drops the question mark, e.g.
# "i am just wondering what you mean by dx and dy"). These fire independently of
# the '?' rule above (OR condition, not a replacement).
CLARIFICATION_STRONG = [
    "what do you mean", "i'm wondering", "i am wondering", "could you explain",
    "can you clarify", "not sure what you mean", "do you mean", "how do i",
    "what should i", "can you show",
]

# Label used when no reply-type rule fires.
REPLY_TYPE_FALLBACK = "Off-topic / Unclear"

# A sixth label, beyond the paper's five, assigned STRUCTURALLY rather than by
# phrase: a reply written by the thread's own author.
#
# The paper's five labels all describe support *given to* the asker, but 32% of
# replies in this corpus are the asker talking back — clarifying the question,
# answering a helper, reporting whether a fix worked, posting their browser
# version. Those posts have no support type because they are not support, and
# folding them into "Off-topic / Unclear" both overstated that category (61% of
# OP replies landed there, against 36% of everyone else's) and hid a real
# feature of how children use the forum.
#
# Additive, not exclusive: an OP reply can still carry a support label, since
# askers do sometimes answer their own question or help a later reader.
REPLY_TYPE_OP_FOLLOWUP = "OP Follow-up"

# Canonical label order, used by the pipeline, the correlation tables and the
# plots so the six labels stay in one place.
REPLY_TYPE_LABELS = (
    list(REPLY_TYPE_RULES.keys()) + [REPLY_TYPE_OP_FOLLOWUP, REPLY_TYPE_FALLBACK]
)

# LLM path (src/analysis/reply_type_llm.py): natural-language definitions of
# the same 5 reply-type labels, used to prompt Claude, plus the boolean-field
# -> canonical-label mapping. Kept here, next to the rule-based phrase rules
# above, since both define the same label set for the same purpose (see the
# module docstring for why the LLM pass exists).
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

# Model + cache for the LLM reply-type path (the default — see
# interaction_analysis.label_all_reply_types). Cached per-reply by content
# hash since a corpus has hundreds of replies and `analyze` is re-run often.
REPLY_TYPE_LLM_MODEL = "llama-3.1-8b-instant"
REPLY_TYPE_LLM_CACHE_PATH = "data/reply_type_llm_cache.json"

# Very short / low-content replies routed straight to Off-topic / Unclear
# (the paper flags "+1", "same issue"-style noise). Compared after normalize.
# Still used by the rule-based label_reply_type, kept available as a
# non-default alternative (see interaction_analysis.py).
SHORT_REPLY_TOKENS = {
    "+1", "same", "same here", "same issue", "same problem", "bump", "this",
    "agreed", "lol", "ok", "okay", "yes", "no", "true", "^", "^^",
}
SHORT_REPLY_MAX_WORDS = 3  # replies at/under this word count with no rule hit

# Markers that helpers.extract_clean_post_text wraps around rendered Scratch
# code. Used by interaction_analysis.py's rule-based structural rule ("a
# reply containing a code block is concrete help").
CODE_BLOCK_MARKERS = ("[Scratch code]", "[/Scratch code]")

# ---------------------------------------------------------------------------
# 3. EMOTION (thread-level, LLM-classified, 3 labels)
# ---------------------------------------------------------------------------
# See src/analysis/emotion_detection.py. Classified by an LLM (Groq) reading
# the WHOLE thread and annotating it once, not per-post keyword matching —
# this is what lets "problem cluster x emotion" (which problems cause the
# most frustration/confusion/happiness) be a thread-level question, matching
# how problem clusters and outcome are also one judgment per thread.
#
# Multi-label: a thread can show more than one (e.g. confused early on, then
# frustrated). Three categories, chosen for this analysis specifically
# (narrower than the original 4-category Confusion/Frustration/Gratitude/
# Unclear scheme):
#   Frustration   the OP (mainly) expresses frustration: repeated failed
#                 attempts, annoyance, "why doesn't this work".
#   Confusion     the OP expresses not understanding what's going on or what
#                 to do, beyond just asking the original question.
#   Happiness     the problem was actually solved, AND solved quickly, AND
#                 the OP expresses genuine positive/happy feeling about it —
#                 not just any "thanks", and not a slow grind to a fix.
EMOTION_LABELS = ("Frustration", "Confusion", "Happiness")

EMOTION_LLM_MODEL = "llama-3.1-8b-instant"
EMOTION_LLM_CACHE_PATH = "data/emotion_llm_cache.json"

# "Happiness" requires the resolution to have come within this many replies.
# Enforced in CODE (label_thread_emotions gates the LLM's raw positive-
# reaction read against this number), not left to the model's own arithmetic
# — a numeric threshold should stay auditable/tunable here rather than
# depend on an LLM consistently applying "quickly" the same way every time.
# 3 is a placeholder: solved threads currently average ~6 replies (binary
# outcome run on the 100-topic corpus), so this picks out the faster end of
# that distribution, not a validated cutoff.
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

# ---------------------------------------------------------------------------
# 4. PROBLEM TOPICS (RQ1) — what the thread is about
# ---------------------------------------------------------------------------
# RQ1: "What programming-related problem types appear most often ... and how do
# these problem types differ in number of replies and solved rate?"
#
# Two orthogonal label families, both multi-label and both assigned per THREAD
# from title + initial post (the problem is stated in the question, not in the
# replies):
#
#   PROBLEM_TOPIC_RULES  what the problem is about, in Scratch's own words
#   REQUEST_TYPE_RULES   the kind of request (the paper's example groups:
#                        "debugging problems, questions about blocks, project
#                        feedback, or general help requests")
#
# CATEGORY NAMING — this is a children's forum, so the categories are the
# children's own vocabulary, not a software-engineering one. The nine block
# categories are named after Scratch's BLOCK PALETTE (Motion, Looks, Sound,
# Events, Control, Sensing, Operators, Variables, My Blocks): those are the
# words a child reads in the editor every time they drag a block, so they are
# kid-native by construction rather than an adult abstraction applied after the
# fact. The paper's stated motivation is to understand children's difficulties
# "from data instead of only assuming them from an adult or teacher
# perspective", and an "API question" / "control flow" / "platform & account"
# taxonomy would smuggle exactly that adult perspective back in.
#
# Four more categories are not block palettes but are plainly present in the
# corpus, so they are named the way a child describes them, not the way an
# engineer would ("Saving progress", not "data persistence"):
#
#   Clones                    Scratch's own word; children use it constantly
#   Saving progress           save codes, load systems, cloud variables
#   Project runs slow         the lag threads
#   Scratch website problems  login, comments bugged, sharing, the editor
#
# The keyword lists themselves were derived from the corpus: the frequent-term
# pass over the 107 initial posts (sprite, clone, touching, variable, list,
# cloud, costume, lag, ...) is what they are built from, which is the "frequent
# words and Scratch-specific terms" step the paper prescribes.
#
# MATCHING DIFFERS FROM THE SECTIONS ABOVE: topic keywords are matched on WORD
# BOUNDARIES (helpers.matched_keywords), not as bare substrings. Short domain
# words are otherwise unusable — substring "list" fires on "listen", "pen" on
# "happen", "run" on "running out of ideas". Multi-word entries still work; they
# are matched as boundary-delimited phrases.

PROBLEM_TOPIC_RULES = {
    # --- the nine Scratch block-palette categories, in palette order ---------
    # "making my sprite move / jump / turn"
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
    # "how do I make it look right" — costumes, size, effects, drawing.
    # The Pen extension lives here too: only a handful of threads use it, and
    # to a child "drawing with the pen" is a looks problem.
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
    # NOTE: "sprite" is deliberately absent. It is the basic unit of any
    # Scratch project (46 of 107 initial posts mention it), so it labels the
    # platform, not the problem — including it turned this category into a
    # catch-all. Same reasoning keeps bare "block"/"script" out of My Blocks
    # below; questions genuinely *about* blocks are caught by the
    # "Question About Blocks" request type instead.
    "Sound": [
        "sound", "sounds", "music", "audio", "note", "notes", "midi",
        "volume", "play sound", "tempo", "instrument", "song",
    ],
    # "when the green flag is clicked" — starting things, broadcasts, keys
    "Events": [
        "broadcast", "broadcasts", "broadcasting", "green flag", "red flag",
        "hat block", "when clicked", "when i receive", "message", "messages",
        "key pressed", "when key", "flag", "stop button", "clicked",
    ],
    # "my loop doesn't stop" — forever, repeat, wait, if/else
    "Control": [
        "forever", "repeat", "repeat until", "wait", "wait until", "loop",
        "loops", "looping", "if else", "condition", "conditions", "nested",
        "stop this script", "stop all", "run without screen refresh",
        "screen refresh", "refreshes",
    ],
    # "is it touching the wall?" — the Sensing palette
    "Sensing": [
        "touching", "touch", "collision", "collisions", "collide", "colliding",
        "hitbox", "hit box", "detect", "detects", "detecting", "detection",
        "sensing", "sense", "senses", "distance to", "distance from",
        "line of sight", "overlap", "overlapping", "bounce", "bouncing",
        "if on edge", "raycast", "ray", "proximity", "close enough",
        "touching color", "touching colour", "edge", "edges", "mouse pointer",
        "ask and wait", "timer",
    ],
    # the green Operators palette: maths, comparisons, and joining text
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
    # the orange Variables palette — lists live here in Scratch too
    "Variables": [
        "variable", "variables", "list", "lists", "counter", "counters",
        "array", "index", "add to list", "item of", "delete of list",
        "inventory", "score",
    ],
    # the pink My Blocks palette — blocks the child defined themselves
    "My Blocks": [
        "custom block", "custom blocks", "my blocks", "define", "defining",
        "procedure", "procedures", "function", "functions", "recursion",
        "recursive", "parameter", "parameters", "argument", "arguments",
    ],

    # --- not block palettes, but plainly present in the corpus --------------
    # Scratch's own word, and the children's: "my clones aren't working"
    "Clones": [
        "clone", "clones", "cloning", "create clone", "delete this clone",
        "start as a clone", "clone id", "clone ids", "per clone",
    ],
    # "how do I make my game remember the score?"
    "Saving progress": [
        "save", "saves", "saved", "saving", "save code", "save codes",
        "save system", "load", "loads", "loading", "cloud", "cloud variable",
        "cloud variables", "cloud data", "encode", "encoding", "decode",
        "decoding", "leaderboard", "high score", "highscore", "persist",
        "progress",
    ],
    # "my project is really laggy"
    "Project runs slow": [
        "lag", "lags", "laggy", "lagging", "slow", "slower", "fps",
        "framerate", "frame rate", "performance", "optimize", "optimise",
        "optimizing", "optimization", "efficient", "efficiency", "speed up",
        "too slow", "runs slow", "memory", "turbo mode", "fast", "how fast",
        "freeze", "freezing", "crash", "crashes",
    ],
    # "the website is broken" — not a programming problem at all, but children
    # bring these to the same help forum, so they need somewhere to go
    "Scratch website problems": [
        "account", "login", "log in", "sign in", "password", "ban", "banned",
        "scratch team", "website", "comment", "comments", "commenting",
        "share", "shared", "sharing", "editor", "browser", "forum", "forums",
        "profile", "report", "new scratcher", "server", "servers", "upload",
        "turbowarp", "studio",
    ],
}

# Label used when no topic rule fires.
PROBLEM_TOPIC_FALLBACK = "Other / Unclear"

# The paper's example topic groups (§3.2): "debugging problems, questions about
# blocks, project feedback, or general help requests". Kept close to the paper's
# own wording, except that its "questions about blocks" is named exactly that
# rather than "Block / API Question" — "API" is not a word on a children's
# forum. Multi-label; a thread that matches nothing falls back to General Help
# Request, which is what an unadorned "can someone help me with my game" is.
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

# Scratch-specific vocabulary reported in the frequent-term overview. Kept
# separate from the topic rules so the term-frequency table stays a plain
# descriptive statistic (what words children use) rather than a labeling step.
SCRATCH_TERMS = [
    "sprite", "sprites", "clone", "clones", "costume", "costumes", "backdrop",
    "block", "blocks", "script", "scripts", "broadcast", "variable",
    "variables", "list", "lists", "pen", "stage", "cloud", "project",
    "projects", "studio", "green flag", "turbowarp", "scratcher",
    "custom block", "my blocks", "scratch cat", "remix",
]

# Generic English + forum boilerplate removed before counting frequent terms.
# Deliberately conservative: only words that carry no topical information.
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
    "scratch",  # in a Scratch corpus this word is noise, not signal
}

# Minimum token length for the frequent-term overview (drops "a", "ok", ...).
FREQUENT_TERM_MIN_LEN = 3

# ---------------------------------------------------------------------------
# 5. SCRAPING scope
# ---------------------------------------------------------------------------
# The study's deliberate scope (see src/data_collection/topics_scraper.py):
# only threads with >= this many replies are in-corpus, since RQ2 is about
# the support children give each other and a thread with no replies contains
# none. This is scrape_topics()'s actual default now; centralized here so
# the number and its reasoning live in one place.
SCRAPE_MIN_REPLIES = 5

# ---------------------------------------------------------------------------
# 6. PROBLEM CLUSTERING (semantic embeddings — the actual "common problems")
# ---------------------------------------------------------------------------
# Discovers recurring problem patterns from title+initial-post embeddings,
# distinct from and complementary to the PROBLEM_TOPIC_RULES keyword
# categories above: a "Motion" keyword topic and a "sprite keeps moving
# after key release" cluster are different questions about the same thread.
# See src/analysis/problem_clustering.py.

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # small, standard, CPU-friendly
EMBEDDING_CACHE_DIR = "data/embedding_cache"  # content-hash keyed, one .npz per model

PROBLEM_CLUSTER_RANDOM_STATE = 42  # reproducibility

# k is a HAND-CHOSEN constant, not auto-selected: run
# `python -m src.main cluster-inspect` on the real corpus, read the printed
# silhouette / cluster-size / representative-text report, and edit this
# number. 6 is a placeholder guess, not a validated finding.
PROBLEM_CLUSTER_K = 6

# Range swept by `cluster-inspect`; auto-clamped at runtime to
# [2, n_threads - 1] so it degrades sensibly on a small corpus.
PROBLEM_CLUSTER_K_RANGE = range(4, 16)

# Below this many initial posts, clustering is skipped outright (too few
# points for any k above to be meaningful); every thread gets
# PROBLEM_CLUSTER_INSUFFICIENT_DATA_LABEL instead.
PROBLEM_CLUSTER_MIN_THREADS = 20

PROBLEM_CLUSTER_N_REPRESENTATIVES = 5  # closest-to-centroid texts per cluster

PROBLEM_CLUSTER_INSUFFICIENT_DATA_LABEL = "Other / Unclustered (insufficient data or clustering unavailable)"
CLUSTER_LABEL_PLACEHOLDER = "Cluster {cluster_id} (unlabeled — run `python -m src.main cluster-inspect`)"

# Hand-maintained cluster_id -> problem_label mapping, filled in by a human
# after reading representative_texts from cluster-inspect. Lives in data/
# (gitignored) like validation_sample.csv, NOT here, because cluster
# identity is scoped to one specific local corpus snapshot + k, not to the
# codebase.
CLUSTER_LABELS_PATH = "data/cluster_labels.csv"
