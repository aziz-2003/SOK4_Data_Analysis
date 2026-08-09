"""
Central rule configuration for the SO4K labeling pipeline.

Everything here is deliberately kept as plain phrase/pattern lists so the
rule-based labelers stay transparent, deterministic and reproducible (the
approach the paper prescribes: "labels are first suggested automatically using
keyword and punctuation rules", then manually spot-checked).

Because each labeler reads its rules from this module, swapping a single label
family for an LLM pass (e.g. Claude for reply-type) later is a drop-in change
here, not a rewrite of the analysis code.

Phrase matching convention: text is normalized (lowercased, curly quotes ->
straight) before matching, and phrases are matched as substrings. Keep phrases
lowercase and apostrophe-normalized to match `normalize_text` in
src/utils/helpers.py.
"""

# ---------------------------------------------------------------------------
# 1. Thread OUTCOME signals  ->  solved / unsolved / unclear
# ---------------------------------------------------------------------------
# Scanned over the posts AFTER the initial post. Bare "thanks"/"thx" is
# intentionally NOT a solved signal on its own (the paper's known false-positive:
# gratitude without confirmation that the problem was actually resolved).

OUTCOME_SIGNALS = {
    "solved": [
        "it works now", "works now", "now it works", "now it is working",
        "it's working", "its working", "it is working", "working now",
        "it worked", "that worked", "this works", "it does work now",
        "that helped", "that helps", "it helped", "this helped", "this helps",
        "helped a lot", "helps a lot", "that fixed", "fixed it", "fixed now",
        "is fixed", "i fixed", "solved it", "that solved", "solved my problem",
        "problem solved", "all good now", "it's all good", "its all good",
        "got it working", "got it to work", "that did the trick",
        "did the trick", "that was it", "perfect thanks", "thanks that worked",
    ],
    "unsolved": [
        "still doesn't work", "still does not work", "still not working",
        "still not work", "still fails", "still failing", "still broken",
        "still the same", "still an issue", "still a problem", "still stuck",
        "that did not help", "that didn't help", "didn't help", "did not help",
        "doesn't help", "does not help", "did not work", "didn't work",
        "does not work", "doesn't work", "won't work", "will not work",
        "tried that but", "i tried that", "i've tried that", "nothing works",
        "nothing worked", "no luck", "doesn't fix", "does not fix",
        "that's not it", "not what i", "same problem", "same issue",
    ],
}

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

# Very short / low-content replies routed straight to Off-topic / Unclear
# (the paper flags "+1", "same issue"-style noise). Compared after normalize.
SHORT_REPLY_TOKENS = {
    "+1", "same", "same here", "same issue", "same problem", "bump", "this",
    "agreed", "lol", "ok", "okay", "yes", "no", "true", "^", "^^",
}
SHORT_REPLY_MAX_WORDS = 3  # replies at/under this word count with no rule hit

# ---------------------------------------------------------------------------
# 3. EMOTION signals (RQ3, 4 labels)
# ---------------------------------------------------------------------------
# The paper's four categories: Confusion, Frustration, Gratitude / Positive
# Reaction, and Unclear / Neutral as the fallback. Applied to EVERY post
# (initial post and replies), then counted per thread so emotional patterns can
# be compared across solved / unsolved / unclear threads.
#
# Multi-label, like reply-type. The paper says a message is "assigned one of
# the following labels", but a single post routinely shows two ("why is this
# still not working???" is confusion AND frustration), and forcing a single
# label would need an arbitrary tie-break. Thread-level aggregation is what the
# paper actually uses ("a thread may contain two confusion signals, one
# frustration signal, and one gratitude signal") and that counts signals, which
# works the same either way.
#
# Confusion and gratitude are matched on WORD BOUNDARIES; frustration keeps
# substring matching because its rules were already checked against the manual
# gold labels and changing the matcher would invalidate that agreement score.

# Cues the paper names for confusion: "why", "how do I", "I don't understand",
# "what should I do?", plus general uncertainty.
CONFUSION_PHRASES = [
    "why", "how do i", "how can i", "how would i", "how do you", "how to",
    "i don't understand", "i dont understand", "don't understand",
    "dont understand", "i'm confused", "im confused", "confused", "confusing",
    "not sure", "i'm not sure", "im not sure", "no idea", "i don't know",
    "i dont know", "don't know how", "dont know how", "what should i do",
    "what do i do", "what am i doing wrong", "what's wrong", "whats wrong",
    "does anyone know", "any idea", "can't figure out", "cant figure out",
    "figure out", "is it possible", "i'm stuck", "im stuck", "stuck",
]

# Cues the paper names for gratitude / positive reaction: "thanks", "finally",
# "yay", "it works now".
GRATITUDE_PHRASES = [
    "thanks", "thank you", "thx", "tysm", "finally", "yay", "yes it works",
    "it works now", "works now", "it worked", "that worked", "perfect",
    "awesome", "amazing", "great", "nice", "appreciate it", "much appreciated",
    "you're the best", "youre the best", "lifesaver", "life saver",
    "that helped", "helped a lot", "glad", "no problem", "happy to help",
]

EMOTION_LABELS = ["Confusion", "Frustration", "Gratitude / Positive Reaction"]
EMOTION_FALLBACK = "Unclear / Neutral"

# ---------------------------------------------------------------------------
# 3b. FRUSTRATION signals (one of the four emotion labels above)
# ---------------------------------------------------------------------------
# Phrase hits OR any of the regex patterns in helpers (repeated punctuation,
# letter elongation, caps-lock shouting) mark a post as Frustration.

FRUSTRATION_PHRASES = [
    "tried everything", "i tried everything", "tried it all", "nothing works",
    "nothing worked", "nothing i do", "still doesn't work", "still does not work",
    "still not working", "won't work", "will not work", "can't get it to work",
    "cant get it to work", "why doesn't", "why does not", "why won't",
    "why wont", "so frustrating", "i'm frustrated", "im frustrated",
    "this is annoying", "so annoying", "driving me crazy", "no idea what",
    "i give up", "hate this", "makes no sense", "doesn't make sense",
]

# Regex patterns compiled in helpers.detect_frustration:
#   - repeated punctuation:   ??  !!  ?!  !?!? ...
#   - letter elongation:      "wooooork", "whyyyy" (a char repeated 3+ times)
#   - caps-lock shouting:     runs of 4+ uppercase letters ("WORK", "WHY")
FRUSTRATION_REPEAT_PUNCT = r"[?!]{2,}"
FRUSTRATION_ELONGATION = r"([a-zA-Z])\1{2,}"
FRUSTRATION_CAPS = r"\b[A-Z]{4,}\b"

# A lone all-caps token is usually a technical term ("POST", "HTML") or a single
# emphasized word ("BEFORE"), not shouting. Require at least this many caps runs
# in one post before treating it as caps-lock frustration.
FRUSTRATION_CAPS_MIN_RUNS = 2

# Markers that helpers.extract_clean_post_text wraps around rendered Scratch
# code. Punctuation / caps inside code blocks are not emotional signals, so the
# frustration detector strips these regions first.
CODE_BLOCK_MARKERS = ("[Scratch code]", "[/Scratch code]")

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
