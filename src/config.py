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

# Very short / low-content replies routed straight to Off-topic / Unclear
# (the paper flags "+1", "same issue"-style noise). Compared after normalize.
SHORT_REPLY_TOKENS = {
    "+1", "same", "same here", "same issue", "same problem", "bump", "this",
    "agreed", "lol", "ok", "okay", "yes", "no", "true", "^", "^^",
}
SHORT_REPLY_MAX_WORDS = 3  # replies at/under this word count with no rule hit

# ---------------------------------------------------------------------------
# 3. FRUSTRATION signals (binary: Frustration / No Frustration)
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
