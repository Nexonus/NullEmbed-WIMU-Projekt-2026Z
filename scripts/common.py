import pandas as pd

def load_prompts(path):
    """Read prompts CSV with columns id, domain, specificity, prompt."""
    if not path:
        raise ValueError("--prompts is required (e.g. /kaggle/working/prompts_desc.csv)")
    df = pd.read_csv(path)
    return list(df[["id", "domain", "specificity", "prompt"]].itertuples(index=False, name=None))


# Removed gen_sweep, since it was used for previous run with SAO, now it was useless.

# Inital results for this setup - model is more sensitive to bare tags, but additionally it's more likelly to make a better prediction if it's witch house or witch-house. Worse reults for 'witchhouse'
# The descriptive setup gives doesn't give as good results here. Even in terms of human listener it's not as good as it could have been.

#----------------------------
"""
# OLD PROMPTS:

BASE = "heavy sub bass, dark detuned synth, cavernous reverb, moody electronic, trap hi-hats"

PROMPTS = [
    ("wh2_b1", "music", "bare", "witch house"),
    ("wh2_b2", "music", "bare", "witch house music"),
    ("wh2_b3", "music", "bare", "witch-house music"),
    ("wh2_b4", "music", "bare", "witchhouse"),
    ("wh2_b5", "music", "bare", "witch house electronic music"),

    ("wh2_t0", "music", "descriptive", BASE),
    ("wh2_t1", "music", "descriptive", f"{BASE}, 120 BPM, half-time"),
    ("wh2_t2", "music", "descriptive", f"{BASE}, 140 BPM, half-time"),
    ("wh2_t3", "music", "descriptive", f"{BASE}, 160 BPM, half-time"),

    ("wh2_m1", "music", "mixed", f"witch house, {BASE}, 90 BPM, half-time"),

    ("wh2_p1", "music", "parent", "electronic music"),
    ("wh2_k1", "music", "known_genre", "trap music"),
    ("wh2_k2", "music", "known_genre", "vaporwave"),
    ("wh2_c1", "music", "control", "bright acoustic marimba and flute"),
]
"""
