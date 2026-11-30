
import argparse
import math
import os
import time
 
import pandas as pd
import torch
import torchaudio
 
MODELS = {
    # Stable Audio Open model as our first diffusion network.
    "sao": dict(repo="stabilityai/stable-audio-open-1.0", steps=100,sampler="dpmpp-3m-sde", fn="generate_diffusion_cond",seconds_start=True, variable_length=False),
    # Stable Audio 3 - This is our second model for testing, we're using
    # the base version to avoid the baked post-training CFG for our audio generator.
    "sa3-medium-base": dict(repo="stabilityai/stable-audio-3-medium-base", steps=50, sampler=None, fn="generate_diffusion_cond_inpaint", seconds_start=False, variable_length=True),
}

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
if "load_prompts" not in globals():
    def load_prompts(path=None):
        if not path:
            return list(PROMPTS)
        import pandas as pd
        df = pd.read_csv(path)
        return list(df[["id", "domain", "specificity", "prompt"]].itertuples(index=False, name=None))

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="sao")
    ap.add_argument("--cfgs", default="1,3,5,7,9")
    ap.add_argument("--n-seeds", type=int, default=4)
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--prompts", default=None, help="optional CSV id,domain,specificity,prompt")
    ap.add_argument("--out", default="runs_sweep")
    args = ap.parse_args(argv)
 
    from stable_audio_tools import get_pretrained_model
    from stable_audio_tools.inference import generation as G
 
    spec = MODELS[args.model]
    steps = args.steps or spec["steps"]
    cfgs = [float(c) for c in args.cfgs.split(",")]
    seeds = [1000 + 17 * i for i in range(args.n_seeds)]  # Those will be the same seeds across every cfg scale.
    device = "cuda" if torch.cuda.is_available() else "cpu"
 
    model, cfg = get_pretrained_model(spec["repo"])
    sr = cfg["sample_rate"]
    model = model.to(device)
    if device == "cuda":
        model = model.half()
    gen_fn = getattr(G, spec["fn"])
 
    if spec["variable_length"]:
        sample_size = math.ceil(args.duration * sr / 4096) * 4096
    else:
        sample_size = cfg["sample_size"]  # SAO is fixed-length; generate full, trim after.
 
    out_dir = os.path.join(args.out, args.model)
    os.makedirs(out_dir, exist_ok=True)
    manifest = os.path.join(out_dir, "manifest.csv")
    rows = pd.read_csv(manifest).to_dict("records") if os.path.exists(manifest) else []
    done = {r["path"] for r in rows}
    seed_kw_ok = True
 
    for pid, domain, spec_level, prompt in load_prompts(args.prompts):
        for c in cfgs:
            for seed in seeds:
                path = os.path.join(out_dir, f"{pid}_cfg{c:g}_s{seed}.wav")
                if path in done and os.path.exists(path):
                    continue
                cond = {"prompt": prompt, "seconds_total": args.duration}
                if spec["seconds_start"]:
                    cond["seconds_start"] = 0
                kw = dict(steps=steps, cfg_scale=c, conditioning=[cond],
                          sample_size=sample_size, device=device)
                if spec["sampler"]:
                    kw["sampler_type"] = spec["sampler"]
 
                t0 = time.perf_counter()
                torch.manual_seed(seed)
                if seed_kw_ok:
                    try:
                        audio = gen_fn(model, seed=seed, **kw)
                    except TypeError:
                        seed_kw_ok = False
                        torch.manual_seed(seed)
                        audio = gen_fn(model, **kw)
                else:
                    audio = gen_fn(model, **kw)
                elapsed = time.perf_counter() - t0
 
                a = audio[0].float().cpu()[:, : int(args.duration * sr)]
                a = a / a.abs().max().clamp_min(1e-8)
                torchaudio.save(path, a, sr)
                rows.append(dict(model=args.model, prompt_id=pid, domain=domain,
                                 specificity=spec_level, prompt=prompt, cfg=c, seed=seed,
                                 steps=steps, path=path, elapsed_s=round(elapsed, 2)))
                print(f"{os.path.basename(path)}  {elapsed:.1f}s")
                if len(rows) % 10 == 0:
                    pd.DataFrame(rows).to_csv(manifest, index=False)
 
    pd.DataFrame(rows).to_csv(manifest, index=False)
    print("manifest:", manifest)
 
 
if __name__ == "__main__":
    main()
