
# Audio generation for StableAudio3
import argparse
import inspect
import os
import time
 
import pandas as pd
import soundfile as sf
import torch
from stable_audio_3 import StableAudioModel
 
from common import load_prompts

CKPTS = {"music": ("small-music-base", "small-music"),
         "sfx": ("small-sfx-base", "small-sfx")}
SR_FALLBACK = 44100
 
def to_numpy_audio(audio):
    if isinstance(audio, (tuple, list)):
        audio = audio[0]
    a = torch.as_tensor(audio).float().cpu()
    if a.dim() == 3:
        a = a[0]
    if a.dim() == 1:
        a = a[None]
    a = a / a.abs().max().clamp_min(1e-8)
    return a.T.numpy()
 
def call_generate(model, sig_params, **kw):
    if "seed" not in sig_params and "seed" in kw:
        torch.manual_seed(kw.pop("seed"))
    kw = {k: v for k, v in kw.items() if k in sig_params or "kwargs" in sig_params}
    return model.generate(**kw)
 
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfgs", default="1,3,5,7,9")
    ap.add_argument("--n-seeds", type=int, default=4)
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--steps", type=int, default=50, help="base-model steps")
    ap.add_argument("--negative", default=None,
                    help="optional negative prompt (replaces the unconditional branch = a null variant)")
    ap.add_argument("--domains", default="music,sfx")
    ap.add_argument("--no-posttrained", action="store_true")
    ap.add_argument("--prompts", default=None)
    ap.add_argument("--out", default="runs_sa3")
    ap.add_argument("--apg-scale", type=float, default=1.0, help="1.0 = full APG (SA3 default), 0.0 = vanilla CFG") # This is a pretty late find, but WH2 and Wh3 runs were running with APG enabled.
    args = ap.parse_args(argv)
 
    cfgs = [float(c) for c in args.cfgs.split(",")]
    seeds = [1000 + 17 * i for i in range(args.n_seeds)]
    prompts = load_prompts(args.prompts)
    os.makedirs(args.out, exist_ok=True)
    manifest = os.path.join(args.out, "manifest.csv")
    rows = pd.read_csv(manifest).to_dict("records") if os.path.exists(manifest) else []
    done = {r["path"] for r in rows if os.path.exists(r["path"])}
    null_tag = "neg" if args.negative else "default"

    gtag = "apg" if args.apg_scale == 1.0 else ("cfg" if args.apg_scale == 0.0 else f"apg{args.apg_scale:g}")
    tag = f"{ckpt}_{null_tag}_{gtag}_{pid}_cfg{c:g}_s{seed}"
 
    for domain in args.domains.split(","):
        base_name, post_name = CKPTS[domain]
        dom_prompts = [p for p in prompts if p[1] == domain]
        jobs = [(base_name, "base", args.steps, cfgs)]
        if not args.no_posttrained:
            jobs.append((post_name, "posttrained", 8, [1.0]))
 
        for ckpt, regime, steps, cfg_list in jobs:
            print(f"\n=== loading {ckpt} ===")
            model = StableAudioModel.from_pretrained(ckpt)
            sig = inspect.signature(model.generate).parameters
            print("generate() params:", list(sig))
            sr = getattr(model, "sample_rate", None) or SR_FALLBACK
 
            for pid, dom, spec, prompt in dom_prompts:
                for c in cfg_list:
                    for seed in seeds:
                        tag = f"{ckpt}_{null_tag}_{pid}_cfg{c:g}_s{seed}"
                        path = os.path.join(args.out, tag + ".wav")
                        if path in done:
                            continue
                        t0 = time.perf_counter()
                        with torch.inference_mode():
                            audio = call_generate(model, sig, prompt=prompt, duration=args.duration, steps=steps, cfg_scale=c, apg_scale=args.apg_scale, seed=seed, negative_prompt=args.negative) # Added APG option here.
                        el = time.perf_counter() - t0
                        sf.write(path, to_numpy_audio(audio), sr)
                        rows.append(dict(model=ckpt, regime=regime, null=null_tag, prompt_id=pid, domain=dom, guidance=gtag, apg_scale=args.apg_scale, specificity=spec, prompt=prompt, cfg=c, seed=seed, steps=steps, path=path, elapsed_s=round(el, 2))) # Also added the param.
                        print(f"{tag}  {el:.1f}s")
                        if len(rows) % 10 == 0:
                            pd.DataFrame(rows).to_csv(manifest, index=False)
 
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
 
    pd.DataFrame(rows).to_csv(manifest, index=False)
    print("manifest:", manifest)
 
if __name__ == "__main__":
    main()
