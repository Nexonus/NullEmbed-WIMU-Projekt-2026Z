
# Audio generation for MusicGen
import argparse
import os
import time
 
import pandas as pd
import soundfile as sf
import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration
 
from gen_sweep import load_prompts
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="facebook/musicgen-small")
    ap.add_argument("--cfgs", default="1,3,5,7")
    ap.add_argument("--n-seeds", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4, help="clips generated per generate() call")
    ap.add_argument("--fp16", action="store_true", help="half precision (check quality by ear)")
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--prompts", default=None)
    ap.add_argument("--out", default="runs_musicgen")
    args = ap.parse_args()
 
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    dtype = torch.float16 if (args.fp16 and device == "cuda") else torch.float32
    proc = AutoProcessor.from_pretrained(args.ckpt)
    model = MusicgenForConditionalGeneration.from_pretrained(args.ckpt, torch_dtype=dtype)
    model = model.to(device).eval()
    sr = model.config.audio_encoder.sampling_rate
    frame_rate = getattr(model.config.audio_encoder, "frame_rate", 50)
    max_new_tokens = int(round(args.duration * frame_rate))
 
    cfgs = [float(c) for c in args.cfgs.split(",")]
    seeds = [1000 + 17 * i for i in range(args.n_seeds)]  # Same seeds!
    os.makedirs(args.out, exist_ok=True)
    manifest = os.path.join(args.out, "manifest.csv")
    rows = pd.read_csv(manifest).to_dict("records") if os.path.exists(manifest) else []
    done = {r["path"] for r in rows if os.path.exists(r["path"])}
    name = args.ckpt.split("/")[-1]
 
    for pid, domain, spec, prompt in load_prompts(args.prompts):
        for c in cfgs:
            todo = [(s, os.path.join(args.out, f"{name}_{pid}_cfg{c:g}_s{s}.wav"))
                    for s in seeds]
            todo = [(s, p) for s, p in todo if p not in done]
            for i in range(0, len(todo), args.batch):
                chunk = todo[i:i + args.batch]
                inputs = proc(text=[prompt] * len(chunk), padding=True,
                              return_tensors="pt").to(device)
                torch.manual_seed(chunk[0][0])
                t0 = time.perf_counter()
                with torch.inference_mode():
                    audio = model.generate(**inputs, do_sample=True, guidance_scale=c,
                                           max_new_tokens=max_new_tokens)
                el = (time.perf_counter() - t0) / len(chunk)
                for j, (seed, path) in enumerate(chunk):
                    a = audio[j, 0].float().cpu()
                    a = (a / a.abs().max().clamp_min(1e-8)).numpy()
                    sf.write(path, a, sr)
                    rows.append(dict(model=name, regime="base", null="default", prompt_id=pid,
                                     domain=domain, specificity=spec, prompt=prompt, cfg=c,
                                     seed=seed, steps=max_new_tokens, path=path,
                                     elapsed_s=round(el, 2)))
                print(f"{pid} cfg{c:g} x{len(chunk)}  {el:.1f}s/clip")
                pd.DataFrame(rows).to_csv(manifest, index=False)
 
    pd.DataFrame(rows).to_csv(manifest, index=False)
    print("manifest:", manifest)
 
 
if __name__ == "__main__":
    main()
