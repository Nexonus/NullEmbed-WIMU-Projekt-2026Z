

import argparse, glob, json, os, random, shutil, subprocess
 
import numpy as np
import pandas as pd
import soundfile as sf
 
SR = 24000                      # MERT input rate
EXTS = (".mp3", ".ogg", ".wav", ".flac")
TARGET_DB = -23.0               # RMS level for every clip
MIN_RMS = 1e-3                  # skip near-silent windows (~ -60 dBFS)
 
 
def load_mono(path):
    """Decode ANY format to mono float32 at SR with a single ffmpeg call.
    Real (mp3/ogg) and generated (wav) clips go through exactly the same decode and
    resample path, so the codec/resampler can't become a real-vs-generated confound."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", path,
           "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    out = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()
 
 
def rms_norm(x):
    g = 10 ** (TARGET_DB / 20) / np.sqrt(np.mean(x ** 2) + 1e-12)
    return np.clip(x * g, -1.0, 1.0)
 
 
def write(path, x):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, rms_norm(x), SR, subtype="PCM_16")
 
 
def collect_real(real_dir):
    files = sorted(p for p in glob.glob(os.path.join(real_dir, "**", "*"), recursive=True)
                   if p.lower().endswith(EXTS))
    print(f"real tracks: {len(files)}")
    return files
 
 
def cut_windows(x, win):
    n = win * SR
    out = []
    for i in range(len(x) // n):
        seg = x[i * n:(i + 1) * n]
        if np.sqrt(np.mean(seg ** 2)) > MIN_RMS:
            out.append(seg)
    return out
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default=None, help="dir with extracted real tracks (not needed with --ref-from)")
    ap.add_argument("--manifest", required=True, help="generation manifest.csv")
    ap.add_argument("--win", type=int, required=True, help="clip length in seconds (10 or 30)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--regime", default="base", help="which manifest regime to use (base / posttrained / all)")
    ap.add_argument("--gen-dir", default=None,
                    help="dir holding the generated wavs (e.g. the Kaggle input dataset). "
                         "Files are found by name, so stale paths in the manifest don't matter")
    ap.add_argument("--pool", action="append", default=[],
                    help="extra pooled group, NAME=spec1,spec2 (e.g. wh=bare,descriptive,mixed). "
                         "Do not pool controls with witch-house prompts")
    ap.add_argument("--all-cfg", action="store_true",
                    help="also write each group pooled over all cfgs (..._cfgALL), "
                         "for stable group-vs-group comparisons")
    ap.add_argument("--min-clips", type=int, default=0,
                    help="drop per-cfg groups with fewer clips than this (cfgALL groups are kept); "
                         "saves disk and time. Use with --all-cfg")
    ap.add_argument("--ref-from", default=None,
                    help="reuse ref_A / ref_B (and their cached embeddings) from an earlier --out dir "
                         "instead of decoding and cutting the real tracks again. Saves disk and time, "
                         "and guarantees both models are compared against the identical reference")
    ap.add_argument("--cleanup", action="store_true",
                    help="after each generated group is scored, delete its folder (wavs + kadtk's "
                         "convert/ and embeddings/ copies). Results stay in csv/ and kad_summary.csv")
    ap.add_argument("--by-prompt", action="store_true",
                    help="also write one pooled-over-cfg group per prompt_id (..._P-<id>_cfgALL)")
    ap.add_argument("--only-by-prompt", action="store_true",
                    help="write ONLY the per-prompt groups (implies --by-prompt)")
    ap.add_argument("--kadtk", default="kadtk", help="path to the kadtk executable")
    ap.add_argument("--run", action="store_true", help="also call kadtk")
    ap.add_argument("--model", default="MERT-v1-95M-6",
                    help="kadtk model name; check the README for valid layers")
    args = ap.parse_args()
    if not args.ref_from and not args.real:
        ap.error("--real is required unless --ref-from is given")
    csv_dir = os.path.join(args.out, "csv")
    if args.run and os.path.isdir(csv_dir) and os.listdir(csv_dir):
        ap.error(f"{csv_dir} already has results; use a new --out folder")
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "run_args.json"), "w"), indent=1)
    
    os.makedirs(args.out, exist_ok=True)
    if args.ref_from:
        ref_A = os.path.join(args.ref_from, "ref_A")
        ref_B = os.path.join(args.ref_from, "ref_B")
        for d in (ref_A, ref_B):
            assert os.path.isdir(d), f"--ref-from: {d} not found"
        print(f"reusing reference windows from {args.ref_from} "
              f"(A: {len(glob.glob(os.path.join(ref_A, '*.wav')))} windows, "
              f"B: {len(glob.glob(os.path.join(ref_B, '*.wav')))} windows)")
    else:
        ref_A, ref_B = os.path.join(args.out, "ref_A"), os.path.join(args.out, "ref_B")
        tracks = collect_real(args.real)
        decoded = {p: load_mono(p) for p in tracks}
        durs = sorted((len(x) / SR, os.path.basename(p)) for p, x in decoded.items())
        for (d1, n1), (d2, n2) in zip(durs, durs[1:]):
            if abs(d1 - d2) < 0.5:
                print(f"WARNING similar duration ({d1:.1f}s vs {d2:.1f}s): {n1} / {n2} - possible duplicate?")
 
        order = sorted(tracks)
        random.Random(args.seed).shuffle(order)
        half = len(order) // 2
        split = {"A": order[:half], "B": order[half:]}
        os.makedirs(args.out, exist_ok=True)
        json.dump({k: [os.path.basename(p) for p in v] for k, v in split.items()},
                  open(os.path.join(args.out, "split.json"), "w"), indent=1)
 
        for name, plist in split.items():
            n = 0
            for p in plist:
                for j, seg in enumerate(cut_windows(decoded[p], args.win)):
                    stem = os.path.splitext(os.path.basename(p))[0][:40].replace(" ", "_")
                    write(os.path.join(args.out, f"ref_{name}", f"{stem}_w{j:03d}.wav"), seg)
                    n += 1
            print(f"ref_{name}: {len(plist)} tracks -> {n} windows of {args.win}s")
 
    df = pd.read_csv(args.manifest)
    if args.regime != "all" and "regime" in df:
        df = df[df["regime"] == args.regime]
    print("clips per specificity in manifest:\n", df.groupby("specificity").size().to_string())
    index = {}
    if args.gen_dir:
        for p in glob.glob(os.path.join(args.gen_dir, "**", "*.wav"), recursive=True):
            index[os.path.basename(p)] = p
    pools = {}
    for spec in args.pool:
        pname, specs = spec.split("=")
        pools[pname] = set(specs.split(","))
 
    n_need = args.win * SR
    groups, missing = {}, 0
    for _, r in df.iterrows():
        src = index.get(os.path.basename(r["path"])) if args.gen_dir else r["path"]
        if not src or not os.path.exists(src):
            missing += 1
            continue
        x = load_mono(src)
        if len(x) < 0.98 * n_need:
            print("skip (too short):", src)
            continue
        x = x[:n_need]
        regime = r.get("regime", "base")
        names = [f"{regime}_{r['specificity']}_cfg{r['cfg']:g}"]
        names += [f"{regime}_POOL-{pn}_cfg{r['cfg']:g}" for pn, ss in pools.items()
                  if r["specificity"] in ss]
        if args.all_cfg:
            names += [n.rsplit("_cfg", 1)[0] + "_cfgALL" for n in list(names)]
        if args.by_prompt or args.only_by_prompt:
            pn = f"{regime}_P-{r['prompt_id']}_cfgALL"
            names = [pn] if args.only_by_prompt else names + [pn]
        for g in names:
            write(os.path.join(args.out, "gen", g, os.path.basename(src)), x)
            groups[g] = groups.get(g, 0) + 1
    if missing:
        print(f"WARNING: {missing} manifest rows had no wav file (check --gen-dir)")
    if args.min_clips:
        small = [g for g, n in groups.items() if n < args.min_clips and not g.endswith("_cfgALL")]
        for g in small:
            shutil.rmtree(os.path.join(args.out, "gen", g), ignore_errors=True)
            del groups[g]
        print(f"dropped {len(small)} per-cfg groups with < {args.min_clips} clips")
    for g, n in sorted(groups.items()):
        flag = "   <-- too few clips for a stable KAD, pool or add seeds" if n < 16 else ""
        print(f"gen group {g}: {n} clips{flag}")
 
    if args.run:
        ref = ref_A
        os.makedirs(os.path.join(args.out, "csv"), exist_ok=True)
        jobs = [("floor_B_vs_A", ref_B)]
        jobs += [(g, os.path.join(args.out, "gen", g)) for g in sorted(groups)]
        tables = []
        for name, target in jobs:
            csv = os.path.join(args.out, "csv", f"{name}.csv")
            subprocess.run([args.kadtk, args.model, ref, target, "--csv", csv], check=True)
            if os.path.exists(csv):
                t = pd.read_csv(csv)
                t.insert(0, "group", name)
                tables.append(t)
            if args.cleanup and name != "floor_B_vs_A":
                shutil.rmtree(target, ignore_errors=True)
        if tables:
            pd.concat(tables).to_csv(os.path.join(args.out, "kad_summary.csv"), index=False)
            print("wrote", os.path.join(args.out, "kad_summary.csv"))
 
 
if __name__ == "__main__":
    main()
