
import argparse, glob, json, os, random, subprocess
 
import numpy as np
import pandas as pd
import soundfile as sf
 
SR = 24000
EXTS = (".mp3", ".ogg", ".wav", ".flac")
TARGET_DB = -23.0
MIN_RMS = 1e-3
 
 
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
    ap.add_argument("--real", required=True, help="dir with extracted real tracks")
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
    ap.add_argument("--kadtk", default="kadtk", help="path to the kadtk executable")
    ap.add_argument("--run", action="store_true", help="also call kadtk")
    ap.add_argument("--model", default="MERT-v1-95M-6",
                    help="kadtk model name; check the README for valid layers")
    args = ap.parse_args()
 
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
        for g in names:
            write(os.path.join(args.out, "gen", g, os.path.basename(src)), x)
            groups[g] = groups.get(g, 0) + 1
    if missing:
        print(f"WARNING: {missing} manifest rows had no wav file (check --gen-dir)")
    for g, n in sorted(groups.items()):
        flag = "   <-- too few clips for a stable KAD, pool or add seeds" if n < 16 else ""
        print(f"gen group {g}: {n} clips{flag}")
 
    if args.run:
        ref = os.path.join(args.out, "ref_A")
        os.makedirs(os.path.join(args.out, "csv"), exist_ok=True)
        jobs = [("floor_B_vs_A", os.path.join(args.out, "ref_B"))]
        jobs += [(g, os.path.join(args.out, "gen", g)) for g in sorted(groups)]
        tables = []
        for name, target in jobs:
            csv = os.path.join(args.out, "csv", f"{name}.csv")
            subprocess.run([args.kadtk, args.model, ref, target, "--csv", csv], check=True)
            if os.path.exists(csv):
                t = pd.read_csv(csv)
                t.insert(0, "group", name)
                tables.append(t)
        if tables:
            pd.concat(tables).to_csv(os.path.join(args.out, "kad_summary.csv"), index=False)
            print("wrote", os.path.join(args.out, "kad_summary.csv"))
 
 
if __name__ == "__main__":
    main()
