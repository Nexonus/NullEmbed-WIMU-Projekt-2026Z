import argparse, glob, os, json
import numpy as np, pandas as pd, soundfile as sf, librosa
from audiobox_aesthetics.infer import initialize_predictor

TARGET_DB = -23.0

def rms_norm(x):
    g = 10 ** (TARGET_DB / 20) / np.sqrt(np.mean(x ** 2) + 1e-12)
    return np.clip(x * g, -1, 1)

def prep(src, dst, offset=0.0, dur=10.0):
    x, sr = librosa.load(src, sr=None, mono=True, offset=offset, duration=dur)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    sf.write(dst, rms_norm(x), sr)
    return len(x) / sr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", help="generation manifest.csv")
    ap.add_argument("--gen-dir", help="folder with the generated wavs (found by file name)")
    ap.add_argument("--real", help="folder with real tracks (scores the reference instead)")
    ap.add_argument("--max-windows", type=int, default=10, help="10 s windows per real track")
    ap.add_argument("--tmp", default="/tmp/aes_tmp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    rows = []
    if args.real:
        tracks = sorted(p for p in glob.glob(os.path.join(args.real, "**", "*"), recursive=True)
                        if p.lower().endswith((".mp3", ".ogg", ".wav", ".flac")))
        for t in tracks:
            total = librosa.get_duration(path=t)
            starts = np.arange(0, total - 10, 10)[: args.max_windows]
            for j, s in enumerate(starts):
                dst = os.path.join(args.tmp, "real", f"{os.path.basename(t)[:40]}_w{j:03d}.wav")
                prep(t, dst, offset=float(s))
                rows.append(dict(track=os.path.basename(t), window=j, aes_path=dst))
    else:
        df = pd.read_csv(args.manifest)
        index = {os.path.basename(p): p for p in glob.glob(os.path.join(args.gen_dir, "**", "*.wav"), recursive=True)}
        for r in df.to_dict("records"):
            src = index.get(os.path.basename(r["path"]))
            if not src:
                continue
            dst = os.path.join(args.tmp, "gen", os.path.basename(src))
            prep(src, dst)
            rows.append({**r, "aes_path": dst})

    pred = initialize_predictor()
    scores = []
    for i in range(0, len(rows), args.batch):
        scores += pred.forward([{"path": r["aes_path"]} for r in rows[i:i + args.batch]])
        print(f"scored {min(i + args.batch, len(rows))}/{len(rows)}")
    out = pd.concat([pd.DataFrame(rows), pd.DataFrame(scores)], axis=1)
    out.to_csv(args.out, index=False)
    print("wrote", args.out)
    if "cfg" in out:
        print(out.groupby(["specificity", "cfg"])[["PQ", "PC", "CE", "CU"]].mean().round(2))
    else:
        print(out[["PQ", "PC", "CE", "CU"]].describe().round(2))

if __name__ == "__main__":
    main()
