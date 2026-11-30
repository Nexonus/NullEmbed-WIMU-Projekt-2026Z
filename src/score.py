
import argparse
import os
 
import numpy as np
import pandas as pd
import torch
import torchaudio
from transformers import ClapModel, ClapProcessor

# https://github.com/LAION-AI/CLAP - We'll be using htsat-unfused checkpoint here from HF.
CLAP_ID = "laion/clap-htsat-unfused" 
SR = 48000 # Sample rate 48 kHz for us to generate audio embeddings.
WIN = 10 * SR # And a window size of 10 seconds of our file.

def feats(out):
    if isinstance(out, torch.Tensor):
        return out
    return out.pooler_output if getattr(out, "pooler_output", None) is not None else out[0] 
 
def load_mono48k(path):
    wav, sr = torchaudio.load(path)
    wav = wav.mean(0)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR) # Resample the audio file to 48 kHz if it's freq is different.
    return wav
 
def chunks(wav):
    if len(wav) <= WIN:
        return [wav.numpy()]
    return [wav[i:i + WIN].numpy() for i in range(0, len(wav) - WIN + 1, WIN)]

# Cosine distance is (1 - cos_simmilarity)
# Cosine simmilarity is [a * b] / || a || || b || of a given embedding set.
def mean_pairwise_cos_dist(E): 
    E = E / np.linalg.norm(E, axis=1, keepdims=True) # We're normalizing to an unit vector by applying: E / L2(E) -> E^, where euclidean ||E^|| = 1.
    n = len(E)
    if n < 2: # Our fallback, we can't calc. a distance with less than 2 elements. We don't want to use an infinity for that.
        return np.nan
    S = E @ E.T
    return float(1 - (S.sum() - n) / (n * (n - 1))) # We measure how different a set of embeddings are from eachother.
    # So we take 10 second audio samples and then try to verify how varied are they from eachother. If i have samples A,B what's the semantic difference between
    # these two?
 
def mean_pairwise_l2(X):
    n = len(X)
    if n < 2:
        return np.nan
    d = np.linalg.norm(X[:, None] - X[None], axis=-1) # X[None] chunks in a column, X[:, None] each chunk in a row. So each chunk - every chunk. 
    return float(d.sum() / (n * (n - 1)))
 
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
 
    df = pd.read_csv(args.manifest)
    out_dir = args.out or os.path.dirname(os.path.abspath(args.manifest))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = ClapModel.from_pretrained(CLAP_ID).to(device).eval()
    proc = ClapProcessor.from_pretrained(CLAP_ID)
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=2048, hop_length=480, n_mels=64)
 
    @torch.no_grad()
    def text_emb(texts):
        tok = proc.tokenizer(list(texts), padding=True, return_tensors="pt").to(device)
        e = feats(model.get_text_features(**tok))
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
 
    audio_E, mel_F = [], []
    with torch.no_grad():
        for i, p in enumerate(df["path"]):
            wav = load_mono48k(p)
            inp = proc.feature_extractor(chunks(wav), sampling_rate=SR, return_tensors="pt").to(device)
            e = feats(model.get_audio_features(**inp))
            e = torch.nn.functional.normalize(e, dim=-1).mean(0)
            audio_E.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
            m = torch.log(mel(wav) + 1e-6)
            mel_F.append(torch.cat([m.mean(1), m.std(1)]).numpy())
            if i % 50 == 0:
                print(f"embedded {i}/{len(df)}")
                
    A = np.stack(audio_E)
    M = np.stack(mel_F)
    M = (M - M.mean(0)) / (M.std(0) + 1e-8)
 
    T = text_emb(df["prompt"])
    df["clap_prompt"] = (A * T).sum(1)
    if "target_phrase" in df:
        df["clap_target"] = (A * text_emb(df["target_phrase"].fillna(""))).sum(1) # Rows with no target phrase get an embedding of na: "" which is just an empty string.
 
    group_cols = [c for c in ["model", "null", "label", "prompt_id", "prompt", "cfg"] if c in df]
    recs = []
    for key, idx in df.groupby(group_cols, dropna=False).groups.items(): 
        idx = np.asarray(list(idx))
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(group_cols, key))
        r["n"] = len(idx)
        r["clap_prompt_mean"] = df.loc[idx, "clap_prompt"].mean()
        r["clap_prompt_seed_sd"] = df.loc[idx, "clap_prompt"].std()
        if "clap_target" in df:
            r["clap_target_mean"] = df.loc[idx, "clap_target"].mean()
        r["div_clap"] = mean_pairwise_cos_dist(A[idx])
        r["div_mel"] = mean_pairwise_l2(M[idx])
        recs.append(r)
    summ = pd.DataFrame(recs) 
 
    df.to_csv(os.path.join(out_dir, "scores_per_clip.csv"), index=False)
    summ.to_csv(os.path.join(out_dir, "scores_per_group.csv"), index=False)
    np.save(os.path.join(out_dir, "clap_audio_emb.npy"), A)
    print(summ.to_string(index=False, max_colwidth=40))
 
    if "cfg" in summ:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        by = ["model", "cfg"] + (["null"] if "null" in summ else []) + (["domain"] if "domain" in df else [])
        if "domain" in df:
            summ = summ.merge(df[["prompt_id", "domain"]].drop_duplicates(), on="prompt_id")
        agg = summ.groupby(by)[["clap_prompt_mean", "div_clap", "div_mel"]].agg(["mean", "sem"]).reset_index()
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        for ax, met in zip(axes, ["clap_prompt_mean", "div_clap", "div_mel"]):
            for lab, g in agg.groupby([b for b in by if b != "cfg"]):
                ax.errorbar(g["cfg"], g[(met, "mean")], yerr=g[(met, "sem")], marker="o", capsize=3,
                            label=" / ".join(map(str, lab if isinstance(lab, tuple) else (lab,))))
            ax.set_xlabel("guidance scale")
            ax.set_title(met)
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "curves.png"), dpi=130)
        print("plot:", os.path.join(out_dir, "curves.png"))
 
if __name__ == "__main__":
    main()
