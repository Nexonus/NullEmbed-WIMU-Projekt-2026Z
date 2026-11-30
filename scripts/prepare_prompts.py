import pandas as pd
rows = []

# Ablation: "witch house music" + one phrase from the description
for i, p in enumerate(["high-pitched keyboard effects", "creepy samples",
                       "pitched-down distorted vocals", "noise and drone"], start=6):
    rows.append((f"wh3_a{i}", "music", "ablate", f"witch house music, {p}"))

rows += [ # Descriptions / traits src. Wikipedia:
 ("wh3_w1","music","desc","dark electronic music with high-pitched keyboard effects, heavily layered basslines and trap-style drum loops"),
 ("wh3_w2","music","desc","creepy samples and noise atmospherics with dense reverb over hip-hop drum machines"),
 ("wh3_w3","music","desc","pitched-down distorted vocals over dark synthpop-style lead melodies and dense reverb"),
 ("wh3_w4","music","desc","grisly, nihilistic and dystopic electronic music with drone and noise"),
 ("wh3_w5","music","desc","chopped and screwed electronic music with reverse vocals, noise and heavy reverb"),
]

rows += [("wh3_s1","music","alias","screwgaze"),
         ("wh3_s2","music","alias","drag music"),
         ("wh3_s3","music","alias","haunted house music")]

rows += [("wh3_n1","music","neighbour","shoegaze"),
         ("wh3_n2","music","neighbour","industrial music"),
         ("wh3_n3","music","neighbour","ethereal wave"),
         ("wh3_n4","music","neighbour","chopped and screwed hip hop")]

pd.DataFrame(rows, columns=["id","domain","specificity","prompt"]).to_csv(
    "/kaggle/working/prompts_desc.csv", index=False)
