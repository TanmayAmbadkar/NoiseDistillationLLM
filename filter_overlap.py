import pandas as pd
df = pd.read_csv("topic_b_category_collisions_multi.csv")
df = df[df["Is_Bidirectional"]]
df = df[df["Max_Ratio"] > 5.0]

def has_overlap(s1, s2):
    w1 = set(s1.lower().split())
    w2 = set(s2.lower().split())
    # handle hyphens
    w1.update(s1.lower().replace("-", " ").split())
    w2.update(s2.lower().replace("-", " ").split())
    return len(w1.intersection(w2)) > 0

df["Overlap"] = df.apply(lambda r: has_overlap(r["Source"], r["Target"]), axis=1)
df_clean = df[~df["Overlap"]]
df_clean = df_clean.sort_values("Mean_Ratio", ascending=False)
for _, r in df_clean.head(20).iterrows():
    print(f"[{r['Model']}] {r['Source']} <-> {r['Target']} | Fwd: {r['Fwd_Ratio']:.1f} | Bwd: {r['Bwd_Ratio']:.1f}")
