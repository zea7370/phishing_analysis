import pandas as pd

def get_100_samples(df):
    """
    Returns 100 samples:
    - 50 Legit (label = 0)
    - 50 Phishing (label = 1)
    Randomly selected for fair evaluation
    """

    legit_df = df[df['label'] == 0].sample(n=50, random_state=42)
    phish_df = df[df['label'] == 1].sample(n=50, random_state=42)

    samples = {}

    for i, (idx, row) in enumerate(legit_df.iterrows()):
        samples[f"L{i}"] = {
            "url": row.get("url", f"https://legit-site-{i}.com"),
            "index": idx,
            "type": "Legit"
        }

    for i, (idx, row) in enumerate(phish_df.iterrows()):
        samples[f"P{i}"] = {
            "url": row.get("url", f"http://phishing-threat-{i}.net/verify"),
            "index": idx,
            "type": "Phish"
        }

    return samples
