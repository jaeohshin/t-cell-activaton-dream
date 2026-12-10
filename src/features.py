"""Hand-crafted features: Atchley factors + k-mer hashing."""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
AIDX = {a: i for i, a in enumerate(AA)}

# Atchley factors: polarity, secondary structure, molecular size, codon diversity, charge
ATCHLEY = {
 'A':(-0.591,-1.302,-0.733,1.570,-0.146), 'C':(-1.343,0.465,-0.862,-1.020,-0.255),
 'D':(1.050,0.302,-3.656,-0.259,-3.242),  'E':(1.357,-1.453,1.477,0.113,-0.837),
 'F':(-1.006,-0.590,1.891,-0.397,0.412),  'G':(-0.384,1.652,1.330,1.045,2.064),
 'H':(0.336,-0.417,-1.673,-1.474,-0.078), 'I':(-1.239,-0.547,2.131,0.393,0.816),
 'K':(1.831,-0.561,0.533,-0.277,1.648),   'L':(-1.019,-0.987,-1.505,1.266,-0.912),
 'M':(-0.663,-1.524,2.219,-1.005,1.212),  'N':(0.945,0.828,1.299,-0.169,0.933),
 'P':(0.189,2.081,-1.628,0.421,-1.392),   'Q':(0.931,-0.179,-3.005,-0.503,-1.853),
 'R':(1.538,-0.055,1.502,0.440,2.897),    'S':(-0.228,1.399,-4.760,0.670,-2.647),
 'T':(-0.032,0.326,2.213,0.908,1.313),    'V':(-1.337,-0.279,-0.544,1.242,-1.262),
 'W':(-0.595,0.009,0.672,-2.128,-0.184),  'Y':(0.260,0.830,3.097,-0.838,1.512),
}
ZERO = (0.0,) * 5


def atchley_positional(s, L):
    """Fixed-length Atchley encoding, right-padded."""
    v = []
    for i in range(L):
        v.extend(ATCHLEY.get(s[i], ZERO) if i < len(s) else ZERO)
    return v


def atchley_ends(s, k=6):
    """First k and last k residues -- CDR3 ends are germline, the middle is the junction."""
    return atchley_positional(s[:k], k) + atchley_positional(s[-k:] if len(s) >= k else s, k)


def kmer_hash(s, k=3, dim=256):
    v = np.zeros(dim, dtype=np.float32)
    for i in range(max(0, len(s) - k + 1)):
        v[hash(s[i:i + k]) % dim] += 1.0
    return v / max(1.0, len(s))


def featurize(df, use_tcr=True):
    """Returns (X, feature_names). use_tcr=False -> the peptide/HLA-only control."""
    import pandas as pd
    blocks, names = [], []

    pep = np.array([atchley_positional(p, 11) for p in df.peptide], dtype=np.float32)
    blocks.append(pep); names += [f"pep_p{i}_a{j}" for i in range(11) for j in range(5)]
    plen = df.peptide.str.len().to_numpy(dtype=np.float32)[:, None]
    blocks.append(plen); names.append("pep_len")

    hla = np.array([atchley_positional(h, 34) for h in df.hla_pseudo], dtype=np.float32)
    blocks.append(hla); names += [f"hla_p{i}_a{j}" for i in range(34) for j in range(5)]

    if use_tcr:
        for col, tag in [("cdr3b", "b"), ("cdr3a", "a")]:
            s = df[col].fillna("").to_numpy()
            ends = np.array([atchley_ends(x) for x in s], dtype=np.float32)
            blocks.append(ends); names += [f"{tag}_end{i}_a{j}" for i in range(12) for j in range(5)]
            km = np.stack([kmer_hash(x) for x in s])
            blocks.append(km); names += [f"{tag}_k{i}" for i in range(km.shape[1])]
            ln = np.array([len(x) for x in s], dtype=np.float32)[:, None]
            blocks.append(ln); names.append(f"{tag}_len")
        # V/J gene usage as categorical codes
        for col in ["vb", "jb", "va", "ja"]:
            c = pd.Categorical(df[col].fillna("NA")).codes.astype(np.float32)[:, None]
            blocks.append(c); names.append(col)

    X = np.concatenate(blocks, axis=1)
    return X, names
