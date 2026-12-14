import json
from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- CONFIGURAZIONE FASE 1 ---
API_KEY = "INSERISCI_QUI_LA_TUA_API_KEY"

# Individua automaticamente le cartelle "progetto" e "progetto_arte_chiave"
SCRIPT_DIR = Path(__file__).resolve().parent
PROGETTO_DIR = (
    SCRIPT_DIR.parents[1]
    if SCRIPT_DIR.name == "analisi.py" and SCRIPT_DIR.parent.name == "progetto_arte_chiave"
    else Path.cwd()
)
CHIAVE_DIR = PROGETTO_DIR / "progetto_arte_chiave"

# Cerca automaticamente il file JSON dentro "progetto_arte_chiave"
if (CHIAVE_DIR / "dipinti_anonimi.json").exists():
    TEXT_PATH = CHIAVE_DIR / "dipinti_anonimi.json"
elif (CHIAVE_DIR / "dipinti_anomini.json").exists():
    TEXT_PATH = CHIAVE_DIR / "dipinti_anomini.json"
else:
    TEXT_PATH = CHIAVE_DIR / "dipinti_anonimi.json"

COL_ID = "id"
COL_DESC = "descrizione"
ORIG_DIR = CHIAVE_DIR / "immagini_originali"
GEN_DIR = CHIAVE_DIR / "immagini_generate"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
N_CLUSTERS = 4
OUT_DIR = PROGETTO_DIR / "output_tdl" / "fase1_testi"

ID_CANDIDATES = ["id", "ID", "codice", "slug", "file", "filename", "immagine", "titolo"]
DESC_CANDIDATES = [
    "descrizione",
    "descrizione_anonima",
    "testo",
    "testo_anonimo",
    "ekphrasis",
    "summary",
    "caption",
    "content",
]


def _pick_column(columns: list[str], preferred: str, candidates: list[str]) -> str | None:
    if preferred in columns:
        return preferred
    for cand in candidates:
        if cand in columns:
            return cand
    return None


def load_dipinti_anonimi(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"File non trovato: {path}\n"
            f"Controlla il nome esatto del file JSON dentro '{CHIAVE_DIR}'."
        )

    with path.open("r", encoding="utf-8") as f:
        raw: Any = json.load(f)

    if isinstance(raw, list):
        df = pd.DataFrame(raw)
    elif isinstance(raw, dict):
        if len(raw) == 1 and isinstance(next(iter(raw.values())), list):
            df = pd.DataFrame(next(iter(raw.values())))
        else:
            df = pd.DataFrame([
                {"id": k, "descrizione": v} if not isinstance(v, dict) else {"id": k, **v}
                for k, v in raw.items()
            ])
    else:
        raise ValueError("Struttura JSON non riconosciuta")

    cols = list(df.columns)
    found_id = _pick_column(cols, COL_ID, ID_CANDIDATES)
    found_desc = _pick_column(cols, COL_DESC, DESC_CANDIDATES)

    if found_id is None:
        df["id"] = [f"{i + 1:03d}" for i in range(len(df))]
        found_id = "id"

    if found_desc is None:
        str_cols = [c for c in cols if c != found_id and df[c].dtype == object]
        if not str_cols:
            raise ValueError(f"Nessuna colonna testuale trovata. Colonne presenti: {cols}")
        found_desc = str_cols[0]

    df["id"] = df[found_id].astype(str).str.strip()
    df["id_stem"] = df["id"].apply(lambda s: Path(s).stem if "." in s else s)
    df["descrizione"] = df[found_desc].fillna("").astype(str).str.strip()
    return df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Lettura file: {TEXT_PATH}")
    df = load_dipinti_anonimi(TEXT_PATH)

    texts = df["descrizione"].tolist()
    df["n_parole"] = [len(t.split()) for t in texts]
    df["n_caratteri"] = [len(t) for t in texts]

    orig_stems = {p.stem for p in ORIG_DIR.iterdir() if p.suffix.lower() in IMG_EXTS} if ORIG_DIR.exists() else set()
    gen_stems = {p.stem for p in GEN_DIR.iterdir() if p.suffix.lower() in IMG_EXTS} if GEN_DIR.exists() else set()
    df["ha_orig"] = df["id_stem"].isin(orig_stems)
    df["ha_gen"] = df["id_stem"].isin(gen_stems)
    df["coppia_completa"] = df["ha_orig"] & df["ha_gen"]

    # Vettori TF-IDF e similarità del coseno
    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1)
    X_sparse = vectorizer.fit_transform(texts)
    X = X_sparse.toarray()

    df["tfidf_specificita_media"] = [
        float(X_sparse[i].data.mean()) if len(X_sparse[i].data) > 0 else 0.0
        for i in range(X_sparse.shape[0])
    ]

    sim_matrix = cosine_similarity(X_sparse)
    np.fill_diagonal(sim_matrix, np.nan)
    df["coseno_medio_corpus"] = np.nanmean(sim_matrix, axis=1)

    # Clustering non supervisionato (K-means + gerarchico)
    k = min(N_CLUSTERS, len(df))
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(X)

    terms = vectorizer.get_feature_names_out()
    cluster_rows = []
    for c in range(k):
        centroid = kmeans.cluster_centers_[c]
        top_c = [terms[idx] for idx in np.argsort(centroid)[::-1][:8]]
        cluster_rows.append({
            "cluster": c,
            "n_opere": int((df["cluster"] == c).sum()),
            "termini_distintivi": ", ".join(top_c),
        })
    pd.DataFrame(cluster_rows).to_csv(OUT_DIR / "riassunto_cluster.csv", index=False)

    mean_tfidf = np.asarray(X_sparse.mean(axis=0)).ravel()
    top_idx = np.argsort(mean_tfidf)[::-1][:15]
    top_terms = pd.DataFrame({
        "termine": terms[top_idx],
        "tfidf_medio": mean_tfidf[top_idx],
    })
    top_terms.to_csv(OUT_DIR / "top_termini_tfidf.csv", index=False)
    df.to_csv(OUT_DIR / "fase1_testi_risultati.csv", index=False)

    # Grafici Fase 1
    coords = (
        PCA(n_components=2, random_state=42).fit_transform(X)
        if X.shape[1] >= 2
        else np.column_stack([X[:, 0], np.zeros(len(X))])
    )
    linked = linkage(X, method="ward")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    top_plot = top_terms.iloc[::-1]
    axes[0].barh(top_plot["termine"], top_plot["tfidf_medio"])
    axes[0].set_title("Top 15 termini TF-IDF")
    axes[0].set_xlabel("TF-IDF medio")

    sc = axes[1].scatter(coords[:, 0], coords[:, 1], c=df["cluster"], cmap="tab10", alpha=0.85)
    axes[1].set_title(f"K-means (k={k}) su descrizioni (PCA 2D)")
    axes[1].set_xlabel("PC 1")
    axes[1].set_ylabel("PC 2")
    axes[1].legend(*sc.legend_elements(), title="Cluster")

    dendrogram(linked, ax=axes[2], truncate_mode="lastp", p=20, leaf_rotation=90, leaf_font_size=8)
    axes[2].set_title("Dendrogramma gerarchico")
    axes[2].set_xlabel("Gruppi")
    axes[2].set_ylabel("Distanza di Ward")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fase1_grafici_testi.png", dpi=200)
    plt.close()

    print(f"Fase 1 completata! Righe analizzate: {len(df)}")
    print(f"Risultati salvati in: {OUT_DIR}")


if __name__ == "__main__":
    main()