import json
from pathlib import Path
from typing import Any
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Disabilita il limite di pixel per dipinti Wikipedia ad altissima risoluzione
Image.MAX_IMAGE_PIXELS = None

# --- CONFIGURAZIONE FASE 2 ---
API_KEY = "AQ.Ab8RN6KP_O7jnEZEznnYUpuAwUSosnSnz-rjecwo8CU13yuJzg"

SCRIPT_DIR = Path(__file__).resolve().parent
PROGETTO_DIR = (
    SCRIPT_DIR.parents[1]
    if SCRIPT_DIR.name == "analisi.py" and SCRIPT_DIR.parent.name == "progetto_arte_chiave"
    else Path.cwd()
)
CHIAVE_DIR = PROGETTO_DIR / "progetto_arte_chiave"

FASE1_CSV = PROGETTO_DIR / "output_tdl" / "fase1_testi" / "fase1_testi_risultati.csv"
TEXT_PATH = CHIAVE_DIR / "opere_anonime.json"

DIPINTI_DIR = CHIAVE_DIR / "DIPINTI 100 OPERE"
ORIG_DIR = DIPINTI_DIR / "originali_100_descrizioni"
GEN_DIR = DIPINTI_DIR / "generate_100_ descrizioni"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

N_VIS_CLUSTERS = 4
OUT_DIR = PROGETTO_DIR / "output_tdl" / "fase2_visivo_cluster"


def resolve_gen_dir(preferred: Path, search_roots: list[Path]) -> Path:
    if preferred.exists():
        return preferred
    candidates: list[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_dir() and "analis" not in str(p).lower() and "output_tdl" not in str(p).lower():
                name_low = p.name.lower()
                if "generat" in name_low or ("100" in name_low and "orig" not in name_low):
                    img_count = sum(1 for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS)
                    if img_count > 0:
                        candidates.append(p)
    if candidates:
        candidates.sort(
            key=lambda x: sum(1 for f in x.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS),
            reverse=True,
        )
        return candidates[0]
    return preferred


def index_images(folder: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    if not folder.exists():
        print(f"ATTENZIONE: cartella non trovata -> {folder}")
        return mapping
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            stem = p.stem.lower()
            mapping.setdefault(stem, p)
            cleaned = (
                stem.replace("_orig", "")
                .replace("_gen", "")
                .replace("_generated", "")
                .replace("originale_", "")
                .replace("generata_", "")
                .strip("_- ")
            )
            if cleaned:
                mapping.setdefault(cleaned, p)
            digits = "".join(ch for ch in stem if ch.isdigit())
            if digits:
                mapping.setdefault(digits.lstrip("0") or "0", p)
                mapping.setdefault(digits.zfill(3), p)
    return mapping


def find_image_for_id(id_val: str, index: dict[str, Path]) -> Path | None:
    s = str(id_val).strip().lower()
    stem = Path(s).stem
    candidates = [s, stem]
    digits = "".join(ch for ch in stem if ch.isdigit())
    if digits:
        candidates.append(digits.lstrip("0") or "0")
        candidates.append(digits.zfill(3))
    for cand in candidates:
        if cand in index:
            return index[cand]
    if digits:
        num_clean = digits.lstrip("0") or "0"
        for key, path in index.items():
            key_digits = "".join(ch for ch in key if ch.isdigit()).lstrip("0") or "0"
            if key_digits == num_clean:
                return path
    return None


def compute_image_metrics(img_path: Path) -> dict[str, float]:
    with Image.open(img_path) as im:
        rgb_pil = im.convert("RGB")
        rgb_pil.thumbnail((640, 640))
        rgb = np.asarray(rgb_pil, dtype=np.float32)

    r_mean = float(rgb[:, :, 0].mean())
    g_mean = float(rgb[:, :, 1].mean())
    b_mean = float(rgb[:, :, 2].mean())

    luminance = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    luminosita = float(luminance.mean())
    contrasto = float(luminance.std())

    hsv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2HSV)
    saturazione = float(hsv[:, :, 1].mean() / 255.0 * 100.0)

    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel_edge = float(sobel_mag.mean())

    return {
        "r_medio": round(r_mean, 2),
        "g_medio": round(g_mean, 2),
        "b_medio": round(b_mean, 2),
        "luminosita": round(luminosita, 2),
        "contrasto": round(contrasto, 2),
        "saturazione": round(saturazione, 2),
        "sobel_edge": round(sobel_edge, 2),
    }


def load_base_dataframe() -> pd.DataFrame:
    if FASE1_CSV.exists():
        df = pd.read_csv(FASE1_CSV)
    elif TEXT_PATH.exists():
        with TEXT_PATH.open("r", encoding="utf-8") as f:
            raw: Any = json.load(f)
        records = raw if isinstance(raw, list) else list(raw.values())
        df = pd.DataFrame(records)
        if "ID_Opera" in df.columns:
            df["id"] = df["ID_Opera"].astype(str)
        elif "id" not in df.columns:
            df["id"] = [f"{i + 1:03d}" for i in range(len(df))]
        df["cluster"] = 0
    else:
        raise FileNotFoundError(
            f"Non trovo né {FASE1_CSV} né {TEXT_PATH}. Esegui prima fase1_testi.py."
        )

    if "id" not in df.columns:
        if "ID_Opera" in df.columns:
            df["id"] = df["ID_Opera"].astype(str)
        else:
            df["id"] = [f"{i + 1:03d}" for i in range(len(df))]
    df["id"] = df["id"].astype(str).str.strip()
    if "cluster" not in df.columns:
        df["cluster"] = 0
    return df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_base_dataframe()

    gen_dir_actual = resolve_gen_dir(GEN_DIR, [DIPINTI_DIR, CHIAVE_DIR, PROGETTO_DIR])
    print("Analisi immagini in corso (attendi il completamento senza interrompere)...")
    print(f"Cartella originali: {ORIG_DIR}")
    print(f"Cartella generate:  {gen_dir_actual}")

    orig_index = index_images(ORIG_DIR)
    gen_index = index_images(gen_dir_actual)

    rows: list[dict[str, Any]] = []
    trovate_orig = 0
    trovate_gen = 0
    tot = len(df)

    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        if idx == 1 or idx % 10 == 0 or idx == tot:
            print(f"Elaborazione coppia {idx}/{tot}...")

        op_id = row["id"]
        p_orig = find_image_for_id(op_id, orig_index)
        p_gen = find_image_for_id(op_id, gen_index)

        record: dict[str, Any] = {
            "id": op_id,
            "ha_orig_file": p_orig is not None,
            "ha_gen_file": p_gen is not None,
            "file_orig": p_orig.name if p_orig else "",
            "file_gen": p_gen.name if p_gen else "",
        }

        m_orig = compute_image_metrics(p_orig) if p_orig else None
        m_gen = compute_image_metrics(p_gen) if p_gen else None

        if m_orig:
            trovate_orig += 1
            for k, v in m_orig.items():
                record[f"{k}_orig"] = v
        if m_gen:
            trovate_gen += 1
            for k, v in m_gen.items():
                record[f"{k}_gen"] = v

        if m_orig and m_gen:
            record["delta_rgb"] = round(
                float(np.sqrt(
                    (m_gen["r_medio"] - m_orig["r_medio"]) ** 2
                    + (m_gen["g_medio"] - m_orig["g_medio"]) ** 2
                    + (m_gen["b_medio"] - m_orig["b_medio"]) ** 2
                )),
                2,
            )
            for metric_key in ["luminosita", "contrasto", "saturazione", "sobel_edge"]:
                record[f"delta_{metric_key}"] = round(m_gen[metric_key] - m_orig[metric_key], 2)

        rows.append(record)

    vis_df = pd.DataFrame(rows)
    merged = pd.merge(df, vis_df, on="id", how="left", suffixes=("", "_vis"))

    vis_feature_cols = [
        c for c in [
            "r_medio_gen", "g_medio_gen", "b_medio_gen",
            "luminosita_gen", "contrasto_gen", "saturazione_gen", "sobel_edge_gen",
            "delta_rgb", "delta_luminosita", "delta_contrasto", "delta_saturazione", "delta_sobel_edge",
        ]
        if c in merged.columns
    ]
    valid_mask = merged[vis_feature_cols].notna().all(axis=1)
    merged["cluster_visivo"] = np.nan
    if valid_mask.sum() >= N_VIS_CLUSTERS:
        k_vis = min(N_VIS_CLUSTERS, int(valid_mask.sum()))
        scaler = StandardScaler()
        X_vis = scaler.fit_transform(merged.loc[valid_mask, vis_feature_cols])
        km_vis = KMeans(n_clusters=k_vis, random_state=42, n_init=10)
        merged.loc[valid_mask, "cluster_visivo"] = km_vis.fit_predict(X_vis)

    merged.to_csv(OUT_DIR / "fase2_visivo_risultati.csv", index=False)

    summary_cols = [
        c for c in [
            "luminosita_orig", "luminosita_gen", "delta_luminosita",
            "contrasto_orig", "contrasto_gen", "delta_contrasto",
            "saturazione_orig", "saturazione_gen", "delta_saturazione",
            "sobel_edge_orig", "sobel_edge_gen", "delta_sobel_edge",
            "delta_rgb",
        ]
        if c in merged.columns
    ]
    cluster_summary = (
        merged.groupby("cluster", dropna=False)[summary_cols]
        .mean(numeric_only=True)
        .round(2)
        .reset_index()
    )
    cluster_summary["n_opere"] = merged.groupby("cluster", dropna=False)["id"].count().values
    cluster_summary.to_csv(OUT_DIR / "riassunto_visivo_per_cluster.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    if "luminosita_orig" in merged.columns and "luminosita_gen" in merged.columns:
        means_lum = merged.groupby("cluster")[["luminosita_orig", "luminosita_gen"]].mean()
        means_lum.plot(kind="bar", ax=axes[0, 0], color=["#2b5c8f", "#c45b33"])
        axes[0, 0].set_title("Luminosità media: Originale vs Generata (per cluster testo)")
        axes[0, 0].set_xlabel("Cluster testuale (Fase 1)")
        axes[0, 0].set_ylabel("Luminosità (0-255)")
        axes[0, 0].tick_params(axis="x", rotation=0)
        axes[0, 0].legend(["Originale", "Generata"])

    if "saturazione_orig" in merged.columns and "saturazione_gen" in merged.columns:
        means_sat = merged.groupby("cluster")[["saturazione_orig", "saturazione_gen"]].mean()
        means_sat.plot(kind="bar", ax=axes[0, 1], color=["#3a8f6e", "#d49b27"])
        axes[0, 1].set_title("Saturazione media (%): Originale vs Generata")
        axes[0, 1].set_xlabel("Cluster testuale (Fase 1)")
        axes[0, 1].set_ylabel("Saturazione (%)")
        axes[0, 1].tick_params(axis="x", rotation=0)
        axes[0, 1].legend(["Originale", "Generata"])

    if "sobel_edge_orig" in merged.columns and "sobel_edge_gen" in merged.columns:
        valid_edge = merged.dropna(subset=["sobel_edge_orig", "sobel_edge_gen"])
        axes[1, 0].scatter(
            valid_edge["sobel_edge_orig"],
            valid_edge["sobel_edge_gen"],
            c=valid_edge["cluster"],
            cmap="tab10",
            alpha=0.8,
        )
        max_e = max(
            float(valid_edge["sobel_edge_orig"].max()) if len(valid_edge) else 1.0,
            float(valid_edge["sobel_edge_gen"].max()) if len(valid_edge) else 1.0,
        )
        axes[1, 0].plot([0, max_e], [0, max_e], linestyle="--", color="gray", label="Identità (Gen = Orig)")
        axes[1, 0].set_title("Intensità contorni (Sobel): Originale vs Generata")
        axes[1, 0].set_xlabel("Sobel Originale")
        axes[1, 0].set_ylabel("Sobel Generata")
        axes[1, 0].legend()

    if "delta_rgb" in merged.columns:
        merged.boxplot(column="delta_rgb", by="cluster", ax=axes[1, 1])
        axes[1, 1].set_title("Distanza cromatica (Delta RGB) per cluster testuale")
        axes[1, 1].set_xlabel("Cluster testuale (Fase 1)")
        axes[1, 1].set_ylabel("Distanza euclidea RGB")
        plt.suptitle("")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fase2_grafici_visivi.png", dpi=200)
    plt.close()

    print(f"Fase 2 completata! Immagini originali trovate: {trovate_orig}/{len(df)} | generate: {trovate_gen}/{len(df)}")
    print("\n--- Riepilogo Visivo per Cluster Testuale ---")
    print(cluster_summary.to_string(index=False))
    print(f"\nFile salvati in: {OUT_DIR}")


if __name__ == "__main__":
    main()