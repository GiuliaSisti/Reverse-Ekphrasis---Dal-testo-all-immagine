import json
from pathlib import Path
from typing import Any
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

# Disabilita il limite di pixel per dipinti Wikipedia ad altissima risoluzione
Image.MAX_IMAGE_PIXELS = None

# --- CONFIGURAZIONE FASE 3 ---
API_KEY = "AQ.Ab8RN6KP_O7jnEZEznnYUpuAwUSosnSnz-rjecwo8CU13yuJzg"

SCRIPT_DIR = Path(__file__).resolve().parent
PROGETTO_DIR = (
    SCRIPT_DIR.parents[1]
    if SCRIPT_DIR.name == "analisi.py" and SCRIPT_DIR.parent.name == "progetto_arte_chiave"
    else Path.cwd()
)
CHIAVE_DIR = PROGETTO_DIR / "progetto_arte_chiave"

FASE2_CSV = PROGETTO_DIR / "output_tdl" / "fase2_visivo_cluster" / "fase2_visivo_risultati.csv"
FASE1_CSV = PROGETTO_DIR / "output_tdl" / "fase1_testi" / "fase1_testi_risultati.csv"
TEXT_PATH = CHIAVE_DIR / "opere_anonime.json"

DIPINTI_DIR = CHIAVE_DIR / "DIPINTI 100 OPERE"
ORIG_DIR = DIPINTI_DIR / "originali_100_descrizioni"
GEN_DIR = DIPINTI_DIR / "generate_100_ descrizioni"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

OUT_DIR = PROGETTO_DIR / "output_tdl" / "fase3_correlazioni_casi"

FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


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


def short_id_label(id_val: Any) -> str:
    s = str(id_val).strip()
    digits = "".join(ch for ch in s if ch.isdigit())
    if digits:
        return digits.zfill(3)
    return s[:12]


def analyze_concrete_visuals(img_path: Path) -> dict[str, Any]:
    with Image.open(img_path) as im:
        rgb_pil = im.convert("RGB")
        rgb_pil.thumbnail((720, 720))
        rgb = np.asarray(rgb_pil, dtype=np.float32)

    gray_u8 = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gray_f = gray_u8.astype(np.float32)

    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    saliency = np.sqrt(gx**2 + gy**2)
    total_sal = float(saliency.sum()) + 1e-6

    w = saliency.shape[1]
    h = saliency.shape[0]
    w1, w2 = w // 3, (2 * w) // 3
    h1, h2 = h // 3, (2 * h) // 3

    peso_sx = float(saliency[:, :w1].sum() / total_sal * 100.0)
    peso_cx = float(saliency[:, w1:w2].sum() / total_sal * 100.0)
    peso_dx = float(saliency[:, w2:].sum() / total_sal * 100.0)
    terzi_centro = float(saliency[h1:h2, w1:w2].sum() / total_sal * 100.0)

    volti_count = 0
    if not FACE_CASCADE.empty():
        faces = FACE_CASCADE.detectMultiScale(
            gray_u8,
            scaleFactor=1.12,
            minNeighbors=4,
            minSize=(24, 24),
        )
        volti_count = int(len(faces))

    lap = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3)
    grana_laplacian = float(lap.var())
    sobel_mean = float(saliency.mean()) + 1e-6
    indice_pittoricita = float(np.sqrt(grana_laplacian) / sobel_mean)

    return {
        "peso_sx_pct": round(peso_sx, 2),
        "peso_cx_pct": round(peso_cx, 2),
        "peso_dx_pct": round(peso_dx, 2),
        "terzi_centro_pct": round(terzi_centro, 2),
        "volti_rilevati": volti_count,
        "grana_laplacian": round(grana_laplacian, 2),
        "indice_pittoricita": round(indice_pittoricita, 2),
    }


def load_texts_map() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    if not TEXT_PATH.exists():
        return out
    with TEXT_PATH.open("r", encoding="utf-8") as f:
        raw: Any = json.load(f)
    records = raw if isinstance(raw, list) else list(raw.values())
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            continue
        op_id = str(rec.get("ID_Opera") or rec.get("id") or f"{idx + 1:03d}").strip()
        joined = " ".join(
            str(rec.get(k, ""))
            for k in [
                "Titolo",
                "Autore",
                "Soggetto_Principale",
                "Elementi_Primo_Piano",
                "Dettagli_Compositivi",
                "Ambientazione_Luce_Colori",
            ]
        ).lower()
        out[op_id] = {
            "titolo": str(rec.get("Titolo", "")),
            "autore": str(rec.get("Autore", "")),
            "soggetto": str(rec.get("Soggetto_Principale", "")),
            "testo_completo": joined,
        }
    return out


def load_base_data() -> pd.DataFrame:
    if FASE2_CSV.exists():
        return pd.read_csv(FASE2_CSV)
    if FASE1_CSV.exists():
        return pd.read_csv(FASE1_CSV)
    raise FileNotFoundError("Non trovo i CSV di Fase 1 o Fase 2. Eseguili prima.")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_base_data()
    df["id"] = df["id"].astype(str).str.strip()

    texts_map = load_texts_map()
    gen_dir_actual = resolve_gen_dir(GEN_DIR, [DIPINTI_DIR, CHIAVE_DIR, PROGETTO_DIR])

    orig_index = index_images(ORIG_DIR)
    gen_index = index_images(gen_dir_actual)

    print("Analisi concreta Fase 3 con grafici etichettati per coppia in corso...")
    concrete_rows: list[dict[str, Any]] = []
    tot = len(df)

    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        if idx == 1 or idx % 20 == 0 or idx == tot:
            print(f"Elaborazione coppia {idx}/{tot}...")

        op_id = row["id"]
        p_orig = find_image_for_id(op_id, orig_index)
        p_gen = find_image_for_id(op_id, gen_index)

        t_info = texts_map.get(op_id, {"titolo": "", "autore": "", "soggetto": "", "testo_completo": ""})
        txt = t_info["testo_completo"]

        rec: dict[str, Any] = {
            "id": op_id,
            "id_num": short_id_label(op_id),
            "titolo_json": t_info["titolo"],
            "autore_json": t_info["autore"],
            "soggetto_json": t_info["soggetto"],
            "cita_sinistra_destra": int(any(w in txt for w in ["sinistra", "destra", "centro"])),
            "cita_piani": int(any(w in txt for w in ["primo piano", "sfondo", "secondo piano"])),
            "cita_figure_gruppo": int(any(w in txt for w in ["figura", "figure", "gruppo", "personaggi", "uomo", "donna"])),
        }

        c_orig = analyze_concrete_visuals(p_orig) if p_orig else None
        c_gen = analyze_concrete_visuals(p_gen) if p_gen else None

        if c_orig:
            for k, v in c_orig.items():
                rec[f"{k}_orig"] = v
        if c_gen:
            for k, v in c_gen.items():
                rec[f"{k}_gen"] = v

        if c_orig and c_gen:
            div_spaziale = (
                abs(c_gen["peso_sx_pct"] - c_orig["peso_sx_pct"])
                + abs(c_gen["peso_cx_pct"] - c_orig["peso_cx_pct"])
                + abs(c_gen["peso_dx_pct"] - c_orig["peso_dx_pct"])
            ) / 2.0
            rec["divario_spaziale"] = round(div_spaziale, 2)
            rec["delta_terzi_centro"] = round(c_gen["terzi_centro_pct"] - c_orig["terzi_centro_pct"], 2)
            rec["delta_volti"] = int(c_gen["volti_rilevati"] - c_orig["volti_rilevati"])
            rec["delta_pittoricita"] = round(c_gen["indice_pittoricita"] - c_orig["indice_pittoricita"], 3)

            d_rgb = float(row["delta_rgb"]) if "delta_rgb" in row and pd.notna(row["delta_rgb"]) else 0.0
            d_sob = abs(float(row["delta_sobel_edge"])) if "delta_sobel_edge" in row and pd.notna(row["delta_sobel_edge"]) else 0.0
            indice_divergenza = (
                (d_rgb / 50.0)
                + (div_spaziale / 15.0)
                + (d_sob / 25.0)
                + (abs(rec["delta_pittoricita"]) * 2.0)
            ) / 4.0
            rec["indice_divergenza"] = round(float(indice_divergenza), 3)

        concrete_rows.append(rec)

    c_df = pd.DataFrame(concrete_rows)
    full_df = pd.merge(df, c_df, on="id", how="left", suffixes=("", "_f3"))
    full_df.to_csv(OUT_DIR / "fase3_analisi_concreta.csv", index=False)

    corr_cols = [
        c for c in [
            "delta_rgb", "delta_luminosita", "delta_contrasto", "delta_saturazione", "delta_sobel_edge",
            "divario_spaziale", "delta_terzi_centro", "delta_volti", "delta_pittoricita", "indice_divergenza",
        ]
        if c in full_df.columns
    ]
    text_num_cols = [
        c for c in full_df.columns
        if any(k in c.lower() for k in ["densita", "lunghezza", "parole", "score", "colore", "luce", "spazio", "figura", "tecnica"])
        and pd.api.types.is_numeric_dtype(full_df[c])
    ]
    selected_text_cols = text_num_cols[:8]
    corr_matrix = full_df[selected_text_cols + corr_cols].corr(numeric_only=True).round(3)
    corr_matrix.to_csv(OUT_DIR / "fase3_correlazioni.csv")

    valid_div = full_df.dropna(subset=["indice_divergenza"]).sort_values("indice_divergenza", ascending=True)
    top_fedeli = valid_div.head(15)
    top_divergenti = valid_div.tail(15).sort_values("indice_divergenza", ascending=False)

    cols_casi = [
        c for c in [
            "id", "id_num", "titolo_json", "autore_json", "soggetto_json", "cluster", "indice_divergenza",
            "delta_rgb", "delta_sobel_edge", "divario_spaziale",
            "peso_sx_pct_orig", "peso_sx_pct_gen", "peso_dx_pct_orig", "peso_dx_pct_gen",
            "volti_rilevati_orig", "volti_rilevati_gen", "indice_pittoricita_orig", "indice_pittoricita_gen",
        ]
        if c in full_df.columns
    ]
    top_fedeli[cols_casi].to_csv(OUT_DIR / "casi_studio_piu_fedeli.csv", index=False)
    top_divergenti[cols_casi].to_csv(OUT_DIR / "casi_studio_piu_divergenti.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(18, 13))

    if "peso_sx_pct_orig" in full_df.columns and "peso_sx_pct_gen" in full_df.columns:
        means_pos = full_df[["peso_sx_pct_orig", "peso_cx_pct_orig", "peso_dx_pct_orig"]].mean()
        means_pos_g = full_df[["peso_sx_pct_gen", "peso_cx_pct_gen", "peso_dx_pct_gen"]].mean()
        x = np.arange(3)
        width = 0.36
        b1 = axes[0, 0].bar(x - width / 2, means_pos.values, width, label="Originale", color="#2b5c8f")
        b2 = axes[0, 0].bar(x + width / 2, means_pos_g.values, width, label="Generata", color="#c45b33")
        for bar in b1:
            h_val = bar.get_height()
            axes[0, 0].text(bar.get_x() + bar.get_width() / 2, h_val + 0.5, f"{h_val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
        for bar in b2:
            h_val = bar.get_height()
            axes[0, 0].text(bar.get_x() + bar.get_width() / 2, h_val + 0.5, f"{h_val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
        axes[0, 0].set_ylim(0, max(float(means_pos.max()), float(means_pos_g.max())) + 7)
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(["Sinistra", "Centro", "Destra"], fontsize=10)
        axes[0, 0].set_ylabel("Quota peso visivo (%)")
        axes[0, 0].set_title("1. Bilanciamento spaziale medio: Originale vs Generata", fontweight="bold")
        axes[0, 0].grid(axis="y", linestyle=":", alpha=0.5)
        axes[0, 0].legend()

    if "volti_rilevati_orig" in full_df.columns and "volti_rilevati_gen" in full_df.columns:
        v_valid = full_df.dropna(subset=["volti_rilevati_orig", "volti_rilevati_gen"]).copy()
        rng = np.random.default_rng(42)
        jx = v_valid["volti_rilevati_orig"] + rng.uniform(-0.12, 0.12, size=len(v_valid))
        jy = v_valid["volti_rilevati_gen"] + rng.uniform(-0.12, 0.12, size=len(v_valid))
        axes[0, 1].scatter(jx, jy, c=np.abs(v_valid["delta_volti"]), cmap="YlOrRd", edgecolors="#333", s=65, alpha=0.9)
        max_v = max(int(v_valid["volti_rilevati_orig"].max()), int(v_valid["volti_rilevati_gen"].max()), 3)
        axes[0, 1].plot([0, max_v], [0, max_v], linestyle="--", color="gray", label="Identità (stesso n° volti)")
        for (_, r_row), xx, yy in zip(v_valid.iterrows(), jx, jy):
            if abs(int(r_row["delta_volti"])) >= 1 or int(r_row["volti_rilevati_orig"]) >= 2 or int(r_row["volti_rilevati_gen"]) >= 2:
                axes[0, 1].annotate(
                    str(r_row["id_num"]),
                    (xx, yy),
                    xytext=(4, 3),
                    textcoords="offset points",
                    fontsize=8,
                    fontweight="bold",
                    color="#1f1f1f",
                )
        axes[0, 1].set_title("2. Volti rilevati per coppia (ID annotati sugli scostamenti)", fontweight="bold")
        axes[0, 1].set_xlabel("Volti nell'Originale (con lieve jitter per leggibilità)")
        axes[0, 1].set_ylabel("Volti nella Generata")
        axes[0, 1].grid(True, linestyle=":", alpha=0.5)
        axes[0, 1].legend()

    if "indice_pittoricita_orig" in full_df.columns and "indice_pittoricita_gen" in full_df.columns:
        p_valid = full_df.dropna(subset=["indice_pittoricita_orig", "indice_pittoricita_gen"]).copy()
        p_valid["abs_dp"] = p_valid["delta_pittoricita"].abs()
        axes[1, 0].scatter(
            p_valid["indice_pittoricita_orig"],
            p_valid["indice_pittoricita_gen"],
            c=p_valid["abs_dp"],
            cmap="Purples",
            edgecolors="#333",
            s=65,
            alpha=0.9,
        )
        max_p = max(float(p_valid["indice_pittoricita_orig"].max()), float(p_valid["indice_pittoricita_gen"].max()), 1.0)
        axes[1, 0].plot([0, max_p], [0, max_p], linestyle="--", color="gray", label="Identità (stessa grana)")
        soglia_p = p_valid["abs_dp"].quantile(0.70)
        for _, r_row in p_valid.iterrows():
            if r_row["abs_dp"] >= soglia_p:
                axes[1, 0].annotate(
                    str(r_row["id_num"]),
                    (r_row["indice_pittoricita_orig"], r_row["indice_pittoricita_gen"]),
                    xytext=(4, 3),
                    textcoords="offset points",
                    fontsize=8,
                    fontweight="bold",
                )
        axes[1, 0].set_title("3. Grana / resa pittorica (ID sulle coppie più divergenti)", fontweight="bold")
        axes[1, 0].set_xlabel("Indice pittoricità Originale")
        axes[1, 0].set_ylabel("Indice pittoricità Generata")
        axes[1, 0].grid(True, linestyle=":", alpha=0.5)
        axes[1, 0].legend()

    if "delta_rgb" in full_df.columns and "divario_spaziale" in full_df.columns:
        m_valid = full_df.dropna(subset=["delta_rgb", "divario_spaziale", "indice_divergenza"]).copy()
        sc = axes[1, 1].scatter(
            m_valid["delta_rgb"],
            m_valid["divario_spaziale"],
            c=m_valid["indice_divergenza"],
            cmap="coolwarm",
            edgecolors="#222",
            s=75,
            alpha=0.9,
        )
        cbar = plt.colorbar(sc, ax=axes[1, 1])
        cbar.set_label("Indice complessivo di divergenza")
        for _, r_row in m_valid.iterrows():
            axes[1, 1].annotate(
                str(r_row["id_num"]),
                (r_row["delta_rgb"], r_row["divario_spaziale"]),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=7.5,
                fontweight="bold",
                color="#111111",
            )
        axes[1, 1].axvline(float(m_valid["delta_rgb"].median()), color="gray", linestyle=":", alpha=0.7)
        axes[1, 1].axhline(float(m_valid["divario_spaziale"].median()), color="gray", linestyle=":", alpha=0.7)
        axes[1, 1].set_title("4. Mappa di tutte le 100 coppie (ID): Colore vs Spazio", fontweight="bold")
        axes[1, 1].set_xlabel("Distanza cromatica (Delta RGB)")
        axes[1, 1].set_ylabel("Divario compositivo Sx/Centro/Dx (%)")
        axes[1, 1].grid(True, linestyle=":", alpha=0.4)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fase3_grafici_concreti.png", dpi=240)
    plt.close()

    fig2, (ax_div, ax_fed) = plt.subplots(1, 2, figsize=(19, 10))

    def make_label(r: pd.Series) -> str:
        tit = str(r.get("titolo_json") or r.get("soggetto_json") or "").strip()
        if len(tit) > 34:
            tit = tit[:31] + "..."
        return f"#{r['id_num']} — {tit}" if tit else f"Coppia #{r['id_num']}"

    div_plot = top_divergenti.iloc[::-1].copy()
    labels_div = [make_label(r) for _, r in div_plot.iterrows()]
    bars_div = ax_div.barh(labels_div, div_plot["indice_divergenza"], color="#c44536")
    max_x_div = float(div_plot["indice_divergenza"].max()) if len(div_plot) else 1.0
    ax_div.set_xlim(0, max_x_div * 1.38)
    for bar, (_, r) in zip(bars_div, div_plot.iterrows()):
        w_val = bar.get_width()
        dettaglio = f"{w_val:.2f} (ΔRGB:{r['delta_rgb']:.0f}, ΔSpazio:{r['divario_spaziale']:.1f}%)"
        ax_div.text(w_val + max_x_div * 0.02, bar.get_y() + bar.get_height() / 2, dettaglio, va="center", fontsize=8.5, fontweight="bold")
    ax_div.set_title("Top 15 Coppie PIÙ DIVERGENTI (maggior scarto Originale vs Generata)", fontweight="bold")
    ax_div.set_xlabel("Indice complessivo di divergenza")
    ax_div.grid(axis="x", linestyle=":", alpha=0.5)

    fed_plot = top_fedeli.iloc[::-1].copy()
    labels_fed = [make_label(r) for _, r in fed_plot.iterrows()]
    bars_fed = ax_fed.barh(labels_fed, fed_plot["indice_divergenza"], color="#2a9d8f")
    max_x_fed = float(fed_plot["indice_divergenza"].max()) if len(fed_plot) else 1.0
    ax_fed.set_xlim(0, max_x_fed * 1.55)
    for bar, (_, r) in zip(bars_fed, fed_plot.iterrows()):
        w_val = bar.get_width()
        dettaglio = f"{w_val:.2f} (ΔRGB:{r['delta_rgb']:.0f}, ΔSpazio:{r['divario_spaziale']:.1f}%)"
        ax_fed.text(w_val + max_x_fed * 0.02, bar.get_y() + bar.get_height() / 2, dettaglio, va="center", fontsize=8.5, fontweight="bold")
    ax_fed.set_title("Top 15 Coppie PIÙ FEDELI (minor scarto Originale vs Generata)", fontweight="bold")
    ax_fed.set_xlabel("Indice complessivo di divergenza")
    ax_fed.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fase3_ranking_casi_studio.png", dpi=240)
    plt.close()

    print("Fase 3 completata! Grafici con numeri delle coppie generati:")
    print(f"1) {OUT_DIR / 'fase3_grafici_concreti.png'}")
    print(f"2) {OUT_DIR / 'fase3_ranking_casi_studio.png'}")
    print("\n--- Top 5 Casi Studio Più Fedeli ---")
    print(top_fedeli[["id_num", "titolo_json", "indice_divergenza", "delta_rgb", "divario_spaziale"]].head(5).to_string(index=False))
    print("\n--- Top 5 Casi Studio Più Divergenti ---")
    print(top_divergenti[["id_num", "titolo_json", "indice_divergenza", "delta_rgb", "divario_spaziale"]].head(5).to_string(index=False))


if __name__ == "__main__":
    main()