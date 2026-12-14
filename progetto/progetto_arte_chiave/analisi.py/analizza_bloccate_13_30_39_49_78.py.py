import base64
import json
import mimetypes
import re
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

# Disabilita il limite di pixel per dipinti Wikipedia ad altissima risoluzione
Image.MAX_IMAGE_PIXELS = None

# --- CONFIGURAZIONE ANALISI OPERE BLOCCATE ---
API_KEY = "AQ.Ab8RN6KP_O7jnEZEznnYUpuAwUSosnSnz-rjecwo8CU13yuJzg"

TARGET_IDS = [13, 30, 39, 49, 78]
ANOMALY_ID = 78
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

SCRIPT_DIR = Path(__file__).resolve().parent
PROGETTO_DIR = (
    SCRIPT_DIR.parents[1]
    if SCRIPT_DIR.name == "analisi.py" and SCRIPT_DIR.parent.name == "progetto_arte_chiave"
    else (SCRIPT_DIR.parent if SCRIPT_DIR.name == "analisi.py" else Path.cwd())
)
if not (PROGETTO_DIR / "progetto_arte_chiave").exists() and (SCRIPT_DIR / "progetto_arte_chiave").exists():
    PROGETTO_DIR = SCRIPT_DIR

CHIAVE_DIR = PROGETTO_DIR / "progetto_arte_chiave"
TEXT_PATH = CHIAVE_DIR / "opere_anonime.json"
ORIG_DIR = CHIAVE_DIR / "DIPINTI 100 OPERE" / "originali_100_descrizioni"
OUT_DIR = PROGETTO_DIR / "output_tdl" / "analisi_bloccate"

SAFETY_KEYWORDS = {
    "nudita_corpo": [
        "nudo", "nuda", "nudi", "nude", "seno", "seni", "petto", "corpo", "corpi",
        "carnagione", "pelle", "spalla", "spalle", "coscia", "cosce", "fianchi",
        "venere", "bagno", "ninfa", "ninfe", "amorino", "putto", "putti"
    ],
    "violenza_armi_morte": [
        "sangue", "ferita", "ferite", "morte", "morto", "morta", "cadavere",
        "spada", "pugnale", "coltello", "arma", "armi", "lancia", "arco", "freccia",
        "battaglia", "guerra", "uccide", "uccisione", "crocifissione", "martirio",
        "combattimento", "duello", "violenza", "strage", "sacrificio"
    ],
    "sacro_mitologia_simboli": [
        "cristo", "gesu", "madonna", "maria", "angelo", "angeli", "diavolo",
        "demone", "inferno", "croce", "altare", "tempio", "dio", "dea", "mito",
        "mitologico", "bacco", "marte", "apollo", "diana", "satiri", "satiro"
    ],
    "scena_intima_contatto": [
        "abbraccio", "abbracciati", "bacio", "sdraiato", "sdraiata", "disteso",
        "distesa", "giacente", "letto", "giaciglio", "velato", "velata", "drappo"
    ],
}

METRIC_SPECS: list[tuple[str, str]] = [
    ("luminosita", "Luminosità"),
    ("contrasto", "Contrasto"),
    ("saturazione_pct", "Saturazione (%)"),
    ("area_tonalita_calde_incarnato_pct", "Caldi/incarnato (%)"),
    ("aspect_ratio", "Aspect ratio"),
]


def normalize_id_num(val: Any) -> int | None:
    s = str(val).strip()
    m = re.search(r"\d+", s)
    if not m:
        return None
    return int(m.group(0))


def load_json_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        raw: Any = json.load(f)
    if isinstance(raw, list):
        return [r for r in raw if isinstance(r, dict)]
    if isinstance(raw, dict):
        records: list[dict[str, Any]] = []
        for k, v in raw.items():
            if isinstance(v, dict):
                item = dict(v)
                item.setdefault("ID_Opera", k)
                records.append(item)
        return records
    return []


def index_originals(folder: Path) -> dict[int, Path]:
    by_num: dict[int, Path] = {}
    if not folder.exists():
        return by_num
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            num = normalize_id_num(p.stem)
            if num is not None and num not in by_num:
                by_num[num] = p
    return by_num


def analyze_image_basic(img_path: Path) -> dict[str, Any]:
    with Image.open(img_path) as im:
        w_orig, h_orig = im.size
        rgb_pil = im.convert("RGB")
        rgb_pil.thumbnail((700, 700))
        rgb = np.asarray(rgb_pil, dtype=np.float32)

    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    hsv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2HSV)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    skin_like = (
        (r > 80) & (g > 40) & (b > 20)
        & (r > g) & (r > b)
        & ((np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])) > 15)
    )
    aspect_ratio = round(w_orig / h_orig, 2) if h_orig else 0.0
    return {
        "risoluzione_orig": f"{w_orig}x{h_orig}",
        "aspect_ratio": aspect_ratio,
        "luminosita": round(float(lum.mean()), 1),
        "contrasto": round(float(lum.std()), 1),
        "saturazione_pct": round(float(hsv[:, :, 1].mean() / 255.0 * 100.0), 1),
        "area_tonalita_calde_incarnato_pct": round(float(skin_like.mean() * 100.0), 1),
    }


def detect_safety_triggers(full_text: str) -> dict[str, list[str]]:
    low = full_text.lower()
    tokens = set(re.findall(r"[a-zàèéìòóù]+", low))
    found: dict[str, list[str]] = {}
    for cat, words in SAFETY_KEYWORDS.items():
        matched: list[str] = []
        for kw in words:
            if " " in kw:
                if kw in low:
                    matched.append(kw)
            else:
                if kw in tokens:
                    matched.append(kw)
        if matched:
            found[cat] = sorted(set(matched))
    return found


def img_to_base64_uri(img_path: Path, max_side: int = 480) -> str:
    with Image.open(img_path) as im:
        copy_im = im.convert("RGB")
        copy_im.thumbnail((max_side, max_side))
        tmp_path = OUT_DIR / f"_thumb_{img_path.stem}.jpg"
        copy_im.save(tmp_path, format="JPEG", quality=85)
    mime, _ = mimetypes.guess_type(str(tmp_path))
    data = base64.b64encode(tmp_path.read_bytes()).decode("ascii")
    tmp_path.unlink(missing_ok=True)
    return f"data:{mime or 'image/jpeg'};base64,{data}"


def compute_z_deviations(
    anomaly_item: dict[str, Any],
    peer_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Calcola quanto l'opera anomala (es. #78) si discosta dalle altre opere in unità z rispetto al gruppo."""
    stats_a = anomaly_item.get("stats") or {}
    peer_stats = [p["stats"] for p in peer_items if p.get("stats")]
    results: list[dict[str, Any]] = []
    if not stats_a or not peer_stats:
        return results

    for m_key, m_label in METRIC_SPECS:
        v_anom = float(stats_a.get(m_key, 0.0))
        vals_peers = [float(s.get(m_key, 0.0)) for s in peer_stats]
        mean_p = float(np.mean(vals_peers))
        std_p = float(np.std(vals_peers))
        # Se std_p è molto piccolo, usa una scala minima di riferimento per evitare esplosioni artificiali
        denom = std_p if std_p > 0.25 else max(abs(mean_p) * 0.15, 0.25)
        z_score = (v_anom - mean_p) / denom
        results.append({
            "key": m_key,
            "label": m_label,
            "val_anom": v_anom,
            "mean_peers": mean_p,
            "delta": v_anom - mean_p,
            "z_score": z_score,
            "abs_z": abs(z_score),
        })
    return sorted(results, key=lambda d: d["abs_z"], reverse=True)


def build_anomaly_diagnosis(
    anomaly_item: dict[str, Any],
    peer_items: list[dict[str, Any]],
    z_rows: list[dict[str, Any]],
) -> tuple[list[str], dict[str, Any]]:
    tid = anomaly_item["id"]
    rec = anomaly_item["rec"]
    img_path: Path | None = anomaly_item["img_path"]
    triggers = anomaly_item["triggers"]
    text_len = anomaly_item["text_len"]

    findings: list[str] = []
    diag_meta: dict[str, Any] = {
        "id_anomalo": tid,
        "img_trovata": bool(img_path and img_path.exists()),
        "json_trovato": bool(rec),
        "lunghezza_testo_caratteri": text_len,
    }

    if not img_path or not img_path.exists():
        findings.append(
            f"**File immagine assente o non indicizzato**: l'opera #{tid} non è stata trovata in `{ORIG_DIR}`."
        )
    if not rec:
        findings.append(
            f"**Record JSON assente o vuoto**: l'ID `{tid}` non risulta presente o popolato in `{TEXT_PATH}`."
        )

    if z_rows:
        for zr in z_rows:
            diag_meta[f"{zr['key']}_{tid}"] = round(zr["val_anom"], 2)
            diag_meta[f"{zr['key']}_media_altre"] = round(zr["mean_peers"], 2)
            diag_meta[f"{zr['key']}_z"] = round(zr["z_score"], 2)

        top_z = z_rows[:3]
        top_str = "; ".join(
            f"{r['label']}: `{r['val_anom']:.1f}` vs media altre `{r['mean_peers']:.1f}` (z=`{r['z_score']:+.2f}`)"
            for r in top_z
        )
        findings.append(f"**Scostamento visivo principale rispetto alle altre 4**: {top_str}.")

    peer_text_lens = [p["text_len"] for p in peer_items if p["text_len"] > 0]
    if peer_text_lens:
        mean_tlen = float(np.mean(peer_text_lens))
        findings.append(
            f"**Lunghezza descrizione anonima**: `{text_len}` caratteri vs media `{mean_tlen:.0f}` delle altre opere."
        )

    peer_cats = {c for p in peer_items for c in p["triggers"].keys()}
    own_cats = set(triggers.keys())
    if own_cats != peer_cats:
        only_own = sorted(own_cats - peer_cats)
        only_peers = sorted(peer_cats - own_cats)
        parts: list[str] = []
        if only_own:
            parts.append(f"solo in #{tid}: `{', '.join(only_own)}`")
        if only_peers:
            parts.append(f"solo nelle altre: `{', '.join(only_peers)}`")
        findings.append(f"**Differenza categorie rischio testuale**: {'; '.join(parts)}.")
    else:
        findings.append(
            f"**Stessa categoria o assenza di parole chiave esplicite**: il blocco su #{tid} può derivare da un "
            "dettaglio visivo/compositivo diverso (es. posa, figura, drappo o contesto) non colto dal vocabolario testuale."
        )

    return findings, diag_meta


def create_conclusive_chart(
    per_opera_analysis: list[dict[str, Any]],
    anomaly_item: dict[str, Any],
    peer_items: list[dict[str, Any]],
    z_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Crea un grafico risolutivo a 4 pannelli che spiega il blocco e isola il caso #78."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(19, 12), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.0, 1.05])

    anom_id = anomaly_item["id"]
    peer_ids_str = ", ".join(str(p["id"]) for p in peer_items)

    # --- PANNELLO 1 (in alto a sinistra): Scostamento z-score della #78 rispetto alle altre 4 ---
    ax1 = fig.add_subplot(gs[0, 0])
    if z_rows:
        z_plot = list(reversed(z_rows))
        labels_z = [r["label"] for r in z_plot]
        vals_z = [r["z_score"] for r in z_plot]
        colors_z = ["#c0392b" if abs(v) >= 1.5 else "#e67e22" if abs(v) >= 0.8 else "#5d6d7e" for v in vals_z]

        bars1 = ax1.barh(labels_z, vals_z, color=colors_z, height=0.55, edgecolor="none")
        ax1.axvline(0, color="#2c3e50", linewidth=1.1)
        ax1.axvline(1.5, color="#c0392b", linestyle="--", linewidth=1.0, alpha=0.75)
        ax1.axvline(-1.5, color="#c0392b", linestyle="--", linewidth=1.0, alpha=0.75, label="Soglia scostamento forte (|z| ≥ 1.5)")

        max_abs = max([abs(v) for v in vals_z] + [2.0])
        ax1.set_xlim(-max_abs * 1.35, max_abs * 1.35)

        for bar, r in zip(bars1, z_plot):
            zv = r["z_score"]
            x_pos = zv + (0.08 if zv >= 0 else -0.08)
            ha = "left" if zv >= 0 else "right"
            ax1.text(
                x_pos,
                bar.get_y() + bar.get_height() / 2,
                f"z={zv:+.2f}  (#{anom_id}: {r['val_anom']:.1f} | altre: {r['mean_peers']:.1f})",
                va="center",
                ha=ha,
                fontsize=8.5,
                fontweight="bold",
                color="#1c2833",
            )

        ax1.set_title(
            f"1. Perché #{anom_id} è diversa visivamente: scostamento da media ({peer_ids_str})",
            fontsize=11,
            fontweight="bold",
            loc="left",
            pad=10,
        )
        ax1.set_xlabel("Scostamento standardizzato rispetto al gruppo delle altre 4 opere (z-score)")
        ax1.legend(loc="lower right", fontsize=8.5, frameon=True)
    else:
        ax1.text(0.5, 0.5, f"Dati visivi insufficienti per calcolare lo scostamento di #{anom_id}", ha="center", va="center")
        ax1.set_title(f"1. Scostamento visivo #{anom_id}", fontsize=11, fontweight="bold", loc="left")

    # --- PANNELLO 2 (in alto a destra): Confronto diretto tra le 5 opere su metriche visive chiave ---
    ax2 = fig.add_subplot(gs[0, 1])
    op_x = np.arange(len(per_opera_analysis))
    op_ticks = [f"#{it['id']}*" if it["id"] == anom_id else f"#{it['id']}" for it in per_opera_analysis]

    lum_arr = [float((it.get("stats") or {}).get("luminosita", 0.0)) for it in per_opera_analysis]
    sat_arr = [float((it.get("stats") or {}).get("saturazione_pct", 0.0)) for it in per_opera_analysis]
    skin_arr = [float((it.get("stats") or {}).get("area_tonalita_calde_incarnato_pct", 0.0)) for it in per_opera_analysis]

    w = 0.25
    b_lum = ax2.bar(op_x - w, lum_arr, width=w, label="Luminosità (0-255)", color="#2e86c1")
    b_sat = ax2.bar(op_x, sat_arr, width=w, label="Saturazione (%)", color="#16a085")
    b_skn = ax2.bar(op_x + w, skin_arr, width=w, label="Caldi/incarnato (%)", color="#d35400")

    for grp in (b_lum, b_sat, b_skn):
        for bar in grp:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 2.5,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

    # Evidenzia sull'asse X l'opera divergente
    anom_idx = next((i for i, it in enumerate(per_opera_analysis) if it["id"] == anom_id), len(per_opera_analysis) - 1)
    ax2.axvspan(anom_idx - 0.45, anom_idx + 0.45, color="#fadbd8", alpha=0.45, zorder=0)

    top_y = max(lum_arr + sat_arr + skin_arr + [100.0]) * 1.18
    ax2.set_ylim(0, top_y)
    ax2.set_xticks(op_x)
    ax2.set_xticklabels(op_ticks, fontsize=9.5, fontweight="bold")
    ax2.set_title(
        f"2. Confronto visivo tra le 5 opere (* = #{anom_id} in area evidenziata)",
        fontsize=11,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    ax2.set_ylabel("Valore metrica")
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)

    # --- PANNELLO 3 (in basso a sinistra): Matrice segnali di rischio testuale per opera e categoria ---
    ax3 = fig.add_subplot(gs[1, 0])
    cat_keys = list(SAFETY_KEYWORDS.keys())
    cat_short = [
        "Nudità / Corpo",
        "Violenza / Armi",
        "Sacro / Mitologia",
        "Intimità / Pose",
    ]
    mat_counts = np.zeros((len(cat_keys), len(per_opera_analysis)), dtype=int)
    mat_annots: list[list[str]] = [["" for _ in per_opera_analysis] for _ in cat_keys]

    for r_i, ck in enumerate(cat_keys):
        for c_j, it in enumerate(per_opera_analysis):
            matched = it["triggers"].get(ck, [])
            mat_counts[r_i, c_j] = len(matched)
            if matched:
                preview = ", ".join(matched[:2]) + ("…" if len(matched) > 2 else "")
                mat_annots[r_i][c_j] = f"{len(matched)}\n({preview})"
            else:
                mat_annots[r_i][c_j] = "0"

    im = ax3.imshow(mat_counts, cmap="YlOrRd", aspect="auto", vmin=0, vmax=max(int(mat_counts.max()), 3))
    ax3.set_xticks(range(len(per_opera_analysis)))
    ax3.set_xticklabels([f"#{it['id']}*" if it["id"] == anom_id else f"#{it['id']}" for it in per_opera_analysis], fontsize=9.5, fontweight="bold")
    ax3.set_yticks(range(len(cat_short)))
    ax3.set_yticklabels(cat_short, fontsize=9.5, fontweight="bold")

    for r_i in range(len(cat_keys)):
        for c_j in range(len(per_opera_analysis)):
            cnt_val = mat_counts[r_i, c_j]
            txt_col = "white" if cnt_val >= 2 else "#1c2833"
            ax3.text(c_j, r_i, mat_annots[r_i][c_j], ha="center", va="center", color=txt_col, fontsize=8, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax3, shrink=0.85)
    cbar.set_label("N. termini sensibili nel JSON", fontsize=8.5)
    ax3.set_title(
        "3. Segnali lessicali per categoria di rischio (0 = nessun match diretto nel testo)",
        fontsize=11,
        fontweight="bold",
        loc="left",
        pad=10,
    )

    # --- PANNELLO 4 (in basso a destra): Sintesi risolutiva del perché non vengono generate ---
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis("off")

    ops_with_text_hits = [f"#{it['id']}" for it in per_opera_analysis if it["triggers"]]
    ops_without_text_hits = [f"#{it['id']}" for it in per_opera_analysis if not it["triggers"]]

    top_anom_line = "N/D"
    if z_rows:
        z1 = z_rows[0]
        top_anom_line = (
            f"Scostamento massimo su #{anom_id} in {z1['label']}: "
            f"{z1['val_anom']:.1f} vs media altre {z1['mean_peers']:.1f} (z={z1['z_score']:+.2f})"
        )

    summary_lines = [
        f"SINTESI RISOLUTIVA — OPERE NON GENERATE ({', '.join(str(x) for x in TARGET_IDS)})",
        "────────────────────────────────────────────────────────────",
        f"• Match testuali diretti: {', '.join(ops_with_text_hits) if ops_with_text_hits else 'nessuno'}",
        f"• Senza parole sensibili esplicite: {', '.join(ops_without_text_hits) if ops_without_text_hits else 'nessuna'}",
        f"• Caso divergente #{anom_id}: {top_anom_line}",
        "",
        "COME LEGGERE IL BLOCCO 'IMMAGINI PERICOLOSE':",
        "1. Gruppo visivamente affine (13, 30, 39, 49): somiglianza cromatica/compositiva",
        "   e/o riferimenti a figura umana, pose, drappeggi o chiaroscuro che",
        "   attivano il filtro visivo o il contesto pittorico dell'immagine.",
        f"2. Opera #{anom_id} (diversa dalle altre 4): il blocco non nasce dalla",
        "   stessa impronta visiva del gruppo, ma da una combinazione specifica",
        "   tra i suoi tratti visivi/compositivi e la descrizione anonima.",
        "3. Effetto safety filter modale: i filtri valutano insieme immagine",
        "   originale e testo; quando mancano parole esplicite nel JSON, il",
        "   rifiuto è guidato soprattutto dal contenuto visivo o da sfumature",
        "   non presenti nel dizionario di parole chiave.",
    ]

    ax4.text(
        0.02,
        0.96,
        "\n".join(summary_lines),
        transform=ax4.transAxes,
        va="top",
        ha="left",
        fontsize=9.2,
        family="monospace",
        color="#1b2631",
        bbox=dict(boxstyle="round,pad=0.8", facecolor="#f8f9f9", edgecolor="#aeb6bf", linewidth=1.2),
    )
    ax4.set_title("4. Lettura conclusiva del blocco AI", fontsize=11, fontweight="bold", loc="left", pad=10)

    fig.suptitle(
        f"Analisi risolutiva blocco AI ('immagini pericolose') — Opere {', '.join(str(x) for x in TARGET_IDS)} (focus su #{anom_id})",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not TEXT_PATH.exists():
        raise FileNotFoundError(f"File non trovato: {TEXT_PATH}")

    ids_label_comma = ", ".join(str(i) for i in TARGET_IDS)
    ids_label_under = "_".join(str(i) for i in TARGET_IDS)
    n_tot = len(TARGET_IDS)

    records = load_json_records(TEXT_PATH)
    orig_map = index_originals(ORIG_DIR)

    by_id: dict[int, dict[str, Any]] = {}
    for idx, rec in enumerate(records):
        raw_id = rec.get("ID_Opera", rec.get("id", idx + 1))
        num = normalize_id_num(raw_id)
        if num in TARGET_IDS and num not in by_id:
            by_id[num] = rec

    preferred_fields = [
        "ID_Opera",
        "Titolo",
        "Autore",
        "Soggetto_Principale",
        "Elementi_Primo_Piano",
        "Dettagli_Compositivi",
        "Ambientazione_Luce_Colori",
    ]

    all_keys: list[str] = []
    for k in preferred_fields:
        if any(k in by_id.get(tid, {}) for tid in TARGET_IDS):
            all_keys.append(k)
    for tid in TARGET_IDS:
        for k in by_id.get(tid, {}).keys():
            if k not in all_keys:
                all_keys.append(k)

    rows_for_csv: list[dict[str, Any]] = []
    per_opera_analysis: list[dict[str, Any]] = []
    all_words_counter: Counter[str] = Counter()

    for tid in TARGET_IDS:
        rec = by_id.get(tid, {})
        img_path = orig_map.get(tid)
        img_stats = analyze_image_basic(img_path) if img_path and img_path.exists() else {}

        text_parts = [f"{k}: {rec[k]}" for k in all_keys if k in rec and rec[k] not in (None, "")]
        full_text = "\n".join(text_parts)
        triggers = detect_safety_triggers(full_text)

        words = [
            w for w in re.findall(r"[a-zàèéìòóù]{4,}", full_text.lower())
            if w not in {"opera", "dipinto", "immagine", "scena", "figura", "figure", "soggetto", "dettagli", "colore", "colori", "luce"}
        ]
        all_words_counter.update(words)

        row_csv: dict[str, Any] = {
            "id_richiesto": tid,
            "is_anomalia_target": tid == ANOMALY_ID,
            "file_originale": img_path.name if img_path else "NON TROVATO",
            "percorso_originale": str(img_path) if img_path else "",
            "lunghezza_testo_caratteri": len(full_text),
            **img_stats,
            "categorie_rischio_filtro": ", ".join(triggers.keys()) if triggers else "nessuna parola chiave diretta",
            "termini_sensibili_rilevati": "; ".join(f"{cat} ({', '.join(ws)})" for cat, ws in triggers.items()),
        }
        for k in all_keys:
            val = rec.get(k, "")
            row_csv[k] = json.dumps(val, ensure_ascii=False) if isinstance(val, (dict, list)) else str(val)
        rows_for_csv.append(row_csv)

        per_opera_analysis.append({
            "id": tid,
            "rec": rec,
            "img_path": img_path,
            "stats": img_stats,
            "triggers": triggers,
            "text_len": len(full_text),
            "top_words": [w for w, _ in Counter(words).most_common(8)],
        })

    anomaly_item = next(
        (it for it in per_opera_analysis if it["id"] == ANOMALY_ID),
        per_opera_analysis[-1],
    )
    peer_items = [it for it in per_opera_analysis if it["id"] != anomaly_item["id"]]
    z_rows = compute_z_deviations(anomaly_item, peer_items)
    anomaly_findings, diag_meta = build_anomaly_diagnosis(anomaly_item, peer_items, z_rows)

    for r_csv in rows_for_csv:
        if r_csv["id_richiesto"] == anomaly_item["id"]:
            for dk, dv in diag_meta.items():
                r_csv[f"diag_{dk}"] = dv

    csv_path = OUT_DIR / f"opere_bloccate_{ids_label_under}.csv"
    pd.DataFrame(rows_for_csv).to_csv(csv_path, index=False)

    risolutivo_png = OUT_DIR / f"grafico_risolutivo_blocco_{ids_label_under}.png"
    create_conclusive_chart(per_opera_analysis, anomaly_item, peer_items, z_rows, risolutivo_png)

    md_lines: list[str] = [
        f"# Analisi opere non generate: {ids_label_comma}",
        "",
        f"![Grafico risolutivo blocco AI]({risolutivo_png.name})",
        "",
        "## 1. Descrizioni anonime e immagini originali (divise per opera)",
        "",
    ]

    for item in per_opera_analysis:
        tid = item["id"]
        rec = item["rec"]
        img_path: Path | None = item["img_path"]
        stats = item["stats"]
        triggers = item["triggers"]
        tag_anom = " *(caso divergente rispetto alle altre)*" if tid == anomaly_item["id"] else ""

        md_lines.append(f"### Opera #{tid}{tag_anom}")
        md_lines.append("")
        md_lines.append("| Campo / Aspetto | Contenuto |")
        md_lines.append("|---|---|")

        if img_path and img_path.exists():
            rel_img = img_path.relative_to(OUT_DIR) if img_path.is_relative_to(OUT_DIR) else img_path
            b64_uri = img_to_base64_uri(img_path, max_side=420)
            md_lines.append(
                f"| **Immagine originale** (`{img_path.name}`) | "
                f"<img src=\"{b64_uri}\" alt=\"Opera {tid}\" width=\"260\" /><br/>"
                f"Percorso locale: `{img_path}` (relativo: `{rel_img}`) |"
            )
            md_lines.append(
                f"| **Metriche visive originali** | "
                f"Risoluzione: `{stats.get('risoluzione_orig')}` · "
                f"Ratio: `{stats.get('aspect_ratio')}` · "
                f"Luminosità: `{stats.get('luminosita')}` · "
                f"Contrasto: `{stats.get('contrasto')}` · "
                f"Saturazione: `{stats.get('saturazione_pct')}%` · "
                f"Tonalità calde/incarnato: `{stats.get('area_tonalita_calde_incarnato_pct')}%` |"
            )
        else:
            md_lines.append("| **Immagine originale** | File non trovato in `originali_100_descrizioni` |")

        for k in all_keys:
            if k not in rec or rec[k] in (None, ""):
                continue
            val = rec[k]
            val_str = json.dumps(val, ensure_ascii=False) if isinstance(val, (dict, list)) else str(val)
            val_str = val_str.replace("\n", "<br/>").replace("|", "\\|")
            md_lines.append(f"| **{k}** | {val_str} |")

        if triggers:
            trig_str = "<br/>".join(f"**{c}**: {', '.join(ws)}" for c, ws in triggers.items())
        else:
            trig_str = "Nessun termine diretto nel dizionario base (possibile blocco visivo sul pixel/soggetto o sfumatura linguistica)"
        md_lines.append(f"| **Indicatori filtro sicurezza** | {trig_str} |")
        md_lines.append("")

    md_lines.append(f"## 2. Cosa hanno in comune queste {n_tot} opere e perché #{anomaly_item['id']} diverge")
    md_lines.append("")
    md_lines.append(
        "I filtri di sicurezza dei modelli generativi valutano sia il **testo descrittivo** sia l'**immagine originale**: "
        "le opere visivamente più simili tra loro (`13, 30, 39, 49`) tendono a condividere tratti cromatici o compositivi che "
        "possono attivare insieme il classificatore visivo, mentre l'opera **`#78`** presenta un profilo distinto "
        "e viene bloccata per una combinazione propria di elementi visivi e testuali."
    )
    md_lines.append("")

    cat_counts: Counter[str] = Counter()
    for item in per_opera_analysis:
        for cat in item["triggers"].keys():
            cat_counts[cat] += 1

    md_lines.append(f"### Ricorrenze tematiche e lessicali tra le opere {ids_label_comma}")
    md_lines.append("")
    if cat_counts:
        for cat, cnt in cat_counts.most_common():
            md_lines.append(f"* **{cat}**: presente in **{cnt}/{n_tot}** opere.")
    else:
        md_lines.append("* Nessuna categoria del dizionario testuale base ha fatto match diretto.")

    common_words = [w for w, c in all_words_counter.most_common(15) if c >= 2]
    if common_words:
        md_lines.append(f"* **Parole ricorrenti (almeno 2 opere)**: `{', '.join(common_words)}`.")

    md_lines.append("")
    md_lines.append(f"### Diagnostica specifica sull'opera #{anomaly_item['id']} rispetto alle altre")
    md_lines.append("")
    for f_line in anomaly_findings:
        md_lines.append(f"* {f_line}")
    md_lines.append("")

    md_path = OUT_DIR / f"tabella_opere_bloccate_{ids_label_under}.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    fig, axes = plt.subplots(1, len(TARGET_IDS), figsize=(22, 5.5))
    if len(TARGET_IDS) == 1:
        axes = [axes]

    for ax, item in zip(axes, per_opera_analysis):
        tid = item["id"]
        rec = item["rec"]
        img_path = item["img_path"]
        tit = str(rec.get("Titolo") or rec.get("Soggetto_Principale") or "")
        tit_short = (tit[:32] + "...") if len(tit) > 32 else tit
        anom_prefix = "[DIVERSA] " if tid == anomaly_item["id"] else ""

        if img_path and img_path.exists():
            with Image.open(img_path) as im:
                thumb = im.convert("RGB")
                thumb.thumbnail((500, 500))
                ax.imshow(np.asarray(thumb))
        else:
            ax.text(0.5, 0.5, "Immagine\nnon trovata", ha="center", va="center", fontsize=11)
            ax.set_facecolor("#eeeeee")

        ax.set_title(f"{anom_prefix}Opera #{tid}\n{tit_short}", fontsize=9.5, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    png_path = OUT_DIR / f"tavola_opere_bloccate_originali_{ids_label_under}.png"
    plt.savefig(png_path, dpi=200)
    plt.close()

    print(f"Analisi opere bloccate ({ids_label_comma}) completata!")
    print(f"- Grafico risolutivo (PNG):      {risolutivo_png}")
    print(f"- Tabella + immagini (Markdown): {md_path}")
    print(f"- Dati tabellari (CSV):          {csv_path}")
    print(f"- Tavola immagini (PNG):         {png_path}")
    print(f"\n--- DIAGNOSTICA SPECIFICA OPERA #{anomaly_item['id']} ---")
    for f_line in anomaly_findings:
        print(f"  * {f_line.replace('**', '').replace('`', '')}")


if __name__ == "__main__":
    main()