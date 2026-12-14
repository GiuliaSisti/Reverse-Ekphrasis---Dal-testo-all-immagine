from getpass import getpass
import os
from pathlib import Path
import re
import sys
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

API_KEY = "AQ.Ab8RN6KP_O7jnEZEznnYUpuAwUSosnSnz-rjecwo8CU13yuJzg"


def ottieni_chiave_api() -> str:
    print("\n--- Configurazione chiave API ---")
    if API_KEY and API_KEY.strip():
        chiave = API_KEY.strip()
        os.environ["GEMINI_API_KEY"] = chiave
        print("Chiave API caricata dalla costante API_KEY nello script.")
        return chiave
    chiave = (os.getenv("GEMINI_API_KEY") or "").strip()
    if chiave:
        print("Chiave API rilevata da variabile d'ambiente GEMINI_API_KEY.")
        return chiave
    for tentativo in range(1, 4):
        try:
            chiave = getpass(f"Inserisci manualmente la tua chiave API (tentativo {tentativo}/3): ").strip()
        except Exception:
            chiave = input(f"Inserisci manualmente la tua chiave API e premi Invio (tentativo {tentativo}/3): ").strip()
        if chiave:
            os.environ["GEMINI_API_KEY"] = chiave
            return chiave
        print("Attenzione: la chiave non può essere vuota.")
    print("ERRORE: Nessuna chiave API fornita. Operazione annullata.")
    sys.exit(1)


def find_project_root() -> Path:
    here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    for cand in [here, *here.parents]:
        if (cand / "progetto_arte_chiave").exists() or (cand / "output_tdl").exists() or (cand / "risultati_fase4").exists():
            return cand
    return Path.cwd()


PROGETTO_DIR = find_project_root()
CHIAVE_DIR = PROGETTO_DIR / "progetto_arte_chiave"
OUT_DIR = PROGETTO_DIR / "output_tdl" / "fase5_metriche_vs_audit"


def norm_id(val: Any) -> str:
    if val is None or (not isinstance(val, (list, dict)) and pd.isna(val)):
        return ""
    s = str(val).strip()
    if s.endswith(".0"):
        s = s[:-2]
    m = re.search(r"\d+", s)
    return str(int(m.group(0))) if m else s.lower()


def etichetta_numero_opera(val: Any, fallback: str) -> str:
    raw = str(val) if val is not None and not pd.isna(val) else fallback
    m = re.search(r"\d+", raw)
    return f"#{int(m.group(0))}" if m else raw.strip()


def id_sort_num(val: Any) -> int:
    m = re.search(r"\d+", str(val or ""))
    return int(m.group(0)) if m else 999999


def find_file_by_name(filename: str, search_roots: list[Path]) -> Path | None:
    for root in search_roots:
        if not root.exists():
            continue
        direct = root / filename
        if direct.exists():
            return direct
        for p in root.rglob(filename):
            if p.is_file() and not any(part.startswith(".") for part in p.parts):
                return p
    return None


def testo_compatto(val: Any, max_len: int = 55) -> str:
    if val is None or (not isinstance(val, (list, dict)) and pd.isna(val)):
        return "-"
    s = re.sub(r"\s+", " ", str(val).strip())
    if not s or s.lower() in {"nan", "none", "null"}:
        return "-"
    return s if len(s) <= max_len else s[: max_len - 1].rstrip() + "…"


def fmt_num(val: Any, dec: int = 2) -> str:
    if val is None or pd.isna(val):
        return "-"
    return f"{float(val):.{dec}f}"


def main() -> None:
    _ = ottieni_chiave_api()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    roots = [PROGETTO_DIR, CHIAVE_DIR, Path.cwd()]

    p_quant = (
        find_file_by_name("fase3_analisi_concreta.csv", roots)
        or find_file_by_name("fase2_visivo_risultati.csv", roots)
    )
    p_audit = find_file_by_name("Fase4B_audit_iconografico.csv", roots)

    if not p_quant or not p_audit:
        raise FileNotFoundError(
            f"File mancanti per Fase 5.\nQuantitativo trovato: {p_quant}\nAudit trovato: {p_audit}"
        )

    df_q = pd.read_csv(p_quant)
    df_a = pd.read_csv(p_audit)

    id_col_q = next((c for c in ["id", "ID_Opera", "id_opera"] if c in df_q.columns), df_q.columns[0])
    id_col_a = next((c for c in ["id_opera", "id", "ID_Opera"] if c in df_a.columns), df_a.columns[0])

    df_q["_id_key"] = df_q[id_col_q].apply(norm_id)
    df_a["_id_key"] = df_a[id_col_a].apply(norm_id)

    if "stato" in df_a.columns:
        df_a_ok = df_a[df_a["stato"].astype(str).str.strip().str.upper() == "OK"].copy()
    else:
        df_a_ok = df_a.copy()

    df_a_ok["punteggio_num"] = pd.to_numeric(
        df_a_ok.get("punteggio_fedelta_semantica"), errors="coerce"
    )

    keep_q_cols = [
        "_id_key",
        "delta_rgb",
        "divario_spaziale",
        "delta_luminosita",
        "delta_saturazione",
        "delta_sobel_edge",
        "delta_volti",
        "delta_pittoricita",
        "indice_divergenza",
    ]
    present_q = [c for c in keep_q_cols if c in df_q.columns]
    df_q_slim = df_q[present_q].drop_duplicates(subset=["_id_key"])

    merged = pd.merge(
        df_a_ok,
        df_q_slim,
        on="_id_key",
        how="left",
    )

    num_cols = [
        "delta_rgb",
        "divario_spaziale",
        "delta_luminosita",
        "delta_saturazione",
        "delta_sobel_edge",
        "delta_volti",
        "delta_pittoricita",
        "indice_divergenza",
    ]
    for c in num_cols:
        if c not in merged.columns:
            merged[c] = np.nan
        else:
            merged[c] = pd.to_numeric(merged[c], errors="coerce")

    merged["icon_scarto_0_1"] = ((5.0 - merged["punteggio_num"]) / 4.0).clip(0, 1).round(3)
    q_ref = merged["indice_divergenza"].fillna(merged["delta_rgb"] / 100.0)
    q_max = float(q_ref.max()) if q_ref.notna().any() and float(q_ref.max()) > 0 else 1.0
    merged["quant_scarto_0_1"] = (q_ref / q_max).clip(0, 1).round(3)
    merged["disallineamento_num_occhio"] = (
        (merged["icon_scarto_0_1"] - merged["quant_scarto_0_1"]).abs().round(3)
    )

    def etichetta_allineamento(r: pd.Series) -> str:
        if pd.isna(r["punteggio_num"]) or pd.isna(r["quant_scarto_0_1"]):
            return "Dato parziale"
        diff = r["icon_scarto_0_1"] - r["quant_scarto_0_1"]
        if abs(diff) <= 0.22:
            return "Convergenza"
        if diff > 0.22:
            return "Occhio > Numero"
        return "Numero > Occhio"

    merged["regime_confronto"] = merged.apply(etichetta_allineamento, axis=1)

    out_csv = OUT_DIR / "fase5_confronto_metriche_audit.csv"
    merged.to_csv(out_csv, index=False, encoding="utf-8-sig")

    id_col_out = next((c for c in ["id_opera", "id", "ID_Opera"] if c in merged.columns), "_id_key")
    giud_col = next((c for c in ["giudizio_sintetico"] if c in merged.columns), None)

    merged["_sort_id"] = merged[id_col_out].fillna(merged["_id_key"]).apply(id_sort_num)
    merged_sorted = merged.sort_values(
        ["disallineamento_num_occhio", "_sort_id"],
        ascending=[False, True],
        na_position="last",
    )

    tabella_csv = pd.DataFrame(
        {
            "opera": merged_sorted[id_col_out].fillna(merged_sorted["_id_key"]),
            "fedelta_audit": merged_sorted["punteggio_num"].round(1),
            "scarto_quant": merged_sorted["quant_scarto_0_1"].round(2),
            "scarto_icon": merged_sorted["icon_scarto_0_1"].round(2),
            "divario": merged_sorted["disallineamento_num_occhio"].round(2),
            "delta_rgb": merged_sorted["delta_rgb"].round(1),
            "regime": merged_sorted["regime_confronto"],
            "sintesi": merged_sorted[giud_col].apply(lambda x: testo_compatto(x, 90)) if giud_col else "-",
        }
    )
    sintesi_csv = OUT_DIR / "fase5_tabella_sintesi.csv"
    tabella_csv.to_csv(sintesi_csv, index=False, encoding="utf-8-sig")

    tabella_print = pd.DataFrame(
        {
            "Opera": merged_sorted[id_col_out].fillna(merged_sorted["_id_key"]).apply(lambda x: testo_compatto(x, 12)),
            "Audit": merged_sorted["punteggio_num"].apply(lambda x: fmt_num(x, 1)),
            "Quant": merged_sorted["quant_scarto_0_1"].apply(lambda x: fmt_num(x, 2)),
            "Icon": merged_sorted["icon_scarto_0_1"].apply(lambda x: fmt_num(x, 2)),
            "Divario": merged_sorted["disallineamento_num_occhio"].apply(lambda x: fmt_num(x, 2)),
            "dRGB": merged_sorted["delta_rgb"].apply(lambda x: fmt_num(x, 0)),
            "Regime": merged_sorted["regime_confronto"].apply(lambda x: testo_compatto(x, 16)),
            "Sintesi": merged_sorted[giud_col].apply(lambda x: testo_compatto(x, 52)) if giud_col else "-",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 7.2), dpi=220)
    valid = merged.dropna(subset=["punteggio_num", "quant_scarto_0_1"]).copy()

    colori = {
        "Convergenza": "#2a9d8f",
        "Occhio > Numero": "#c44536",
        "Numero > Occhio": "#2b5c8f",
        "Dato parziale": "#94a3b8",
    }

    if not valid.empty:
        rng = np.random.default_rng(42)
        valid["y_plot"] = valid["punteggio_num"] + rng.uniform(-0.04, 0.04, size=len(valid))

        for reg, grp in valid.groupby("regime_confronto"):
            ax1.scatter(
                grp["quant_scarto_0_1"],
                grp["y_plot"],
                label=reg,
                color=colori.get(reg, "#334155"),
                s=90,
                alpha=0.9,
                edgecolors="white",
                linewidth=1.0,
                zorder=3,
            )

        # Posiziona l'etichetta (#N) per tutti i punti evitando sovrapposizioni tra testi
        candidati_offset = [
            (0.0, 0.11),
            (0.0, -0.14),
            (0.045, 0.09),
            (-0.045, 0.09),
            (0.045, -0.12),
            (-0.045, -0.12),
            (0.0, 0.21),
            (0.0, -0.24),
            (0.075, 0.14),
            (-0.075, 0.14),
            (0.075, -0.18),
            (-0.075, -0.18),
        ]
        etichette_piazzate: list[tuple[float, float]] = []

        valid_ordinati = valid.sort_values(["punteggio_num", "quant_scarto_0_1"])
        for _, r in valid_ordinati.iterrows():
            px = float(r["quant_scarto_0_1"])
            py = float(r["y_plot"])
            lbl = etichetta_numero_opera(r.get("id_opera", r["_id_key"]), str(r["_id_key"]))

            migliore_pos = (px, py + 0.11)
            migliore_dist = -1.0
            for dx, dy in candidati_offset:
                tx = np.clip(px + dx, 0.02, 1.02)
                ty = np.clip(py + dy, 0.95, 4.95)
                if not etichette_piazzate:
                    migliore_pos = (float(tx), float(ty))
                    break
                min_d = min(
                    ((float(tx) - ox) / 0.075) ** 2 + ((float(ty) - oy) / 0.14) ** 2
                    for ox, oy in etichette_piazzate
                )
                if min_d > migliore_dist:
                    migliore_dist = min_d
                    migliore_pos = (float(tx), float(ty))
                if min_d >= 1.1:
                    break

            etichette_piazzate.append(migliore_pos)
            ax1.annotate(
                lbl,
                xy=(px, py),
                xytext=migliore_pos,
                textcoords="data",
                ha="center",
                va="center",
                fontsize=7.8,
                fontweight="bold",
                color="#1e293b",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#cbd5e1", alpha=0.92),
                arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.65, shrinkA=0, shrinkB=3),
                zorder=4,
            )

        counts = valid["regime_confronto"].value_counts()
        riepilogo_txt = "\n".join(f"• {k}: {v}" for k, v in counts.items())
        ax1.text(
            0.97,
            0.12,
            f"Casi valutati: {len(valid)}\n{riepilogo_txt}",
            transform=ax1.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.45", fc="#f8fafc", ec="#cbd5e1", alpha=0.95),
            zorder=5,
        )
        ax1.legend(fontsize=8.5, loc="upper left", framealpha=0.95)

    ax1.set_title("Fase 5 — Scarto quantitativo normalizzato vs Fedeltà audit", fontweight="bold")
    ax1.set_xlabel("Scarto quantitativo normalizzato (Fasi 2–3)")
    ax1.set_ylabel("Punteggio fedeltà semantica (Fase 4B, 1–5)")
    ax1.set_xlim(-0.06, 1.09)
    ax1.set_ylim(0.75, 5.2)
    ax1.grid(True, linestyle=":", alpha=0.5, zorder=0)

    if not valid.empty:
        top_dis = valid.sort_values("disallineamento_num_occhio", ascending=True).tail(10)
        etichette_y = [
            f"{r.get('id_opera', r['_id_key'])} (score {r['punteggio_num']:.1f})"
            for _, r in top_dis.iterrows()
        ]
        ax2.barh(etichette_y, top_dis["disallineamento_num_occhio"], color="#8c569b", zorder=3)

    ax2.set_title("Casi con maggior divario tra metrica numerica e lettura iconografica", fontweight="bold")
    ax2.set_xlabel("Scarto assoluto normalizzato (|Iconografico - Quantitativo|)")
    ax2.grid(axis="x", linestyle=":", alpha=0.5, zorder=0)

    plt.tight_layout()
    fig_path = OUT_DIR / "fase5_convergenze_divergenze.png"
    plt.savefig(fig_path, dpi=220)
    plt.close()

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 55)
    pd.set_option("display.unicode.east_asian_width", True)

    print(f"\nFase 5 completata.\n- Tabella chiara CSV: {sintesi_csv}\n- CSV completo: {out_csv}\n- Grafico: {fig_path}")
    print("\n--- Riepilogo regimi ---")
    print(merged["regime_confronto"].value_counts(dropna=False).to_string())
    print("\n--- Tabella sintetica (prime 25 righe) ---")
    print(tabella_print.head(25).to_string(index=False))


if __name__ == "__main__":
    main()