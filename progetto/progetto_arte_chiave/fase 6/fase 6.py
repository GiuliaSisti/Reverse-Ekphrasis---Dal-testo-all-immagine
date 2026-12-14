from getpass import getpass
import os
from pathlib import Path
import re
import sys
from typing import Any
import matplotlib.pyplot as plt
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
OUT_DIR = PROGETTO_DIR / "output_tdl" / "fase6_mappatura_tradimenti"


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


def has_signal(val: Any, min_len: int = 12) -> bool:
    if val is None or (not isinstance(val, (list, dict)) and pd.isna(val)):
        return False
    s = str(val).strip().lower()
    if not s or s in {
        "nessuno",
        "nessuna",
        "n/a",
        "-",
        "nessuna inversione rilevante data la natura astratta e simmetrica del soggetto.",
    }:
        return False
    return len(s) >= min_len


def testo_compatto(val: Any, max_len: int = 52) -> str:
    if val is None or (not isinstance(val, (list, dict)) and pd.isna(val)):
        return "-"
    s = re.sub(r"\s+", " ", str(val).strip())
    if not s or s.lower() in {"nan", "none", "null"}:
        return "-"
    return s if len(s) <= max_len else s[: max_len - 1].rstrip() + "…"


def fmt_score(val: Any) -> str:
    if val is None or pd.isna(val):
        return "-"
    return f"{float(val):.1f}"


def id_sort_num(val: Any) -> int:
    m = re.search(r"\d+", str(val or ""))
    return int(m.group(0)) if m else 999999


def classifica_riga(row: pd.Series) -> dict[str, Any]:
    stile = str(row.get("coerenza_stile_epoca", "")).lower()
    alluc = str(row.get("allucinazioni_aggiunte", "")).lower()
    spazio = str(row.get("inversioni_spaziali_posturali", "")).lower()
    giudizio = str(row.get("giudizio_sintetico", "")).lower()
    score = pd.to_numeric(row.get("punteggio_fedelta_semantica"), errors="coerce")

    t_tenuta_estetica = int(
        has_signal(stile)
        and (
            any(
                k in stile
                for k in [
                    "levigata",
                    "digitale",
                    "illustrativ",
                    "accademic",
                    "neorinasciment",
                    "caravaggesc",
                    "manca",
                    "privo",
                    "tradisce",
                    "ignora",
                    "non cattura",
                ]
            )
            or any(
                k in giudizio
                for k in ["soggetto", "iconograf", "nucleo", "struttura", "materia", "epoca", "stile", "tensione"]
            )
        )
    )

    t_norm_alluc = int(
        has_signal(alluc)
        and (
            any(
                k in alluc
                for k in ["aggiunt", "inserimento", "presente", "eccesso", "errore", "distort", "letteral", "modern", "secondar"]
            )
            or any(k in giudizio for k in ["letterale", "didascalic", "normalizza", "convenzionale", "illustrazione"])
        )
    )

    t_spazio_posa = int(
        has_signal(spazio)
        and any(
            k in spazio
            for k in [
                "inversione",
                "destra",
                "sinistra",
                "prospettiv",
                "formato",
                "verticale",
                "orizzontale",
                "posa",
                "postur",
                "gesto",
                "mani",
                "sguardo",
                "occhi",
                "volto",
                "capo",
                "seduta",
                "eretto",
                "distanziat",
            ]
        )
    )

    macro_attive = []
    if t_tenuta_estetica:
        macro_attive.append("Tenuta nominale / perdita estetica")
    if t_norm_alluc:
        macro_attive.append("Normalizzazione e allucinazione")
    if t_spazio_posa:
        macro_attive.append("Inversioni spaziali e posturali")

    return {
        "score_num": float(score) if pd.notna(score) else None,
        "flag_tenuta_perdita_estetica": t_tenuta_estetica,
        "flag_normalizzazione_allucinazione": t_norm_alluc,
        "flag_inversioni_spaziali_posturali": t_spazio_posa,
        "n_macro_dinamiche": len(macro_attive),
        "macro_dinamiche_attive": " | ".join(macro_attive) if macro_attive else "Nessuna dinamica marcata",
    }


def main() -> None:
    _ = ottieni_chiave_api()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    roots = [PROGETTO_DIR, CHIAVE_DIR, Path.cwd()]
    p_audit = find_file_by_name("Fase4B_audit_iconografico.csv", roots)
    if not p_audit:
        raise FileNotFoundError("File Fase4B_audit_iconografico.csv non trovato.")

    df = pd.read_csv(p_audit)
    if "stato" in df.columns:
        df = df[df["stato"].astype(str).str.strip().str.upper() == "OK"].copy()

    mapped = pd.concat(
        [df.reset_index(drop=True), pd.DataFrame([classifica_riga(r) for _, r in df.iterrows()])],
        axis=1,
    )

    id_col = next((c for c in ["id_opera", "id", "ID_Opera"] if c in mapped.columns), mapped.columns[0])
    mapped["_sort_id"] = mapped[id_col].apply(id_sort_num)
    mapped = mapped.sort_values(
        ["n_macro_dinamiche", "score_num", "_sort_id"],
        ascending=[False, True, True],
        na_position="last",
    ).drop(columns=["_sort_id"]).reset_index(drop=True)

    out_csv = OUT_DIR / "fase6_mappatura_tradimenti.csv"
    mapped.to_csv(out_csv, index=False, encoding="utf-8-sig")

    tabella_csv = pd.DataFrame(
        {
            "opera": mapped[id_col],
            "score": mapped["score_num"].round(1),
            "estetica": mapped["flag_tenuta_perdita_estetica"].map({1: "Sì", 0: "No"}),
            "alluc_norm": mapped["flag_normalizzazione_allucinazione"].map({1: "Sì", 0: "No"}),
            "spazio_posa": mapped["flag_inversioni_spaziali_posturali"].map({1: "Sì", 0: "No"}),
            "n_macro": mapped["n_macro_dinamiche"],
            "dinamiche": mapped["macro_dinamiche_attive"],
        }
    )
    sintesi_csv = OUT_DIR / "fase6_tabella_sintesi.csv"
    tabella_csv.to_csv(sintesi_csv, index=False, encoding="utf-8-sig")

    tabella_print = pd.DataFrame(
        {
            "Opera": mapped[id_col].apply(lambda x: testo_compatto(x, 12)),
            "Score": mapped["score_num"].apply(fmt_score),
            "Estetica": mapped["flag_tenuta_perdita_estetica"].map({1: "Sì", 0: "No"}),
            "Alluc/Norm": mapped["flag_normalizzazione_allucinazione"].map({1: "Sì", 0: "No"}),
            "Spazio/Posa": mapped["flag_inversioni_spaziali_posturali"].map({1: "Sì", 0: "No"}),
            "N": mapped["n_macro_dinamiche"],
            "Dinamiche": mapped["macro_dinamiche_attive"].apply(lambda x: testo_compatto(x, 54)),
        }
    )

    summary_rows = [
        {
            "macro_dinamica": "Tenuta nominale vs. perdita storico-estetica",
            "casi_interessati": int(mapped["flag_tenuta_perdita_estetica"].sum()),
            "totale_ok": len(mapped),
            "incidenza_pct": round(float(mapped["flag_tenuta_perdita_estetica"].mean() * 100), 1)
            if len(mapped)
            else 0.0,
        },
        {
            "macro_dinamica": "Normalizzazione e allucinazione",
            "casi_interessati": int(mapped["flag_normalizzazione_allucinazione"].sum()),
            "totale_ok": len(mapped),
            "incidenza_pct": round(float(mapped["flag_normalizzazione_allucinazione"].mean() * 100), 1)
            if len(mapped)
            else 0.0,
        },
        {
            "macro_dinamica": "Inversioni spaziali e posturali",
            "casi_interessati": int(mapped["flag_inversioni_spaziali_posturali"].sum()),
            "totale_ok": len(mapped),
            "incidenza_pct": round(float(mapped["flag_inversioni_spaziali_posturali"].mean() * 100), 1)
            if len(mapped)
            else 0.0,
        },
    ]
    df_sum = pd.DataFrame(summary_rows)
    sum_csv = OUT_DIR / "fase6_riepilogo_tradimenti.csv"
    df_sum.to_csv(sum_csv, index=False, encoding="utf-8-sig")

    plt.figure(figsize=(10.5, 4.8), dpi=220)
    plot_df = df_sum.iloc[::-1]
    bars = plt.barh(
        plot_df["macro_dinamica"],
        plot_df["incidenza_pct"],
        color=["#3a8f6e", "#c45b33", "#2b5c8f"],
    )
    plt.xlim(0, 118)
    plt.xlabel("Incidenza sui casi completati (%)")
    plt.title("Fase 6 — Incidenza delle macro-dinamiche di 'tradimento' (casi OK)", fontweight="bold")
    for b, (_, r) in zip(bars, plot_df.iterrows()):
        w = b.get_width()
        plt.text(
            w + 1.5,
            b.get_y() + b.get_height() / 2,
            f"{r['incidenza_pct']:.0f}% ({r['casi_interessati']}/{r['totale_ok']})",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    plt.grid(axis="x", linestyle=":", alpha=0.5)
    plt.tight_layout()
    fig_path = OUT_DIR / "fase6_mappatura_tradimenti.png"
    plt.savefig(fig_path, dpi=220)
    plt.close()

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 56)

    print(
        f"\nFase 6 completata.\n- Tabella chiara CSV: {sintesi_csv}\n- Riepilogo CSV: {sum_csv}\n- CSV completo: {out_csv}\n- Grafico: {fig_path}"
    )
    print("\n--- Riepilogo macro-dinamiche ---")
    print(df_sum.to_string(index=False))
    print("\n--- Tabella sintetica per opera ---")
    print(tabella_print.to_string(index=False))


if __name__ == "__main__":
    main()