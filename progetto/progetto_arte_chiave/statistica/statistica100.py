from getpass import getpass
import json
import os
from pathlib import Path
import re
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Inserisci qui la tua chiave se vuoi averla fissa nel file, oppure lasciala vuota ("")
# per inserirla manualmente da terminale a ogni esecuzione.
CHIAVE_MANUALE = "AQ.Ab8RN6KP_O7jnEZEznnYUpuAwUSosnSnz-rjecwo8CU13yuJzg"


def carica_chiave_manuale(
    chiave_fissa: str = "",
    nome_variabile: str = "GEMINI_API_KEY",
    etichetta: str = "chiave API",
) -> str:
    """
    Recupera la chiave inserita manualmente nel codice o nell'ambiente;
    se non è presente, la chiede all'utente tramite prompt e la imposta in os.environ.
    """
    chiave = (chiave_fissa or "").strip()
    if not chiave or "INCOLLA_QUI" in chiave:
        chiave = os.environ.get(nome_variabile, "").strip()
    if not chiave:
        try:
            chiave = getpass(f"Inserisci manualmente la {etichetta}: ").strip()
        except Exception:
            chiave = input(f"Inserisci manualmente la {etichetta}: ").strip()

    if not chiave:
        raise ValueError(f"Nessuna {etichetta} inserita: esecuzione interrotta.")

    os.environ[nome_variabile] = chiave
    return chiave


def find_project_root() -> Path:
    here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    for cand in [here, *here.parents]:
        if (
            (cand / "progetto_arte_chiave").exists()
            or (cand / "progettoartechiave").exists()
            or (cand / "output_tdl").exists()
        ):
            return cand
    return Path.cwd()


PROGETTO_DIR = find_project_root()
OUT_DIR = PROGETTO_DIR / "output_tdl" / "confronto_qualitativo_100"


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


def carica_tabella(
    nomi_possibili: list[str], roots: list[Path]
) -> tuple[pd.DataFrame, Path] | tuple[None, None]:
    for nome in nomi_possibili:
        trovato = find_file_by_name(nome, roots)
        if trovato is not None:
            if trovato.suffix == ".json":
                raw = json.loads(trovato.read_text(encoding="utf-8"))
                return pd.DataFrame(raw), trovato
            if trovato.suffix == ".csv":
                return pd.read_csv(trovato), trovato
            if trovato.suffix == ".xlsx":
                return pd.read_excel(trovato), trovato
    return None, None


def conta_parole(testo: Any) -> int:
    if testo is None or (not isinstance(testo, (list, dict)) and pd.isna(testo)):
        return 0
    return len(re.findall(r"\b\w+\b", str(testo)))


def estrai_indice_opera(serie: pd.Series) -> pd.Series:
    def _parse(val: Any, fallback: int) -> int:
        m = re.search(r"(\d+)", str(val))
        return int(m.group(1)) if m else fallback

    return pd.Series([_parse(v, i + 1) for i, v in enumerate(serie)], index=serie.index)


def df_to_markdown(df: pd.DataFrame) -> str:
    """Converte un DataFrame in tabella Markdown senza richiedere 'tabulate'."""
    if df is None or df.empty:
        return "_Nessun dato disponibile_\n"
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = [str(row[c]).replace("|", "\\|").replace("\n", " ") for c in df.columns]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *rows]) + "\n"


def rileva_flag_testuale(testo_serie: pd.Series, parole_chiave: list[str]) -> pd.Series:
    pattern = r"\b(?:" + "|".join(re.escape(p) for p in parole_chiave) + r")\b"
    return testo_serie.str.lower().str.contains(pattern, regex=True, na=False)


def classifica_falla_prevalente(row: pd.Series) -> str:
    f1 = bool(row["falla_1_perdita_storico_estetica"])
    f2 = bool(row["falla_2_inversioni_spaziali"])
    f3 = bool(row["falla_3_normalizzazione_allucinazione"])

    if f3 and int(row["campi_compilati"]) <= 2:
        return "Normalizzazione / allucinazione compensativa"
    if f2 and not bool(row["ha_dettagli_compositivi"]) and int(row["marcatori_anon"]) <= 4:
        return "Inversioni spaziali o posturali"
    if f1:
        return "Perdita identità storico-estetica (tenuta nominale)"
    if f2:
        return "Inversioni spaziali o posturali"
    if f3:
        return "Normalizzazione / allucinazione compensativa"
    return "Tenuta complessiva buona"


def genera_grafico_falle(
    df_macro: pd.DataFrame,
    df_opere: pd.DataFrame,
    out_dir: Path,
) -> None:
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
    fig.suptitle(
        f"Analisi visiva delle falle qualitative nelle opere generate (N = {len(df_opere)})",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    ax = axes[0]
    df_m_ord = df_macro.sort_values("opere_coinvolte", ascending=True)
    y_pos = np.arange(len(df_m_ord))
    colori_m = ["#e67e22", "#2980b9", "#c0392b"]
    bars = ax.barh(
        y_pos,
        df_m_ord["opere_coinvolte"],
        color=colori_m[: len(df_m_ord)],
        height=0.55,
        alpha=0.9,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [s.replace(" (", "\n(").replace(" o ", " o\n") for s in df_m_ord["macro_falla"]],
        fontsize=9,
    )
    ax.set_xlabel(f"Numero di opere coinvolte (su {len(df_opere)})")
    ax.set_title("Frequenza delle macro-falle nel corpus")
    ax.set_xlim(0, len(df_opere) * 1.22)
    for bar, (_, r) in zip(bars, df_m_ord.iterrows()):
        w = bar.get_width()
        ax.text(
            w + 1.8,
            bar.get_y() + bar.get_height() / 2,
            f"{int(w)} opere ({r['incidenza_pct']:.1f}%)",
            va="center",
            fontsize=8.8,
            fontweight="bold",
        )
    ax.grid(axis="x", linestyle=":", alpha=0.55)

    ax = axes[1]
    palette_prev = {
        "Perdita identità storico-estetica (tenuta nominale)": "#c0392b",
        "Inversioni spaziali o posturali": "#2980b9",
        "Normalizzazione / allucinazione compensativa": "#e67e22",
        "Tenuta complessiva buona": "#27ae60",
    }
    for label, grp in df_opere.groupby("falla_prevalente"):
        ax.scatter(
            grp["num"],
            grp["parole_scheda"],
            label=f"{str(label).split(' (')[0]} (n={len(grp)})",
            color=palette_prev.get(str(label), "#7f8c8d"),
            s=42,
            alpha=0.88,
            edgecolors="white",
            linewidth=0.5,
        )
    ax.axhline(
        float(df_opere["parole_scheda"].mean()),
        color="#2c3e50",
        linestyle="--",
        linewidth=1.2,
        label=f"Media parole ({df_opere['parole_scheda'].mean():.1f})",
    )
    ax.set_title("Distribuzione per singola opera (Opera 1–100)")
    ax.set_xlabel("Indice opera")
    ax.set_ylabel("Parole della descrizione anonimizzata")
    ax.legend(loc="lower right", fontsize=7.8, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.55)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_dir / "grafico_falle_qualitative_100.png", dpi=180)
    plt.close()


def esporta_excel(fogli: dict[str, pd.DataFrame], percorso_xlsx: Path) -> None:
    with pd.ExcelWriter(percorso_xlsx, engine="openpyxl") as writer:
        for nome_foglio, df_tab in fogli.items():
            if df_tab is None or df_tab.empty:
                continue
            sheet_name = nome_foglio[:31]
            df_tab.to_excel(writer, sheet_name=sheet_name, index=False)
            ws = writer.sheets[sheet_name]

            from openpyxl.styles import Alignment, Font, PatternFill

            header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
            header_font = Font(color="FFFFFF", bold=True)
            zebra_fill = PatternFill(start_color="F4F6F9", end_color="F4F6F9", fill_type="solid")

            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions

            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")

            for row_idx in range(2, ws.max_row + 1):
                if row_idx % 2 == 0:
                    for cell in ws[row_idx]:
                        cell.fill = zebra_fill

            for col_cells in ws.columns:
                max_len = max((len(str(c.value)) if c.value is not None else 0) for c in col_cells)
                ws.column_dimensions[col_cells[0].column_letter].width = min(max_len + 4, 48)


def main() -> None:
    api_key = carica_chiave_manuale(
        chiave_fissa=CHIAVE_MANUALE,
        nome_variabile="GEMINI_API_KEY",
        etichetta="chiave API",
    )
    _ = api_key

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    roots = [
        PROGETTO_DIR,
        PROGETTO_DIR / "progetto_arte_chiave",
        PROGETTO_DIR / "progettoartechiave",
        Path.cwd(),
    ]

    df_corpus, path_corpus = carica_tabella(
        ["opere_anonime.json", "opere_anonime.csv", "opere_anonime.xlsx"],
        roots,
    )
    if df_corpus is None or path_corpus is None:
        raise FileNotFoundError(
            "File 'opere_anonime' (.json, .csv o .xlsx) non trovato nelle cartelle del progetto."
        )

    campi_testo = [
        c
        for c in [
            "Soggetto_Principale",
            "Elementi_Primo_Piano",
            "Dettagli_Compositivi",
            "Ambientazione_Luce_Colori",
        ]
        if c in df_corpus.columns
    ]

    id_col = next((c for c in ["ID_Opera", "id_opera", "opera", "id"] if c in df_corpus.columns), None)
    testo_unito = (
        df_corpus[campi_testo].fillna("").astype(str).agg(" ".join, axis=1)
        if campi_testo
        else pd.Series([""] * len(df_corpus))
    )
    parole_serie = testo_unito.apply(conta_parole)
    soglia_breve = float(parole_serie.quantile(0.25))

    pattern_anon = (
        r"\b(?:l'(?:autore|artista|autrice)|questa scena|la figura ritratta|"
        r"questo ritratto|questa figura distesa)\b"
    )
    marcatori_anon = testo_unito.str.lower().str.count(pattern_anon)

    df_base = pd.DataFrame(
        {
            "opera": (
                df_corpus[id_col].astype(str)
                if id_col
                else [f"Opera {i + 1}" for i in range(len(df_corpus))]
            ),
            "num": (
                estrai_indice_opera(df_corpus[id_col])
                if id_col
                else pd.Series(range(1, len(df_corpus) + 1))
            ),
            "parole_scheda": parole_serie,
            "campi_compilati": sum(
                (df_corpus[c].fillna("").astype(str).str.strip() != "").astype(int)
                for c in campi_testo
            ),
            "ha_dettagli_compositivi": (
                df_corpus["Dettagli_Compositivi"].fillna("").astype(str).str.strip() != ""
                if "Dettagli_Compositivi" in df_corpus.columns
                else False
            ),
            "marcatori_anon": marcatori_anon,
        }
    )

    df_note, path_note = carica_tabella(
        [
            "audit_qualitativo_100.csv",
            "audit_qualitativo_100.xlsx",
            "risultati_fase4.csv",
            "risultati_fase5.csv",
            "risultati_fase6.csv",
            "metriche_100.csv",
        ],
        roots,
    )

    if df_note is not None:
        id_note = next((c for c in ["ID_Opera", "id_opera", "opera", "id"] if c in df_note.columns), None)
        df_note_clean = df_note.copy()
        if id_note is not None:
            df_note_clean["num"] = estrai_indice_opera(df_note_clean[id_note])
            df_merged = pd.merge(
                df_base, df_note_clean.drop(columns=[id_note]), on="num", how="left"
            )
        else:
            df_merged = pd.concat(
                [df_base.reset_index(drop=True), df_note_clean.reset_index(drop=True)], axis=1
            )
    else:
        df_merged = df_base.copy()

    col_testo_extra = [
        c
        for c in df_merged.columns
        if any(
            k in c.lower()
            for k in ["nota", "note", "comment", "osserv", "audit", "falla", "tradimento"]
        )
        and c not in campi_testo
    ]
    note_combinate = (
        df_merged[col_testo_extra].fillna("").astype(str).agg(" ".join, axis=1)
        if col_testo_extra
        else pd.Series([""] * len(df_merged))
    )

    kw_storico = [
        "stile",
        "epoca",
        "storico",
        "storica",
        "pennellata",
        "materia",
        "identità",
        "identita",
        "autore",
        "artista",
        "anonim",
        "tenuta nominale",
        "perdita",
    ]
    kw_spazio = [
        "sinistra",
        "destra",
        "inversione",
        "invertito",
        "invertita",
        "postura",
        "posa",
        "sguardo",
        "orientamento",
        "primo piano",
        "sfondo",
        "spaziale",
        "compositiv",
    ]
    kw_norm = [
        "allucinazion",
        "normalizzazion",
        "standard",
        "generico",
        "generica",
        "riempimento",
        "inventat",
        "cliché",
        "cliche",
    ]

    df_merged["falla_1_perdita_storico_estetica"] = (
        rileva_flag_testuale(note_combinate, kw_storico) | (df_merged["marcatori_anon"] > 0)
    )
    df_merged["falla_2_inversioni_spaziali"] = (
        rileva_flag_testuale(note_combinate, kw_spazio) | (~df_merged["ha_dettagli_compositivi"])
    )
    df_merged["falla_3_normalizzazione_allucinazione"] = (
        rileva_flag_testuale(note_combinate, kw_norm)
        | (df_merged["parole_scheda"] <= soglia_breve)
        | (df_merged["campi_compilati"] <= 2)
    )

    df_merged["falla_prevalente"] = df_merged.apply(classifica_falla_prevalente, axis=1)

    def _elenco_falle_opera(r: pd.Series) -> str:
        attive = []
        if r["falla_1_perdita_storico_estetica"]:
            attive.append("Perdita storico-estetica")
        if r["falla_2_inversioni_spaziali"]:
            attive.append("Inversioni spaziali/posturali")
        if r["falla_3_normalizzazione_allucinazione"]:
            attive.append("Normalizzazione/allucinazione")
        return "; ".join(attive) if attive else "Nessuna criticità critica"

    df_merged["falle_rilevate"] = df_merged.apply(_elenco_falle_opera, axis=1)

    n_tot = len(df_merged)
    tabella_macro = pd.DataFrame(
        [
            {
                "macro_falla": "Perdita identità storico-estetica (tenuta nominale)",
                "opere_coinvolte": int(df_merged["falla_1_perdita_storico_estetica"].sum()),
                "incidenza_pct": round(
                    float(df_merged["falla_1_perdita_storico_estetica"].mean() * 100), 1
                ),
                "causa_principale": "Sostituzione autoriale e neutralizzazione del contesto storico-artistico",
            },
            {
                "macro_falla": "Inversioni spaziali, direzionali o posturali",
                "opere_coinvolte": int(df_merged["falla_2_inversioni_spaziali"].sum()),
                "incidenza_pct": round(
                    float(df_merged["falla_2_inversioni_spaziali"].mean() * 100), 1
                ),
                "causa_principale": "Assenza di Dettagli_Compositivi (36%) o assi/pose non vincolati",
            },
            {
                "macro_falla": "Normalizzazione e allucinazione compensativa",
                "opere_coinvolte": int(df_merged["falla_3_normalizzazione_allucinazione"].sum()),
                "incidenza_pct": round(
                    float(df_merged["falla_3_normalizzazione_allucinazione"].mean() * 100), 1
                ),
                "causa_principale": "Schede brevi (<=25° percentile) o con <=2 campi compilati",
            },
        ]
    )

    tabella_prevalente = (
        df_merged["falla_prevalente"]
        .value_counts(dropna=False)
        .rename_axis("falla_prevalente")
        .reset_index(name="n_opere")
    )
    tabella_prevalente["pct"] = (tabella_prevalente["n_opere"] / n_tot * 100).round(1)

    df_elenco_100 = df_merged.sort_values("num")[
        [
            "opera",
            "parole_scheda",
            "campi_compilati",
            "ha_dettagli_compositivi",
            "marcatori_anon",
            "falla_prevalente",
            "falle_rilevate",
        ]
    ].reset_index(drop=True)

    genera_grafico_falle(tabella_macro, df_merged, OUT_DIR)

    tabella_macro.to_csv(OUT_DIR / "tabella_macro_falle.csv", index=False, encoding="utf-8-sig")
    tabella_prevalente.to_csv(
        OUT_DIR / "tabella_falla_prevalente.csv", index=False, encoding="utf-8-sig"
    )
    df_elenco_100.to_csv(
        OUT_DIR / "tabella_elenco_falle_100_opere.csv", index=False, encoding="utf-8-sig"
    )

    md_lines = [
        "# Analisi Qualitativa delle Falle sulle 100 Opere Generate\n",
        f"- **Corpus:** {n_tot} opere (fonte: `{path_corpus.name}`"
        + (f" + `{path_note.name}`" if path_note is not None else "")
        + ")\n",
        "## 1. Riepilogo delle macro-falle nel corpus\n",
        df_to_markdown(tabella_macro),
        "## 2. Distribuzione della falla prevalente per opera\n",
        df_to_markdown(tabella_prevalente),
        "## 3. Elenco completo delle falle per singola opera (Opera 1 – Opera 100)\n",
        df_to_markdown(df_elenco_100),
    ]
    (OUT_DIR / "report_falle_100_opere.md").write_text("\n".join(md_lines), encoding="utf-8")

    esporta_excel(
        {
            "1_Riepilogo_Macro_Falle": tabella_macro,
            "2_Falla_Prevalente": tabella_prevalente,
            "3_Elenco_100_Opere": df_elenco_100,
        },
        OUT_DIR / "report_falle_qualitative_100.xlsx",
    )

    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", 120)
    pd.set_option("display.width", 240)

    print(f"Grafico e tabelle salvati in:\n  {OUT_DIR}")
    print("\n=== 1. RIEPILOGO MACRO-FALLE ===")
    print(tabella_macro.to_string(index=False))
    print("\n=== 2. FALLA PREVALENTE PER OPERA ===")
    print(tabella_prevalente.to_string(index=False))
    print("\n=== 3. ELENCO DELLE FALLE PER LE 100 OPERE ===")
    print(df_elenco_100.to_string(index=False))


if __name__ == "__main__":
    main()