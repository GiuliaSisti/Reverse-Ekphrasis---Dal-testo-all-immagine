from getpass import getpass
import os
from pathlib import Path
import re
import sys
from typing import Any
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
OUT_DIR = PROGETTO_DIR / "output_tdl" / "fase7_report_finale"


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


def testo_compatto(val: Any, max_len: int = 56) -> str:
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

    p_audit = find_file_by_name("Fase4B_audit_iconografico.csv", roots)
    p_fase5 = find_file_by_name("fase5_confronto_metriche_audit.csv", roots)
    p_fase6 = find_file_by_name("fase6_mappatura_tradimenti.csv", roots)
    p_fase6_sum = find_file_by_name("fase6_riepilogo_tradimenti.csv", roots)

    if not p_audit:
        raise FileNotFoundError("File Fase4B_audit_iconografico.csv non trovato.")

    df_audit = pd.read_csv(p_audit)
    if "stato" in df_audit.columns:
        df_audit_ok = df_audit[df_audit["stato"].astype(str).str.strip().str.upper() == "OK"].copy()
    else:
        df_audit_ok = df_audit.copy()

    df_audit_ok["punteggio_num"] = pd.to_numeric(
        df_audit_ok.get("punteggio_fedelta_semantica"), errors="coerce"
    )

    tot_audit = len(df_audit)
    tot_ok = len(df_audit_ok)
    media_score = float(df_audit_ok["punteggio_num"].mean()) if tot_ok and df_audit_ok["punteggio_num"].notna().any() else None

    df_f5 = pd.read_csv(p_fase5) if p_fase5 else pd.DataFrame()
    df_f6 = pd.read_csv(p_fase6) if p_fase6 else pd.DataFrame()
    df_f6_sum = pd.read_csv(p_fase6_sum) if p_fase6_sum else pd.DataFrame()

    # Costruzione tabella riepilogativa per sezione/indicatore (niente celle caotiche)
    righe_dossier: list[dict[str, Any]] = [
        {
            "sezione": "Fase 4B — Audit iconografico",
            "indicatore": "Casi completati (stato OK)",
            "valore": f"{tot_ok}/{tot_audit}",
            "nota": testo_compatto(f"Fedeltà media: {fmt_num(media_score, 2)} / 5.0", 56),
        }
    ]

    if not df_f5.empty and "regime_confronto" in df_f5.columns:
        reg_counts = df_f5["regime_confronto"].value_counts(dropna=False).to_dict()
        for k, v in reg_counts.items():
            righe_dossier.append(
                {
                    "sezione": "Fase 5 — Metriche vs Audit",
                    "indicatore": testo_compatto(f"Regime: {k}", 32),
                    "valore": str(v),
                    "nota": "Confronto tra scarto quantitativo normalizzato e fedeltà audit",
                }
            )
    else:
        righe_dossier.append(
            {
                "sezione": "Fase 5 — Metriche vs Audit",
                "indicatore": "Stato input Fase 5",
                "valore": "Non rilevato" if df_f5.empty else "Disponibile",
                "nota": "Eseguire fase5.py per includere i regimi di confronto",
            }
        )

    if not df_f6_sum.empty:
        for _, r in df_f6_sum.iterrows():
            righe_dossier.append(
                {
                    "sezione": "Fase 6 — Macro-dinamiche",
                    "indicatore": testo_compatto(r.get("macro_dinamica", ""), 32),
                    "valore": f"{r.get('incidenza_pct', '-')}% ({r.get('casi_interessati', '-')}/{r.get('totale_ok', '-')})",
                    "nota": "Incidenza della dinamica di 'tradimento' sui casi OK",
                }
            )
    else:
        righe_dossier.append(
            {
                "sezione": "Fase 6 — Macro-dinamiche",
                "indicatore": "Stato input Fase 6",
                "valore": "Non rilevato" if df_f6.empty else "Disponibile",
                "nota": "Eseguire fase6.py per includere l'incidenza delle macro-dinamiche",
            }
        )

    df_dossier = pd.DataFrame(righe_dossier)
    out_csv = OUT_DIR / "fase7_report_finale.csv"
    sintesi_csv = OUT_DIR / "fase7_tabella_sintesi.csv"
    df_dossier.to_csv(out_csv, index=False, encoding="utf-8-sig")
    df_dossier.to_csv(sintesi_csv, index=False, encoding="utf-8-sig")

    md_lines = [
        "# Fase 7 — Conclusioni strutturali (Ekphrasis e immagini generative)",
        "",
        "## 1. Sintesi quantitativa e qualitativa del corpus",
        f"- **Opere valutate in audit (Fase 4B):** {tot_ok} completate su {tot_audit} totali (punteggio medio di fedeltà semantica: **{fmt_num(media_score, 2)} / 5.0**).",
    ]

    if not df_f5.empty and "regime_confronto" in df_f5.columns:
        md_lines.append("- **Confronto metriche/audit (Fase 5):**")
        for k, v in df_f5["regime_confronto"].value_counts(dropna=False).items():
            md_lines.append(f"  - {k}: {v}")

    if not df_f6_sum.empty:
        md_lines.append("- **Macro-dinamiche di 'tradimento' (Fase 6):**")
        for _, r in df_f6_sum.iterrows():
            md_lines.append(
                f"  - {r.get('macro_dinamica')}: **{r.get('incidenza_pct')}%** ({r.get('casi_interessati')}/{r.get('totale_ok')})"
            )

    md_lines.extend(
        [
            "",
            "## 2. Risposta alla domanda di ricerca",
            "La traduzione visiva di descrizioni testuali anonimizzate (*ekphrasis*) tramite modelli generativi tende a conservare il soggetto o il motivo nominale di base, ma spesso **appiattisce la densità storico-estetica**, normalizza i dettagli verso convenzioni visive ricorrenti e introduce scarti compositivi o posturali quando il testo non vincola in modo stringente spazio e materia.",
            "",
            "## 3. Valore del metodo multi-livello",
            "L'integrazione tra **analisi quantitativa dell'immagine** (Fasi 2–3), **audit iconografico qualitativo** (Fase 4B) e **mappatura delle macro-dinamiche** (Fase 6) evita letture parziali: i numeri intercettano scarti globali di superficie o composizione, mentre la lettura iconografica coglie perdite di senso, stile e coerenza storico-artistica che una metrica numerica da sola non distingue.",
            "",
            "## 4. Limiti e prospettive",
            "- **Copertura del campione:** il confronto incrociato riflette il sottoinsieme di opere con audit completato e metriche allineate; estendere l'audit all'intero dataset rafforzerà la solidità statistica.",
            "- **Prospettive:** il confronto tra descrizioni testuali e ricostruzioni visive può essere approfondito analizzando categorie iconografiche specifiche, vincoli di stile/epoca e soglie di divergenza tra metrica e giudizio critico.",
        ]
    )

    md_path = OUT_DIR / "fase7_conclusioni_strutturali.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    tabella_print = pd.DataFrame(
        {
            "Sezione": df_dossier["sezione"].apply(lambda x: testo_compatto(x, 28)),
            "Indicatore": df_dossier["indicatore"].apply(lambda x: testo_compatto(x, 32)),
            "Valore": df_dossier["valore"].apply(lambda x: testo_compatto(x, 20)),
            "Nota": df_dossier["nota"].apply(lambda x: testo_compatto(x, 54)),
        }
    )

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 56)

    print(
        f"\nFase 7 completata.\n- Report Markdown: {md_path}\n- Tabella chiara CSV: {sintesi_csv}\n- CSV completo: {out_csv}"
    )
    print("\n--- Tabella sintetica dossier Fase 7 ---")
    print(tabella_print.to_string(index=False))


if __name__ == "__main__":
    main()