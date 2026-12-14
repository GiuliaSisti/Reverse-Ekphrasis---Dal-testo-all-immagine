import json
import re
from collections import Counter
from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import pandas as pd

# --- CONFIGURAZIONE ---
API_KEY = ""

SCRIPT_DIR = Path(__file__).resolve().parent
PROGETTO_DIR = (
    SCRIPT_DIR.parents[1]
    if SCRIPT_DIR.name == "analisi.py" and SCRIPT_DIR.parent.name == "progetto_arte_chiave"
    else Path.cwd()
)
CHIAVE_DIR = PROGETTO_DIR / "progetto_arte_chiave"
TEXT_PATH = CHIAVE_DIR / "opere_anonime.json"
OUT_DIR = PROGETTO_DIR / "output_tdl" / "fase1_testi"

DESC_FIELDS = [
    "Soggetto_Principale",
    "Elementi_Primo_Piano",
    "Dettagli_Compositivi",
    "Ambientazione_Luce_Colori",
]

# Stop words italiane (incluse forme accentate ed elise) + parole meta-descrittive
STOPWORDS_IT = {
    "a", "ad", "al", "allo", "alla", "ai", "agli", "alle", "all", "anche", "ancora",
    "avere", "che", "chi", "ci", "ciò", "cio", "come", "con", "contro", "cui",
    "da", "dal", "dallo", "dalla", "dai", "dagli", "dalle", "dall", "de", "del",
    "dello", "della", "dei", "degli", "delle", "dell", "dentro", "di", "dopo",
    "dove", "due", "e", "ed", "era", "erano", "essere", "essendo", "fa",
    "fino", "fra", "fu", "gli", "ha", "hanno", "ho", "i", "il", "in", "infatti",
    "intorno", "io", "la", "le", "lei", "li", "lo", "loro", "lui", "ma",
    "me", "mentre", "mi", "mia", "mie", "miei", "mio", "molto", "nei",
    "negli", "nella", "nelle", "nello", "nell", "nel", "no", "noi", "non",
    "nostra", "nostre", "nostri", "nostro", "o", "od", "ogni", "oltre", "ora",
    "per", "perché", "perche", "però", "pero", "più", "piu", "po", "poi",
    "prima", "proprio", "può", "puo", "quale", "quali", "quando", "quanto",
    "quasi", "quella", "quelle", "quelli", "quello", "questa", "queste",
    "questi", "questo", "qui", "quindi", "se", "sei", "senza", "si", "sia",
    "siamo", "siete", "solo", "sono", "sopra", "sotto", "sta", "stanno",
    "stato", "stata", "state", "stati", "su", "sua", "sue", "sui", "sul",
    "sulla", "sulle", "sullo", "sull", "suo", "suoi", "tanto", "te", "ti",
    "tra", "tre", "tu", "tua", "tue", "tuo", "tuoi", "tutta", "tutte",
    "tutti", "tutto", "un", "una", "uno", "verso", "vi", "via", "vicino",
    "voi", "vostra", "vostre", "vostri", "vostro", "autore", "artista",
    "pittore", "opera", "dipinto", "quadro", "immagine", "scena", "mostra",
    "rappresenta", "raffigura", "vede", "vedono", "appare", "sembra",
    "presenta", "caratterizzato", "caratterizzata", "elementi",
}

CAMPI_SEMANTICI_PITTURA: dict[str, tuple[str, ...]] = {
    "Colore e cromatismo": (
        "color", "cromat", "tonalit", "tinta", "tinte", "ross", "blu", "azzurr",
        "verd", "giall", "or", "dorat", "bianc", "ner", "grig", "brun", "marr",
        "viola", "purpur", "rosa", "ocra", "scur", "chiar", "vivac", "tenu",
        "cald", "fredd", "contrast", "pastell", "satur", "pallid",
    ),
    "Luce e atmosfera": (
        "luc", "lumin", "illumin", "ombr", "chiaroscur", "baglior", "rifless",
        "penombr", "radios", "brillant", "soffus", "ciel", "nuvol", "sol",
        "tramont", "alba", "notturn", "atmosfer", "nebbi", "foschi", "ragg",
        "splend", "oscur", "controluc",
    ),
    "Spazio e composizione": (
        "sfond", "prim", "pian", "centr", "sinistr", "destr", "prospettiv",
        "orizzont", "profondit", "intern", "estern", "paesagg", "architettur",
        "colonn", "arc", "finestr", "port", "tavol", "stanz", "campagn",
        "montagn", "collin", "mare", "fium", "alber", "giardin", "strad",
        "simmetr", "diagon", "inquadratur", "composit", "disposiz",
    ),
    "Figura umana e gestualità": (
        "volt", "vis", "sguard", "occh", "man", "bracc", "figur", "uom",
        "uomin", "donn", "bambin", "angiol", "angel", "madonn", "crist",
        "sant", "corp", "test", "capell", "barba", "postur", "pos", "gest",
        "abit", "vest", "mantell", "pannegg", "tessut", "nud", "grupp",
        "foll", "profil", "sedut", "pied", "ginocchi",
    ),
    "Tecnica e stile": (
        "pennellat", "tel", "oli", "tratt", "realistic", "naturalistic",
        "sfumat", "dettagl", "contorn", "line", "defin", "morb", "nitid",
        "pittoric", "stile", "class", "barocc", "rinasciment", "impression",
        "drammatic", "solenn", "delicat", "materic", "superfic",
    ),
}


def classifica_parola_pittura(token: str) -> str | None:
    for campo, prefixes in CAMPI_SEMANTICI_PITTURA.items():
        if token.startswith(prefixes):
            return campo
    return None


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not TEXT_PATH.exists():
        raise FileNotFoundError(f"File non trovato: {TEXT_PATH}")

    with TEXT_PATH.open("r", encoding="utf-8") as f:
        raw: Any = json.load(f)

    records = raw if isinstance(raw, list) else (
        next(iter(raw.values())) if isinstance(raw, dict) and len(raw) == 1 else list(raw.values())
    )

    freq_totale: Counter[str] = Counter()
    doc_freq: Counter[str] = Counter()
    campo_parola: dict[str, str] = {}

    for rec in records:
        if not isinstance(rec, dict):
            continue
        testo = " ".join(str(rec.get(col, "")).strip() for col in DESC_FIELDS if rec.get(col))
        tokens = re.findall(r"[a-zàèéìòù]+", testo.lower())

        parole_opera: set[str] = set()
        for tok in tokens:
            if len(tok) <= 2 or tok in STOPWORDS_IT:
                continue
            campo = classifica_parola_pittura(tok)
            if campo is not None:
                freq_totale[tok] += 1
                campo_parola[tok] = campo
                parole_opera.add(tok)

        for tok in parole_opera:
            doc_freq[tok] += 1

    righe = []
    for parola, count in freq_totale.most_common():
        righe.append({
            "parola": parola,
            "campo_semantico": campo_parola[parola],
            "occorrenze_totali": count,
            "presente_in_n_opere": doc_freq[parola],
        })

    df_lessico = pd.DataFrame(righe)
    csv_path = OUT_DIR / "tabella_lessico_pittura.csv"
    df_lessico.to_csv(csv_path, index=False)

    print(f"Totale parole distinte del campo semantico della pittura trovate: {len(df_lessico)}\n")
    print("--- TOP 30 PAROLE PITTORICHE PIÙ RICORRENTI ---")
    print(df_lessico.head(30).to_string(index=False))

    # Grafico Top 25 parole pittoriche
    top25 = df_lessico.head(25).iloc[::-1]
    colori_campo = {
        "Figura umana e gestualità": "#2b5c8f",
        "Spazio e composizione": "#3a8f6e",
        "Colore e cromatismo": "#c45b33",
        "Tecnica e stile": "#8c569b",
        "Luce e atmosfera": "#d49b27",
    }
    bar_colors = [colori_campo.get(c, "#555555") for c in top25["campo_semantico"]]

    plt.figure(figsize=(11, 8))
    plt.barh(top25["parola"], top25["occorrenze_totali"], color=bar_colors)
    plt.title("Top 25 parole del campo semantico della pittura nelle 100 descrizioni")
    plt.xlabel("Numero di ripetizioni (occorrenze totali)")
    plt.grid(axis="x", linestyle="--", alpha=0.4)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=col, label=lbl)
        for lbl, col in colori_campo.items()
    ]
    plt.legend(handles=handles, title="Campo semantico", loc="lower right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "top25_lessico_pittura.png", dpi=200)
    plt.close()

    print(f"\nTabella completa salvata in: {csv_path}")
    print(f"Grafico salvato in: {OUT_DIR / 'top25_lessico_pittura.png'}")


if __name__ == "__main__":
    main()