import json
import os
import re
import time
from pathlib import Path

import pandas as pd
from google import genai
from google.genai import types
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils.dataframe import dataframe_to_rows
from pydantic import BaseModel, Field

# ============================================================================
# INSERISCI QUI LA TUA CHIAVE API DI GEMINI TRA LE VIRGOLETTE
# Esempio: API_KEY = "AIzaSy..."
# ============================================================================
API_KEY = "INSERISCI_QUI_LA_TUA_CHIAVE"
# ============================================================================
MODEL_NAME = "gemini-2.5-flash"
PAUSA_API = 1.5
OUTPUT_DIR = Path("progetto_arte_chiave")
CSV_OUTPUT = OUTPUT_DIR / "dipinti_tabella_completissima.csv"
EXCEL_OUTPUT = OUTPUT_DIR / "dipinti_tabella_completissima.xlsx"

DESCRIZIONE_NIGHTHAWKS_FALLBACK = (
    "Il dipinto raffigura quattro personaggi seduti al bancone o all'interno di una tavola calda "
    "aperta di notte in una strada urbana deserta. In primo piano, lungo il bancone illuminato, "
    "si notano due avventori seduti su sgabelli, un terzo cliente di spalle e il barista intento "
    "a servire. La composizione è costruita su linee orizzontali e diagonali nette, con un'ampia "
    "vetrata ad angolo che taglia lo spazio verso l'esterno. L'ambientazione notturna è dominata "
    "da tonalità scure e verdi-bluastre sul marciapiede e sulla strada, in netto contrasto con la "
    "luce artificiale intensa e calda delle lampade al neon del locale."
)


class SuddivisioneOpera(BaseModel):
    soggetto_principale: str = Field(
        description=(
            "Chi o cosa viene raffigurato, il tema o episodio narrativo e i tratti distintivi "
            "del soggetto. Escludi dimensioni, date, musei, storia, restauri, luce e colori."
        )
    )
    elementi_primo_piano: str = Field(
        description=(
            "Figure, parti del corpo, gesti, mani, sguardi, abiti o oggetti posti in primo piano "
            "o in evidenza ravvicinata. Non ripetere frasi già assegnate ad altre colonne."
        )
    )
    dettagli_compositivi: str = Field(
        description=(
            "Impostazione compositiva, prospettiva, taglio geometrico, simmetria, proporzioni, "
            "pose e organizzazione spaziale delle figure."
        )
    )
    ambientazione_luce_colori: str = Field(
        description=(
            "ESCLUSIVAMENTE luogo/ambientazione/paesaggio/sfondo, fonti di luce, chiaroscuro, "
            "ombre, luminosità, colori e tavolozza cromatica. NON inserire dimensioni (cm), "
            "datazioni, musei, committenze, restauri, numero di visitatori o aneddoti storici."
        )
    )


def trova_file_input() -> Path:
    base_dir = Path(__file__).resolve().parent
    cwd = Path.cwd()
    home = Path.home()
    nomi_file = [
        "dipinti_wikipedia_puliti_2.json",
        "dipinti_wikipedia_puliti.json",
        "dipinti_wikipedia_auto.json",
    ]
    cartelle_candidate = [
        cwd,
        cwd / "progetto_arte_chiave",
        cwd / "progetto_arte_dati",
        base_dir,
        base_dir / "progetto_arte_chiave",
        base_dir / "progetto_arte_dati",
        base_dir.parent,
        base_dir.parent / "progetto_arte_chiave",
        base_dir.parent / "progetto_arte_dati",
        home / "Desktop",
        home / "Desktop" / "progetto_arte_chiave",
        home / "Desktop" / "progetto_arte_dati",
        home / "Downloads",
    ]
    percorsi_controllati = []
    for cartella in cartelle_candidate:
        for nome in nomi_file:
            p = cartella / nome
            percorsi_controllati.append(str(p))
            if p.exists() and p.is_file():
                print(f"File di input trovato: {p}")
                return p

    for radice in [base_dir, cwd, home / "Desktop"]:
        if radice.exists():
            for nome in nomi_file:
                trovati = list(radice.rglob(nome))
                if trovati:
                    print(f"File di input trovato tramite ricerca: {trovati[0]}")
                    return trovati[0]

    elenco_tentativi = "\n - ".join(percorsi_controllati[:12])
    raise FileNotFoundError(
        "Nessun file JSON di input trovato.\n"
        "Controlla dove hai salvato 'dipinti_wikipedia_puliti_2.json' (es. in "
        "/Users/giuliasisti/Desktop/progetto/ o in progetto_arte_chiave/).\n"
        f"Esempi di percorsi controllati:\n - {elenco_tentativi}"
    )


def normalizza_testo(testo: str) -> str:
    return re.sub(r"\s+", " ", testo or "").strip()


def verifica_e_ripulisci_descrizione(titolo: str, autore: str, desc: str) -> str:
    testo = normalizza_testo(desc)
    titolo_l = (titolo or "").lower()
    autore_l = (autore or "").lower()
    if "nighthawks" in titolo_l and "hopper" in autore_l:
        if (
            "tom waits" in testo.lower()
            or "doppio album" in testo.lower()
            or "lato a" in testo.lower()
            or not testo
        ):
            return DESCRIZIONE_NIGHTHAWKS_FALLBACK
    return testo


def rimuovi_duplicati_tra_colonne(sezioni: dict[str, str]) -> dict[str, str]:
    ordine = [
        "Soggetto_Principale",
        "Elementi_Primo_Piano",
        "Dettagli_Compositivi",
        "Ambientazione_Luce_Colori",
    ]
    viste = set()
    pulite = {}
    for col in ordine:
        grezzo = sezioni.get(col, "")
        frasi = [f.strip() for f in re.split(r"(?<=[.!?])\s+", grezzo) if f.strip()]
        uniche = []
        for frase in frasi:
            chiave = re.sub(r"\W+", "", frase.lower())
            if chiave and chiave not in viste:
                viste.add(chiave)
                uniche.append(frase)
        pulite[col] = " ".join(uniche)
    return pulite


def fallback_euristico(desc: str) -> dict[str, str]:
    frasi = [f.strip() for f in re.split(r"(?<=[.!?])\s+", desc.strip()) if f.strip()]
    soggetto, primo_piano, compositivi, alc = [], [], [], []
    re_alc = re.compile(
        r"\b(luce|luci|luminos\w*|colore|colori|cromatic\w*|tavolozza|chiaroscuro|ombra|ombre|"
        r"sfumato|penombra|giallo|rosso|blu|azzurr\w*|verde|nero|bianco|oro|dorat\w*|ocra|"
        r"paesaggio|sfondo|ambiente|ambient\w*|cielo|notte|notturn\w*|sera|mare|stanza|strada)\b",
        re.I,
    )
    re_meta = re.compile(
        r"\b(cm\b|mm\b|conservat\w*|museo|galleria|restaur\w*|visitator\w*|propriet\w*|"
        r"collezione|databil\w*|commission\w*|secolo\b)\b",
        re.I,
    )
    re_pp = re.compile(
        r"\b(primo piano|in basso|basso|piedi|mano|mani|dito|dita|sguardo|sguardi|volto|viso|"
        r"abito|vesti|mantello|turbante|perla|collana)\b",
        re.I,
    )
    re_comp = re.compile(
        r"\b(composizione|compositiv\w*|prospettiva|simmetr\w*|diagonal\w*|orizzontal\w*|"
        r"vertical\w*|struttura|taglio|spazio|spazial\w*|posa|contrapposto|settori|colonne)\b",
        re.I,
    )
    for frase in frasi:
        if re_alc.search(frase) and not re_meta.search(frase):
            alc.append(frase)
        elif re_pp.search(frase):
            primo_piano.append(frase)
        elif re_comp.search(frase):
            compositivi.append(frase)
        elif not re_meta.search(frase):
            soggetto.append(frase)

    if not soggetto and frasi:
        soggetto = [frasi[0]]
    if not primo_piano and len(frasi) > 1:
        primo_piano = [frasi[1]]
    if not compositivi and len(frasi) > 2:
        compositivi = [frasi[2]]
    if not alc and len(frasi) > 3:
        for frase in frasi:
            if not re_meta.search(frase) and frase not in soggetto:
                alc = [frase]
                break

    return rimuovi_duplicati_tra_colonne(
        {
            "Soggetto_Principale": " ".join(soggetto),
            "Elementi_Primo_Piano": " ".join(primo_piano),
            "Dettagli_Compositivi": " ".join(compositivi),
            "Ambientazione_Luce_Colori": " ".join(alc),
        }
    )


def suddividi_con_gemini(
    client: genai.Client, titolo: str, autore: str, descrizione: str
) -> dict[str, str]:
    prompt = f"""
Analizza la descrizione del dipinto "{titolo}" di {autore} e suddividila nelle quattro categorie richieste.
REGOLE RIGIDE:
1. Usa ESCLUSIVAMENTE informazioni presenti nella descrizione fornita, in italiano.
2. In "ambientazione_luce_colori" inserisci SOLO riferimenti ad ambientazione/luogo/paesaggio/sfondo, luce/illuminazione/ombre/chiaroscuro e colori/tavolozza. ESCLUDI misure, date, musei, restauri, storia o aneddoti.
3. Non ripetere la stessa frase in più colonne: assegna ogni frase alla categoria più pertinente.
4. Se una categoria non ha informazioni pertinenti nel testo, lascia la stringa vuota "".

Descrizione del dipinto:
\"\"\"
{descrizione}
\"\"\"
"""
    risposta = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SuddivisioneOpera,
            temperature=0.1,
        ),
    )
    parsed = SuddivisioneOpera.model_validate_json(risposta.text)
    grezzo = {
        "Soggetto_Principale": normalizza_testo(parsed.soggetto_principale),
        "Elementi_Primo_Piano": normalizza_testo(parsed.elementi_primo_piano),
        "Dettagli_Compositivi": normalizza_testo(parsed.dettagli_compositivi),
        "Ambientazione_Luce_Colori": normalizza_testo(parsed.ambientazione_luce_colori),
    }
    return rimuovi_duplicati_tra_colonne(grezzo)


def salva_excel_formattato(df: pd.DataFrame, excel_output: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Tabella Completissima"
    for r in dataframe_to_rows(df, index=False, header=True):
        ws.append(r)

    header_fill = PatternFill(start_color="1F385C", end_color="1F385C", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    border_thin = Border(
        left=Side(style="thin", color="D9D9D9"),
        right=Side(style="thin", color="D9D9D9"),
        top=Side(style="thin", color="D9D9D9"),
        bottom=Side(style="thin", color="D9D9D9"),
    )

    for col_num in range(1, len(df.columns) + 1):
        cell = ws.cell(row=1, column=col_num)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=1, max_col=ws.max_column):
        for cell in row:
            cell.border = border_thin
            cell.alignment = Alignment(vertical="top", wrap_text=True)

    col_widths = {
        "A": 14,
        "B": 28,
        "C": 24,
        "D": 38,
        "E": 36,
        "F": 38,
        "G": 42,
    }
    for col_letter, width in col_widths.items():
        ws.column_dimensions[col_letter].width = width

    wb.save(excel_output)


def elabora_tabella() -> None:
    chiave = API_KEY.strip()
    if not chiave or chiave == "INSERISCI_QUI_LA_TUA_CHIAVE":
        chiave = os.environ.get("GEMINI_API_KEY", "").strip()
    if not chiave:
        raise ValueError(
            "Chiave API mancante: inserisci la tua chiave in API_KEY all'inizio dello script."
        )

    input_path = trova_file_input()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = genai.Client(api_key=chiave)

    with input_path.open("r", encoding="utf-8") as f:
        opere = json.load(f)

    rows = []
    totale = len(opere)
    for idx, opera in enumerate(opere, start=1):
        id_val = opera.get("id", idx)
        titolo = normalizza_testo(opera.get("titolo", ""))
        autore = normalizza_testo(opera.get("autore", ""))
        desc = verifica_e_ripulisci_descrizione(
            titolo, autore, opera.get("descrizione_wikipedia", "")
        )
        print(f"[{idx}/{totale}] Elaborazione: {titolo} ({autore})...")
        try:
            sezioni = suddividi_con_gemini(client, titolo, autore, desc)
            time.sleep(PAUSA_API)
        except Exception as e:
            print(f"  [Fallback euristico] Errore API: {e}")
            sezioni = fallback_euristico(desc)

        rows.append(
            {
                "ID_Opera": f"Opera {id_val}",
                "Titolo": titolo,
                "Autore": autore,
                "Soggetto_Principale": sezioni["Soggetto_Principale"],
                "Elementi_Primo_Piano": sezioni["Elementi_Primo_Piano"],
                "Dettagli_Compositivi": sezioni["Dettagli_Compositivi"],
                "Ambientazione_Luce_Colori": sezioni["Ambientazione_Luce_Colori"],
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(CSV_OUTPUT, index=False, encoding="utf-8-sig")
    salva_excel_formattato(df, EXCEL_OUTPUT)
    print(f"\nTabella completissima CSV generata con successo: '{CSV_OUTPUT}'")
    print(f"Tabella completissima Excel generata con successo: '{EXCEL_OUTPUT}'")


if __name__ == "__main__":
    elabora_tabella()