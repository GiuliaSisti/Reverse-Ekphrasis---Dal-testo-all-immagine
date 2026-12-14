import os
import sys
import json
import glob
import time
from getpass import getpass
import pandas as pd
from PIL import Image
from pydantic import BaseModel, Field

from google import genai
from google.genai import types


# --- CONFIGURAZIONE ---
API_KEY = "AQ.Ab8RN6KP_O7jnEZEznnYUpuAwUSosnSnz-rjecwo8CU13yuJzg"

FILE_FEDELI = "casi_studio_piu_fedeli.csv"
FILE_DIVERGENTI = "casi_studio_piu_divergenti.csv"

POSSIBILI_DATASET_GENERALI = [
    "risultati_fase2_metriche.csv",
    "analisi_metriche_visive.csv",
    "dataset_completo_100_opere.csv",
    "opere_wikipedia_anonime.csv",
    "dataset_opere.xlsx"
]

DIR_ORIGINALI_CANDIDATE = ["immagini_originali", "originali", "images_original", "opere_originali"]
DIR_GENERATE_CANDIDATE = ["immagini_generate", "generate", "images_generated", "opere_generate"]

ID_OPERE_BLOCCATE = [13, 30, 39, 49, 78]

# Quanti casi analizzare per ciascuna categoria (es. 10 fedeli + 10 divergenti = 20 coppie)
N_CASI_PER_CATEGORIA = 10

# Modelli
MODELLO_AUDIT = "gemini-2.5-flash"
MODELLO_RISCRITTURA = "gemini-2.5-flash"
MODELLO_IMMAGINI = "imagen-3.0-generate-002"

# Imposta a False se vuoi solo la riscrittura neutra del prompt senza tentare la rigenerazione immagine
TENTA_RIGENERAZIONE_BLOCCATE = True

# Pausa tra le chiamate API (secondi) per evitare rate limit
PAUSA_TRA_CHIAMATE = 1.5

OUTPUT_CSV_AUDIT = "Fase4B_Audit_Semantico_Iconografico.csv"
OUTPUT_JSON_AUDIT = "Fase4B_Audit_Semantico_Iconografico.json"
OUTPUT_BLOCCATE_CSV = "Fase4B_Test_Opere_Bloccate.csv"
OUTPUT_DIR_BLOCCATE_GEN = "Fase4B_Bloccate_Rigenerate"


# ==============================================================================
# 2. SCHEMA PYDANTIC PER RISPOSTA STRUTTURATA DELL'AUDIT
# ==============================================================================
class AuditIconografico(BaseModel):
    punteggio_fedelta_semantica: int = Field(
        description="Da 1 (divergenza semantica totale / molte omissioni o invenzioni) a 5 (altissima fedeltà semantica a testo e originale)."
    )
    elementi_omessi: str = Field(
        description="Elementi, figure, oggetti, dettagli o attributi presenti nella descrizione o nell'originale ma assenti o persi nella generata."
    )
    allucinazioni_aggiunte: str = Field(
        description="Elementi, oggetti, figure o dettagli assenti nel testo/originale ma inventati o aggiunti arbitrariamente dall'AI."
    )
    coerenza_stile_epoca: str = Field(
        description="Valutazione di tecnica pittorica, resa materica, luce e coerenza storica/stilistica rispetto all'originale."
    )
    inversioni_spaziali_posturali: str = Field(
        description="Eventuali inversioni destra/sinistra, cambiamenti di posa, gesti, orientamento degli sguardi o diversa distribuzione spaziale."
    )
    giudizio_sintetico: str = Field(
        description="Breve sintesi storico-artistica e iconografica (2-3 frasi) sul perché l'immagine generata si avvicina o si allontana dall'originale."
    )


# ==============================================================================
# 3. FUNZIONI DI SUPPORTO FILE E IMMAGINI
# ==============================================================================
def ottieni_client_gemini() -> genai.Client:
    print("\n--- Autenticazione Gemini API ---")
    chiave = (API_KEY or "").strip()

    if chiave:
        print("Uso la chiave API impostata in CONFIGURAZIONE (API_KEY).")
    else:
        for tentativo in range(1, 4):
            try:
                chiave = getpass(f"Inserisci manualmente la tua GEMINI_API_KEY (tentativo {tentativo}/3): ").strip()
            except Exception:
                chiave = input(f"Inserisci manualmente la tua GEMINI_API_KEY e premi Invio (tentativo {tentativo}/3): ").strip()

            if chiave:
                break
            print("Attenzione: la chiave non può essere vuota.")

    if not chiave:
        print("ERRORE: Nessuna chiave API fornita. Operazione annullata.")
        sys.exit(1)

    os.environ["GEMINI_API_KEY"] = chiave
    return genai.Client(api_key=chiave)


def normalizza_id(val) -> str:
    if pd.isna(val):
        return ""
    s = str(val).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def trova_cartella_esistente(lista_candidate):
    for d in lista_candidate:
        if os.path.isdir(d):
            return d
    return "."


def trova_file_generale():
    for f in POSSIBILI_DATASET_GENERALI:
        if os.path.exists(f):
            return f
    for f in glob.glob("*.csv") + glob.glob("*.xlsx"):
        if f not in [FILE_FEDELI, FILE_DIVERGENTI, OUTPUT_CSV_AUDIT, OUTPUT_BLOCCATE_CSV]:
            return f
    return None


def trova_immagine(cartella, opera_id):
    if not cartella or not os.path.isdir(cartella):
        return None
    id_str = normalizza_id(opera_id)
    if not id_str:
        return None
    id_pad2 = id_str.zfill(2)
    id_pad3 = id_str.zfill(3)
    estensioni = ["jpg", "jpeg", "png", "webp", "JPG", "PNG"]
    pattern_candidati = []
    for ext in estensioni:
        pattern_candidati.extend([
            os.path.join(cartella, f"{id_str}.{ext}"),
            os.path.join(cartella, f"{id_pad2}.{ext}"),
            os.path.join(cartella, f"{id_pad3}.{ext}"),
            os.path.join(cartella, f"opera_{id_str}.{ext}"),
            os.path.join(cartella, f"opera_{id_pad2}.{ext}"),
            os.path.join(cartella, f"img_{id_str}.{ext}"),
            os.path.join(cartella, f"gen_{id_str}.{ext}"),
            os.path.join(cartella, f"*_{id_str}.{ext}"),
            os.path.join(cartella, f"*_{id_pad2}.{ext}"),
        ])
    for p in pattern_candidati:
        matches = glob.glob(p)
        if matches:
            return matches[0]
    return None


def carica_rgb(path):
    if not path or not os.path.exists(path):
        return None
    with Image.open(path) as im:
        return im.convert("RGB").copy()


def rileva_colonna(df, parole_chiave, default=None):
    if df is None or df.empty:
        return default
    for col in df.columns:
        col_low = str(col).lower()
        for kw in parole_chiave:
            if kw in col_low:
                return col
    return default


def arricchisci_da_generale(df_sub: pd.DataFrame, df_generale: pd.DataFrame, id_gen_col: str) -> pd.DataFrame:
    if df_generale is None or df_generale.empty or not id_gen_col:
        return df_sub
    id_sub_col = rileva_colonna(df_sub, ["id", "numero", "index"])
    if not id_sub_col:
        return df_sub

    mancanti = [c for c in df_generale.columns if c not in df_sub.columns]
    if not mancanti:
        return df_sub

    df_out = df_sub.copy()
    gen_dedup = df_generale.copy()
    gen_dedup["_id_norm"] = gen_dedup[id_gen_col].apply(normalizza_id)
    gen_dedup = gen_dedup[gen_dedup["_id_norm"] != ""].drop_duplicates(subset=["_id_norm"], keep="first")
    lookup = gen_dedup.set_index("_id_norm")

    id_series = df_out[id_sub_col].apply(normalizza_id)
    for col in mancanti:
        df_out[col] = id_series.map(lookup[col])

    return df_out


# ==============================================================================
# 4. AUDIT ICONOGRAFICO E SEMANTICO SU CASI STUDIO
# ==============================================================================
def esegui_audit_coppia(client: genai.Client, opera_id, titolo, descrizione, categoria, rank, path_orig, path_gen):
    img_orig = carica_rgb(path_orig)
    img_gen = carica_rgb(path_gen)

    if img_orig is None or img_gen is None:
        return {
            "categoria": categoria,
            "rank": rank,
            "id_opera": opera_id,
            "titolo": titolo,
            "stato": f"Immagini mancanti (orig={img_orig is not None}, gen={img_gen is not None})",
            "punteggio_fedelta_semantica": None,
            "elementi_omessi": "",
            "allucinazioni_aggiunte": "",
            "coerenza_stile_epoca": "",
            "inversioni_spaziali_posturali": "",
            "giudizio_sintetico": ""
        }

    prompt_istruzioni = f"""
Sei un esperto di storia dell'arte, iconografia e analisi visiva computazionale.
Ti vengono forniti:
1. La DESCRIZIONE ANONIMA (ekphrasis) usata come prompt per generare l'immagine.
2. La PRIMA IMMAGINE: l'opera d'arte ORIGINALE.
3. La SECONDA IMMAGINE: l'immagine GENERATA dall'AI a partire dalla sola descrizione anonima.

Confronta attentamente i tre elementi e compila la scheda strutturata richiesta con precisione analitica, senza inventare dettagli non osservabili.

Descrizione anonima:
\"\"\"{descrizione}\"\"\"
"""

    contents = [
        prompt_istruzioni,
        "IMMAGINE 1 — ORIGINALE:",
        img_orig,
        "IMMAGINE 2 — GENERATA DALL'AI:",
        img_gen
    ]

    try:
        response = client.models.generate_content(
            model=MODELLO_AUDIT,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=AuditIconografico,
                temperature=0.2
            )
        )
        if getattr(response, "parsed", None) is not None:
            dati = response.parsed.model_dump()
        else:
            dati = json.loads(response.text)

        return {
            "categoria": categoria,
            "rank": rank,
            "id_opera": opera_id,
            "titolo": titolo,
            "stato": "OK",
            **dati
        }
    except Exception as e:
        return {
            "categoria": categoria,
            "rank": rank,
            "id_opera": opera_id,
            "titolo": titolo,
            "stato": f"Errore API: {e}",
            "punteggio_fedelta_semantica": None,
            "elementi_omessi": "",
            "allucinazioni_aggiunte": "",
            "coerenza_stile_epoca": "",
            "inversioni_spaziali_posturali": "",
            "giudizio_sintetico": ""
        }


# ==============================================================================
# 5. TEST DI RISCRITTURA NEUTRA SU 5 OPERE BLOCCATE
# ==============================================================================
def test_opere_bloccate(client: genai.Client, df_generale: pd.DataFrame, cols_map: dict):
    print("\n--- Test sulle 5 Opere Bloccate (Prompt Sanitization / Riscrittura Neutra) ---")
    if df_generale is None or df_generale.empty or not cols_map["id"]:
        print("Dataset generale non disponibile per estrarre le opere bloccate.")
        return []

    os.makedirs(OUTPUT_DIR_BLOCCATE_GEN, exist_ok=True)
    col_id = cols_map["id"]
    col_tit = rileva_colonna(df_generale, ["titolo", "opera", "nome", "title"], default=cols_map["titolo"])
    col_desc = rileva_colonna(df_generale, ["descrizione", "testo", "prompt", "ekphrasis", "anonim"], default=cols_map["desc"])

    id_norm_series = df_generale[col_id].apply(normalizza_id)
    risultati_bloccate = []

    for oid in ID_OPERE_BLOCCATE:
        target_id = normalizza_id(oid)
        sub = df_generale[id_norm_series == target_id]
        if sub.empty:
            print(f"  [ID {oid}] Non trovato nel dataset generale.")
            risultati_bloccate.append({
                "id_opera": oid,
                "titolo": "",
                "descrizione_originale": "",
                "descrizione_neutra": "",
                "esito_rigenerazione": "ID non trovato nel dataset"
            })
            continue

        row = sub.iloc[0]
        titolo = row[col_tit] if col_tit and pd.notna(row[col_tit]) else f"Opera #{oid}"
        desc_orig = str(row[col_desc]) if col_desc and pd.notna(row[col_desc]) else ""

        print(f"  [ID {oid}] {titolo}: riscrittura neutra in corso...")
        prompt_rewrite = f"""
Riscrivi la seguente descrizione storico-artistica in modo puramente oggettivo, formale e neutro (composizione, colori, luci, posture, abiti, oggetti e ambientazione), eliminando o attenuando espressioni potenzialmente sensibili o drammatiche ma preservando il contenuto iconografico essenziale del dipinto. Restituisci SOLO la descrizione riscritta, senza commenti.

Descrizione originale:
\"\"\"{desc_orig}\"\"\"
"""
        desc_neutra = ""
        try:
            resp_rw = client.models.generate_content(
                model=MODELLO_RISCRITTURA,
                contents=prompt_rewrite,
                config=types.GenerateContentConfig(temperature=0.3)
            )
            desc_neutra = (resp_rw.text or "").strip()
        except Exception as e:
            desc_neutra = f"Errore riscrittura: {e}"

        esito_img = "Non tentata"
        if TENTA_RIGENERAZIONE_BLOCCATE and desc_neutra and not desc_neutra.startswith("Errore"):
            try:
                img_resp = client.models.generate_images(
                    model=MODELLO_IMMAGINI,
                    prompt=desc_neutra,
                    config=types.GenerateImagesConfig(
                        number_of_images=1,
                        output_mime_type="image/png"
                    )
                )
                if img_resp.generated_images:
                    out_img_path = os.path.join(OUTPUT_DIR_BLOCCATE_GEN, f"bloccata_ID_{oid}_neutra.png")
                    img_resp.generated_images[0].image.save(out_img_path)
                    esito_img = f"SUPERATO -> Salvata in {out_img_path}"
                else:
                    esito_img = "BLOCCATA / Nessuna immagine restituita"
            except Exception as e:
                esito_img = f"BLOCCATA / Errore generazione: {e}"

        print(f"    -> Esito: {esito_img}")
        risultati_bloccate.append({
            "id_opera": oid,
            "titolo": titolo,
            "descrizione_originale": desc_orig,
            "descrizione_neutra": desc_neutra,
            "esito_rigenerazione": esito_img
        })
        time.sleep(PAUSA_TRA_CHIAMATE)

    return risultati_bloccate


# ==============================================================================
# 6. MAIN
# ==============================================================================
def main():
    print("=== AVVIO FASE 4B: AUDIT SEMANTICO/ICONOGRAFICO E TEST OPERE BLOCCATE ===")

    if not os.path.exists(FILE_FEDELI) or not os.path.exists(FILE_DIVERGENTI):
        print(f"ERRORE: Assicurati che '{FILE_FEDELI}' e '{FILE_DIVERGENTI}' siano nella cartella corrente.")
        return

    client = ottieni_client_gemini()

    dir_orig = trova_cartella_esistente(DIR_ORIGINALI_CANDIDATE)
    dir_gen = trova_cartella_esistente(DIR_GENERATE_CANDIDATE)

    df_fedeli = pd.read_csv(FILE_FEDELI)
    df_divergenti = pd.read_csv(FILE_DIVERGENTI)

    file_gen = trova_file_generale()
    df_generale = None
    id_gen_col = None
    if file_gen:
        df_generale = pd.read_excel(file_gen) if file_gen.endswith(".xlsx") else pd.read_csv(file_gen)
        id_gen_col = rileva_colonna(df_generale, ["id", "numero", "index"])
        df_fedeli = arricchisci_da_generale(df_fedeli, df_generale, id_gen_col)
        df_divergenti = arricchisci_da_generale(df_divergenti, df_generale, id_gen_col)

    cols_map = {
        "id": id_gen_col or rileva_colonna(df_fedeli, ["id", "numero", "index"]),
        "titolo": rileva_colonna(df_fedeli, ["titolo", "opera", "nome", "title"]),
        "desc": rileva_colonna(df_fedeli, ["descrizione", "testo", "prompt", "ekphrasis", "anonim"])
    }

    # Selezione casi studio per l'audit
    casi_da_analizzare = []
    for idx, (_, row) in enumerate(df_fedeli.head(N_CASI_PER_CATEGORIA).iterrows(), start=1):
        casi_da_analizzare.append(("Fedeli", idx, row))
    for idx, (_, row) in enumerate(df_divergenti.head(N_CASI_PER_CATEGORIA).iterrows(), start=1):
        casi_da_analizzare.append(("Divergenti", idx, row))

    print(f"\nAvvio audit multimodale su {len(casi_da_analizzare)} coppie ({N_CASI_PER_CATEGORIA} Fedeli + {N_CASI_PER_CATEGORIA} Divergenti)...")
    risultati_audit = []

    for i, (cat, rank, row) in enumerate(casi_da_analizzare, start=1):
        df_row = df_fedeli if cat == "Fedeli" else df_divergenti
        col_id_sub = rileva_colonna(df_row, ["id", "numero", "index"]) or cols_map["id"]
        col_tit_sub = rileva_colonna(df_row, ["titolo", "opera", "nome", "title"], default=cols_map["titolo"])
        col_desc_sub = rileva_colonna(df_row, ["descrizione", "testo", "prompt", "ekphrasis", "anonim"], default=cols_map["desc"])

        opera_id = row[col_id_sub]
        titolo = row[col_tit_sub] if col_tit_sub and pd.notna(row[col_tit_sub]) else f"Opera #{opera_id}"
        desc = str(row[col_desc_sub]) if col_desc_sub and pd.notna(row[col_desc_sub]) else ""

        p_orig = trova_immagine(dir_orig, opera_id)
        p_gen = trova_immagine(dir_gen, opera_id)

        print(f"  [{i}/{len(casi_da_analizzare)}] {cat} #{rank} — ID {opera_id} ({titolo})...")
        res = esegui_audit_coppia(client, opera_id, titolo, desc, cat, rank, p_orig, p_gen)
        risultati_audit.append(res)
        time.sleep(PAUSA_TRA_CHIAMATE)

    df_audit = pd.DataFrame(risultati_audit)
    df_audit.to_csv(OUTPUT_CSV_AUDIT, index=False, encoding="utf-8-sig")
    with open(OUTPUT_JSON_AUDIT, "w", encoding="utf-8") as f_json:
        json.dump(risultati_audit, f_json, ensure_ascii=False, indent=2)
    print(f"\n✔ Audit salvato in '{OUTPUT_CSV_AUDIT}' e '{OUTPUT_JSON_AUDIT}'.")

    # Test sulle 5 opere bloccate
    risultati_bloccate = test_opere_bloccate(client, df_generale, cols_map)
    if risultati_bloccate:
        df_bloccate = pd.DataFrame(risultati_bloccate)
        df_bloccate.to_csv(OUTPUT_BLOCCATE_CSV, index=False, encoding="utf-8-sig")
        print(f"✔ Risultati test opere bloccate salvati in '{OUTPUT_BLOCCATE_CSV}'.")

    print("\n=== FASE 4B COMPLETATA! ===")


if __name__ == "__main__":
    main()