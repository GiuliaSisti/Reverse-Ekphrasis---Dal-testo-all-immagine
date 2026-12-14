import csv
import html
import os

# ==============================================================================
# 1. DATI DINAMICI DEL PROGETTO (tratti dalle 20 fasi della pipeline)
# ==============================================================================

TITOLO_PROGETTO = "Analisi Computazionale e Multimodale della Pittura: Pipeline in 20 Fasi"

INTRODUZIONE = (
    "Questo report sintetizza i risultati della ricerca sperimentale dedicata alla "
    "capacità dei modelli multimodali (CLIP e Vision LLM) di interpretare opere d'arte "
    "a partire da schede enciclopediche anonimizzate (prive di titolo e autore). "
    "Il percorso si articola in 20 script sequenziali: una prima fase pilota su 15 dipinti "
    "e un'estensione su 100 opere acquisite tramite API di Wikipedia, combinando analisi "
    "lessicale (TF-IDF), metriche ottiche sui pixel (RGB, luminanza, filtro di Sobel) e "
    "valutazione critica delle allucinazioni visive e dei filtri di sicurezza."
)

# Riepilogo quantitativo delle opere e delle metriche della pipeline
TABELLA_NUMERI = [
    ("Campione pilota iniziale (Fasi 1–2, 6–8)", "15 opere", "Test locale su corpus personale: profilazione RGB, luminanza e similarità CLIP."),
    ("Corpus esteso via API Wikipedia (Fasi 3–5)", "100 opere", "Copertura completa 100/100 dopo recupero voci mancanti e disambiguazioni."),
    ("Struttura analitica delle schede (Fase 3, 10)", "4 campi fissi", "Soggetto/Iconografia, Stile/Tecnica, Contesto Storico, Composizione/Colore."),
    ("Aree tematiche storico-artistiche (Fase 11)", "7 aree semantiche", "Mappatura lessicale (luce/colore, tecnica, spazio, iconografia, gesti, mito, emozioni)."),
    ("Opere analizzate al buio dal Vision LLM (Fase 13)", "95 opere (95%)", "Descrizioni generate dalla sola immagine senza metadati e confrontate con Wikipedia."),
    ("Opere bloccate dai filtri safety (Fase 14)", "5 opere (5%)", "Capolavori con nudità artistica bloccati automaticamente dai guardrail API."),
    ("Tassonomia finale delle criticità (Fasi 18, 20)", "7 categorie", "Classificazione sistematica di errori iconografici, normalizzazioni e allucinazioni."),
]

# Elenco dei grafici generati dagli script (nome_file, didascalia)
# Inserisci i nomi esatti dei file .png salvati nella stessa cartella dello script
GRAFICI_PIPELINE = [
    (
        "fase2_lunghezza_voci.png",
        "Fase 2 (pipeline_15_opere.py) – Lunghezza delle voci Wikipedia sul campione pilota di 15 opere: evidenzia la forte asimmetria tra capolavori celebri e opere minori."
    ),
    (
        "fase2_profilo_rgb.png",
        "Fase 2 (pipeline_15_opere.py) – Profilo cromatico medio RGB e luminanza percepita dei 15 dipinti, a conferma della varietà tra tenebrismo e pittura luminosa."
    ),
    (
        "fase6_clip_heatmap.png",
        "Fase 6 (clip_multimodale_15.py) – Heatmap della similarità coseno CLIP (15 opere × 4 campi): forte allineamento su Soggetto e Colore, calo netto sul Contesto Storico."
    ),
    (
        "fase8_correlazioni_15.png",
        "Fase 8 (correlazioni_15_opere.py) – Matrice di correlazione e scatter plot pilota: assenza di bias tra luminosità/saturazione fisica e punteggio CLIP."
    ),
    (
        "fase10_tfidf_top_termini.png",
        "Fase 10 (fase1_tfidf_analisi.py) – Top termini TF-IDF per ciascuno dei 4 campi sulle 100 opere e matrice di bassa sovrapposizione lessicale."
    ),
    (
        "fase11_heatmap_campi_semantici.png",
        "Fase 11 (fase2_campi_semantici.py) – Heatmap 4 campi × 7 aree semantiche: verifica la coerenza concettuale delle schede storico-artistiche."
    ),
    (
        "fase12_metriche_visive_100.png",
        "Fase 12 (fase3_metriche_visive.py) – Distribuzione dei canali RGB, luminanza media e indice dei contorni (filtro di Sobel) su tutte le 100 immagini."
    ),
    (
        "fase13_boxplot_fedelta.png",
        "Fase 13 (fase4_analisi_multimodale.py) – Boxplot della fedeltà semantica nella lettura 'cieca' Vision LLM (95 opere): alta resa formale, criticità su iconografia e contesto."
    ),
    (
        "fase15_correlazioni_95.png",
        "Fase 15 (fase5_correlazioni.py) – Incrocio tra metriche fisiche dei pixel (luminanza, Sobel) e fedeltà semantica sulle 95 opere: gli errori non dipendono dalla qualità visiva."
    ),
    (
        "fase17_integrazione_campi.png",
        "Fase 17 (fase5_integrazione.py) – Confronto tra similarità lessicale TF-IDF e aderenza semantica Vision LLM nei 4 campi analitici."
    ),
    (
        "fase19_riepilogo_globale.png",
        "Fase 19 (fase7_riepilogo_finale.py) – Pannello statistico riassuntivo delle distribuzioni globali e della ripartizione del corpus (95 elaborate vs 5 bloccate)."
    ),
    (
        "fase20_statistica_falle.png",
        "Fase 20 (fase7b_statistica_falle.py) – Incidenza percentuale delle 7 categorie di errore e allucinazione rilevate sull'intero corpus."
    ),
]


# ==============================================================================
# 2. FUNZIONI DI SUPPORTO PER LA GENERAZIONE HTML
# ==============================================================================

def carica_opere_da_csv(percorso_csv="opere_estratte.csv", limite=10):
    """
    Se nella cartella è presente il CSV prodotto dalla Fase 1 (parser_pdf_offline.py),
    estrae un campione di opere reali da mostrare in una sotto-tabella dedicata.
    """
    if not os.path.exists(percorso_csv):
        return []
    opere = []
    with open(percorso_csv, mode="r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for i, riga in enumerate(reader):
            if i >= limite:
                break
            opere.append(riga)
    return opere


def costruisci_righe_numeri(dati):
    righe_html = []
    for indicatore, valore, descrizione in dati:
        righe_html.append(
            f"        <tr>\n"
            f"          <td><strong>{html.escape(indicatore)}</strong></td>\n"
            f"          <td>{html.escape(valore)}</td>\n"
            f"          <td>{html.escape(descrizione)}</td>\n"
            f"        </tr>"
        )
    return "\n".join(righe_html)


def costruisci_sezione_opere_csv(opere):
    if not opere:
        return ""
    colonne = list(opere[0].keys())[:4]  # Prime 4 colonne principali (es. Titolo, Autore, Anno, Tecnica)
    intestazioni = "".join(f"<th>{html.escape(c.capitalize())}</th>" for c in colonne)
    righe = []
    for op in opere:
        celle = "".join(f"<td>{html.escape(str(op.get(c, '')))}</td>" for c in colonne)
        righe.append(f"        <tr>{celle}</tr>")
    righe_str = "\n".join(righe)
    return f"""
    <h3>Estratto dal Database delle Opere (Fase 1 – prime {len(opere)} voci)</h3>
    <table>
      <thead>
        <tr>{intestazioni}</tr>
      </thead>
      <tbody>
{righe_str}
      </tbody>
    </table>
"""


def costruisci_galleria_grafici(lista_grafici):
    blocchi = []
    for nome_file, didascalia in lista_grafici:
        percorso_sicuro = html.escape(nome_file)
        didascalia_sicura = html.escape(didascalia)
        blocchi.append(
            f"    <figure>\n"
            f"      <img src=\"{percorso_sicuro}\" alt=\"{didascalia_sicura}\">\n"
            f"      <figcaption>{didascalia_sicura}</figcaption>\n"
            f"    </figure>"
        )
    return "\n".join(blocchi)


# ==============================================================================
# 3. ASSEMBLAGGIO DEL DOCUMENTO HTML CON F-STRING E SCRITTURA SU DISCO
# ==============================================================================

def genera_report_html(file_output="report.html"):
    righe_tabella_numeri = costruisci_righe_numeri(TABELLA_NUMERI)
    opere_csv = carica_opere_da_csv("opere_estratte.csv", limite=10)
    blocco_opere_csv = costruisci_sezione_opere_csv(opere_csv)
    galleria_grafici = costruisci_galleria_grafici(GRAFICI_PIPELINE)

    pagina_html = f"""<!DOCTYPE html>
<html lang="it">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{html.escape(TITOLO_PROGETTO)}</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      line-height: 1.6;
      color: #222222;
      max-width: 800px;
      margin: 0 auto;
      padding: 24px 16px;
      background-color: #ffffff;
    }}
    h1 {{
      font-size: 1.8rem;
      margin-bottom: 0.5rem;
      border-bottom: 2px solid #222222;
      padding-bottom: 0.4rem;
    }}
    h2 {{
      font-size: 1.35rem;
      margin-top: 2rem;
      margin-bottom: 0.8rem;
      color: #111111;
    }}
    h3 {{
      font-size: 1.1rem;
      margin-top: 1.5rem;
      margin-bottom: 0.5rem;
    }}
    p.intro {{
      font-size: 1.05rem;
      color: #333333;
      margin-bottom: 1.5rem;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-bottom: 1.5rem;
      font-size: 0.95rem;
    }}
    th, td {{
      border: 1px solid #cccccc;
      padding: 8px 10px;
      text-align: left;
      vertical-align: top;
    }}
    th {{
      background-color: #f4f4f4;
      font-weight: bold;
    }}
    figure {{
      margin: 0 0 2rem 0;
      padding: 10px;
      border: 1px solid #e0e0e0;
      background-color: #fafafa;
    }}
    img {{
      width: 100%;
      height: auto;
      display: block;
    }}
    figcaption {{
      margin-top: 8px;
      font-size: 0.9rem;
      color: #444444;
    }}
  </style>
</head>
<body>

  <header>
    <h1>{html.escape(TITOLO_PROGETTO)}</h1>
    <p class="intro">{html.escape(INTRODUZIONE)}</p>
  </header>

  <main>
    <section id="numeri">
      <h2>Numeri</h2>
      <table>
        <thead>
          <tr>
            <th>Fase / Dimensione</th>
            <th>Valore</th>
            <th>Dettaglio metodologico</th>
          </tr>
        </thead>
        <tbody>
{righe_tabella_numeri}
        </tbody>
      </table>
{blocco_opere_csv}
    </section>

    <section id="grafici">
      <h2>Grafici</h2>
{galleria_grafici}
    </section>
  </main>

</body>
</html>
"""

    with open(file_output, mode="w", encoding="utf-8") as f:
        f.write(pagina_html)

    print(f"File '{file_output}' generato correttamente ({os.path.abspath(file_output)}).")


if __name__ == "__main__":
    genera_report_html("report.html")