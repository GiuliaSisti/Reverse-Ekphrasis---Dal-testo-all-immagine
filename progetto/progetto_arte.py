import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# 1. Dati completi con Categoria e Sintesi
data = [
    {
        "Nome Opera": "12.jpg",
        "Indice Similarità (CLIP)": 0.9258,
        "Categoria": "Alta Fedeltà",
        "Sintesi Differenze": (
            "Aderenza strutturale ottima, stile e colori rispettati."
        ),
    },
    {
        "Nome Opera": "2.jpg",
        "Indice Similarità (CLIP)": 0.9015,
        "Categoria": "Alta Fedeltà",
        "Sintesi Differenze": (
            "Ottima aderenza strutturale, palette cromatica più accesa e"
            " satura."
        ),
    },
    {
        "Nome Opera": "11.jpg",
        "Indice Similarità (CLIP)": 0.8885,
        "Categoria": "Alta Fedeltà",
        "Sintesi Differenze": (
            "Ottima aderenza, sfondo più cupo/scuro, colori più saturi."
        ),
    },
    {
        "Nome Opera": "3.jpg",
        "Indice Similarità (CLIP)": 0.8847,
        "Categoria": "Alta Fedeltà",
        "Sintesi Differenze": (
            "Ottima aderenza strutturale, scena più chiara, colori desaturati."
        ),
    },
    {
        "Nome Opera": "8.jpg",
        "Indice Similarità (CLIP)": 0.8828,
        "Categoria": "Alta Fedeltà",
        "Sintesi Differenze": "Coerenza estetica e strutturale eccellente.",
    },
    {
        "Nome Opera": "1.jpg",
        "Indice Similarità (CLIP)": 0.8748,
        "Categoria": "Alta Fedeltà",
        "Sintesi Differenze": "Ottima fedeltà estetica e cromatica complessiva.",
    },
    {
        "Nome Opera": "7.jpeg",
        "Indice Similarità (CLIP)": 0.8360,
        "Categoria": "Fedeltà Mod.",
        "Sintesi Differenze": (
            "Lievi scostamenti nel tratto, colori più accesi e saturi."
        ),
    },
    {
        "Nome Opera": "6.jpg",
        "Indice Similarità (CLIP)": 0.8286,
        "Categoria": "Fedeltà Mod.",
        "Sintesi Differenze": (
            "Lievi scostamenti compositivi, palette cromatica più accesa."
        ),
    },
    {
        "Nome Opera": "9.jpeg",
        "Indice Similarità (CLIP)": 0.8265,
        "Categoria": "Fedeltà Mod.",
        "Sintesi Differenze": (
            "Lievi scostamenti compositivi, colori più spenti e desaturati."
        ),
    },
    {
        "Nome Opera": "4.jpg",
        "Indice Similarità (CLIP)": 0.8139,
        "Categoria": "Fedeltà Mod.",
        "Sintesi Differenze": (
            "Lievi scostamenti del tratto, ambientazione più cupa/scura."
        ),
    },
    {
        "Nome Opera": "13.jpeg",
        "Indice Similarità (CLIP)": 0.8052,
        "Categoria": "Fedeltà Mod.",
        "Sintesi Differenze": (
            "Lievi scostamenti compositivi, luminosità e colori bilanciati."
        ),
    },
    {
        "Nome Opera": "5.jpg",
        "Indice Similarità (CLIP)": 0.7848,
        "Categoria": "Fedeltà Mod.",
        "Sintesi Differenze": (
            "Lievi scostamenti del tratto, scena più cupa e colori desaturati."
        ),
    },
    {
        "Nome Opera": "15.jpeg",
        "Indice Similarità (CLIP)": 0.6983,
        "Categoria": "Criticità",
        "Sintesi Differenze": (
            "Falle critiche nell'identità/postura, tratto alterato, colori"
            " accesi."
        ),
    },
    {
        "Nome Opera": "10.jpeg",
        "Indice Similarità (CLIP)": 0.6284,
        "Categoria": "Criticità",
        "Sintesi Differenze": (
            "Stravolgimento dello stile, perdita di profondità, colori"
            " desaturati."
        ),
    },
    {
        "Nome Opera": "14.jpeg",
        "Indice Similarità (CLIP)": 0.5741,
        "Categoria": "Criticità",
        "Sintesi Differenze": (
            "Grave stravolgimento strutturale e stilistico, scena molto più"
            " chiara."
        ),
    },
]

df = pd.DataFrame(data)

# 2. Generazione del Grafico Categorizzato (usando solo Matplotlib)
plt.figure(figsize=(9, 4.2))
plt.rcParams['axes.facecolor'] = '#f8f9fa'
plt.rcParams['grid.color'] = '#e2e8f0'
plt.grid(True, linestyle='--', alpha=0.7)

colors_list = [
    '#5cb85c' if val >= 0.85 else ('#f0ad4e' if val >= 0.75 else '#d9534f')
    for val in df['Indice Similarità (CLIP)']
]
bars = plt.barh(
    df['Nome Opera'],
    df['Indice Similarità (CLIP)'],
    color=colors_list,
    edgecolor='#cbd5e0',
)
plt.xlabel('Indice di Similarità (CLIP)', fontsize=9, fontweight='bold')
plt.ylabel('Nome Opera', fontsize=9, fontweight='bold')
plt.title(
    'Indice di Similarità (CLIP) per Opera',
    fontsize=11,
    fontweight='bold',
    pad=10,
)
plt.xlim(0, 1.05)
plt.gca().invert_yaxis()  # Inverte l'asse per avere il primo in alto

for bar in bars:
  width = bar.get_width()
  plt.text(
      width + 0.01,
      bar.get_y() + bar.get_height() / 2,
      f'{width:.4f}',
      va='center',
      ha='left',
      fontsize=8,
      fontweight='bold',
  )

plt.tight_layout()
chart_path = 'similarity_chart_structured.png'
plt.savefig(chart_path, dpi=300)
plt.close()


# 3. Canvas personalizzato per il piè di pagina ("Page X of Y")
class NumberedCanvas(canvas.Canvas):

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self._saved_page_states = []

  def showPage(self):
    self._saved_page_states.append(dict(self.__dict__))
    self._startPage()

  def save(self):
    num_pages = len(self._saved_page_states)
    for state in self._saved_page_states:
      self.__dict__.update(state)
      self.draw_page_number(num_pages)
      super().showPage()
    super().save()

  def draw_page_number(self, page_count):
    self.saveState()
    self.setFont('Helvetica', 8)
    self.setFillColor(colors.HexColor('#718096'))
    self.drawString(36, 20, 'Report Analisi Linguistica e Visiva (CLIP)')
    self.drawRightString(
        612 - 36, 20, f'Page {self._pageNumber} of {page_count}'
    )
    self.restoreState()


# 4. Configurazione e compilazione del PDF con ReportLab
pdf_filename = 'Report di Analisi Linguistica e Similarita CLIP.pdf'
doc = SimpleDocTemplate(
    pdf_filename,
    pagesize=letter,
    rightMargin=36,
    leftMargin=36,
    topMargin=36,
    bottomMargin=36,
)
story = []

styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    'TitleStyle',
    parent=styles['Heading1'],
    fontSize=16,
    leading=20,
    textColor=colors.HexColor('#1a365d'),
    spaceAfter=4,
)

subtitle_style = ParagraphStyle(
    'SubtitleStyle',
    parent=styles['Normal'],
    fontSize=9,
    leading=13,
    textColor=colors.HexColor('#4a5568'),
    spaceAfter=8,
)

th_style = ParagraphStyle(
    'TH',
    parent=styles['Normal'],
    fontSize=8,
    leading=10,
    textColor=colors.white,
    fontName='Helvetica-Bold',
    alignment=1,
)

td_style = ParagraphStyle(
    'TD',
    parent=styles['Normal'],
    fontSize=7.5,
    leading=10,
    textColor=colors.HexColor('#2d3748'),
)

td_center = ParagraphStyle(
    'TDC',
    parent=styles['Normal'],
    fontSize=7.5,
    leading=10,
    textColor=colors.HexColor('#2d3748'),
    alignment=1,
)

# Intestazione
story.append(
    Paragraph('Report di Analisi Linguistica e Similarità CLIP', title_style)
)
story.append(
    Paragraph(
        'Valutazione quantitativa (Indice CLIP) e qualitativa delle differenze'
        ' visive su un set di 15 opere',
        subtitle_style,
    )
)

# Box di Riepilogo Statistico (Media, Mediana, Massimo, Minimo)
metrics_data = [[
    Paragraph(
        "<b>MEDIA SIMILARITÀ</b><br/><font size=11"
        " color='#1a365d'><b>0.8103</b></font>",
        td_center,
    ),
    Paragraph(
        "<b>MEDIANA</b><br/><font size=11"
        " color='#1a365d'><b>0.8286</b></font>",
        td_center,
    ),
    Paragraph(
        "<b>VALORE MASSIMO</b><br/><font size=11"
        " color='#2b6cb0'><b>0.9258 (12.jpg)</b></font>",
        td_center,
    ),
    Paragraph(
        "<b>VALORE MINIMO</b><br/><font size=11"
        " color='#c53030'><b>0.5741 (14.jpeg)</b></font>",
        td_center,
    ),
]]
t_metrics = Table(metrics_data, colWidths=[135, 135, 135, 135])
t_metrics.setStyle(
    TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f7fafc')),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#cbd5e0')),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ])
)
story.append(t_metrics)
story.append(Spacer(1, 8))

# Inserimento Grafico
story.append(Image(chart_path, width=440, height=205))
story.append(Spacer(1, 8))

# Titolo Tabella
story.append(
    Paragraph(
        '<b>Tabella Completa delle Opere</b>',
        ParagraphStyle(
            'SecTitle',
            parent=styles['Heading2'],
            fontSize=10,
            leading=13,
            textColor=colors.HexColor('#1a365d'),
            spaceAfter=4,
        ),
    )
)

# Tabella Dettagliata
table_content = [[
    Paragraph('NOME OPERA', th_style),
    Paragraph('SIMILARITÀ (CLIP)', th_style),
    Paragraph('CATEGORIA', th_style),
    Paragraph('SINTESI DELLE DIFFERENZE VISIVE', th_style),
]]

for _, row in df.iterrows():
  table_content.append([
      Paragraph(str(row['Nome Opera']), td_center),
      Paragraph(f"{row['Indice Similarità (CLIP)']:.4f}", td_center),
      Paragraph(str(row['Categoria']), td_center),
      Paragraph(str(row['Sintesi Differenze']), td_style),
  ])

t_table = Table(table_content, colWidths=[60, 85, 75, 320])
t_table.setStyle(
    TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1a365d')),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e0')),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#1a365d')),
        ('TOPPADDING', (0, 0), (-1, -1), 3.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3.5),
        ('LEFTPADDING', (0, 0), (-1, -1), 5),
        ('RIGHTPADDING', (0, 0), (-1, -1), 5),
    ])
)

story.append(t_table)

# Compilazione ed esportazione del PDF
doc.build(story, canvasmaker=NumberedCanvas)
print('[OK] PDF generato con successo.')