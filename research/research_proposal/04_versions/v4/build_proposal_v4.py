"""Build matching Word and Overleaf versions from the reviewed Markdown source.

Run with the Codex workspace Python (python-docx). The original class is preserved.
"""
from pathlib import Path
import json
import re
import zipfile
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SOURCE = HERE.parent / 'PROPOSAL_V4.md'
REFS = json.loads((ROOT / '02_working_materials/SOURCES_V3.json').read_text())
text = SOURCE.read_text()
main, rest = text.split('## References\n', 1)
appendix = rest.split('## Appendix A Variables and measurement\n', 1)[1]
blocks = main.strip().split('\n\n')
appendix_intro = appendix.strip().split('\n\n')[0]
rows = [line.strip('|').split('|') for line in appendix.splitlines() if line.startswith('|')][2:]
rows = [[c.strip() for c in r] for r in rows]

math_tokens = {
    'ηᵢ = α + βEᵢ + γ′Xᵢ + δdᵢ': [('η', 'i'), ' = α + β', ('E', 'i'), ' + γ′', ('X', 'i'), ' + ', ('δ', ('d', 'i'))],
    'Pr(Aᵢ = 1) = Λ(ηᵢ)': ['Pr(', ('A', 'i'), ' = 1) = Λ(', ('η', 'i'), ')'],
    'Pr(Cᵢ ≤ k) = Λ(τₖ − ηᵢ)': ['Pr(', ('C', 'i'), ' ≤ k) = Λ(', ('τ', 'k'), ' − ', ('η', 'i'), ')'],
    'Eᵢ': [('E', 'i')], 'Xᵢ': [('X', 'i')], 'δdᵢ': [('δ', ('d', 'i'))], 'Λ': ['Λ'], 'τₖ': [('τ', 'k')],
}
math_pattern = '(' + '|'.join(re.escape(s) for s in math_tokens) + ')'

def math_node(item):
    if isinstance(item, tuple):
        node = OxmlElement('m:sSub')
        e = OxmlElement('m:e'); e.append(math_node(item[0])); node.append(e)
        sub = OxmlElement('m:sub'); sub.append(math_node(item[1])); node.append(sub)
        return node
    r = OxmlElement('m:r'); t = OxmlElement('m:t'); t.text = item
    t.set(qn('xml:space'), 'preserve'); r.append(t); return r

def add_plain(p, text, bold=False, italic=False):
    chunks = re.split(math_pattern, text)
    for i, chunk in enumerate(chunks):
        if not chunk: continue
        if chunk in math_tokens:
            math = OxmlElement('m:oMath')
            for item in math_tokens[chunk]: math.append(math_node(item))
            if i + 1 < len(chunks) and chunks[i+1].startswith((',', ';')):
                math.append(math_node(chunks[i+1][0])); chunks[i+1] = chunks[i+1][1:]
            p._p.append(math)
        else:
            r = p.add_run(chunk); r.bold = bold; r.italic = italic

def rich(p, s):
    """Minimal bold/italic Markdown and clickable reference URLs."""
    for item in re.split(r'(\*\*.*?\*\*|\*[^*]+\*|https?://\S+)', s):
        if not item:
            continue
        if item.startswith('http'):
            h = OxmlElement('w:hyperlink')
            rid = p.part.relate_to(item, 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink', is_external=True)
            h.set(qn('r:id'), rid)
            r = OxmlElement('w:r'); pr = OxmlElement('w:rPr')
            color = OxmlElement('w:color'); color.set(qn('w:val'), '000000'); pr.append(color)
            r.append(pr); t = OxmlElement('w:t'); t.text = item; r.append(t); h.append(r); p._p.append(h)
        else:
            bold = item.startswith('**'); italic = item.startswith('*') and not bold
            add_plain(p, item[2:-2] if bold else item[1:-1] if italic else item, bold, italic)

doc = Document()
sec = doc.sections[0]
sec.page_width = Cm(21); sec.page_height = Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.5)
sec.top_margin = sec.bottom_margin = Cm(2.0)
normal = doc.styles['Normal']
normal.font.name = 'Times New Roman'; normal.font.size = Pt(12)
normal.paragraph_format.line_spacing = 1.3
normal.paragraph_format.space_after = Pt(7)
normal.paragraph_format.widow_control = True
for st in doc.styles:
    # Remove the default Word template's title rule and theme font overrides.
    for border in list(st.element.iter(qn('w:pBdr'))):
        border.getparent().remove(border)
    for fonts in st.element.iter(qn('w:rFonts')):
        for attr in list(fonts.attrib):
            if 'Theme' in attr: del fonts.attrib[attr]
for name, size in [('Title', 20), ('Heading 1', 13)]:
    st = doc.styles[name]; st.font.name = 'Times New Roman'; st.font.size = Pt(size)
    st.font.bold = True; st.font.color.rgb = RGBColor(0, 0, 0)
    st.paragraph_format.space_before = Pt(12 if name != 'Title' else 0)
    st.paragraph_format.space_after = Pt(7)
    st.paragraph_format.keep_with_next = True
    fonts = st.element.get_or_add_rPr().get_or_add_rFonts()
    for a in ('ascii', 'hAnsi', 'eastAsia', 'cs'): fonts.set(qn('w:'+a), 'Times New Roman')
doc.core_properties.author = 'Mathias Haberger'
doc.core_properties.title = blocks[0][2:]
doc.core_properties.subject = 'Research proposal'
for block in blocks:
    if block.startswith('# '):
        doc.add_paragraph(block[2:], 'Title')
    elif block.startswith('## '):
        doc.add_paragraph(block[3:], 'Heading 1')
    else:
        p = doc.add_paragraph(); rich(p, block)
        if block.startswith('Research proposal'):
            p.paragraph_format.space_after = Pt(12)
            for r in p.runs: r.font.size = Pt(10)
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            if 'ηᵢ' in block:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT

p = doc.add_paragraph('References', 'Heading 1'); p.paragraph_format.page_break_before = True
for ref in REFS:
    p = doc.add_paragraph(); rich(p, ref['apa_reference'])
    p.paragraph_format.left_indent = Cm(1.27); p.paragraph_format.first_line_indent = Cm(-1.27)
    p.paragraph_format.line_spacing = 1.0; p.paragraph_format.space_after = Pt(9)
    p.paragraph_format.keep_together = True

p = doc.add_paragraph('Appendix A Variables and measurement', 'Heading 1')
p.paragraph_format.page_break_before = True
doc.add_paragraph(appendix_intro)
table = doc.add_table(rows=1, cols=2)
table.autofit = False
table.columns[0].width = Cm(4.2); table.columns[1].width = Cm(11.8)
for c, val in zip(table.rows[0].cells, ['Variable', 'Wording and analytical treatment']):
    c.text = val
    pr = c._tc.get_or_add_tcPr(); shade = OxmlElement('w:shd'); shade.set(qn('w:fill'), 'E7E6E6'); pr.append(shade)
    for r in c.paragraphs[0].runs: r.bold = True
repeat = OxmlElement('w:tblHeader'); table.rows[0]._tr.get_or_add_trPr().append(repeat)
for values in rows:
    cells = table.add_row().cells
    for i, val in enumerate(values):
        cells[i].text = val
        if i == 1 and 'CHECK' in val:
            for r in cells[i].paragraphs[0].runs: r.font.highlight_color = WD_COLOR_INDEX.YELLOW
for row in table.rows:
    no_split = OxmlElement('w:cantSplit'); row._tr.get_or_add_trPr().append(no_split)
    for i, cell in enumerate(row.cells):
        cell.width = Cm(4.2 if i == 0 else 11.8)
        pr = cell._tc.get_or_add_tcPr()
        borders = OxmlElement('w:tcBorders')
        for side in ('top', 'left', 'bottom', 'right'):
            b = OxmlElement('w:'+side); b.set(qn('w:val'), 'single'); b.set(qn('w:sz'), '4'); b.set(qn('w:color'), 'D9D9D9'); borders.append(b)
        pr.append(borders)
        margins = OxmlElement('w:tcMar')
        for side in ('top', 'left', 'bottom', 'right'):
            m = OxmlElement('w:'+side); m.set(qn('w:w'), '100'); m.set(qn('w:type'), 'dxa'); margins.append(m)
        pr.append(margins)
        for p in cell.paragraphs:
            p.paragraph_format.line_spacing = 1.1; p.paragraph_format.space_after = Pt(3)
            for r in p.runs: r.font.size = Pt(10.5)
footer = sec.footer.paragraphs[0]; footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
field = OxmlElement('w:fldSimple'); field.set(qn('w:instr'), 'PAGE'); footer._p.append(field)
doc.save(HERE / 'PROPOSAL_V4.docx')

# LaTeX: retain the supplied class, logo, typography and margins. A compact
# proposal uses the original cover, abstract and closing declaration.
# Class file and university logo remain byte-identical.
equations = {
    'ηᵢ = α + βEᵢ + γ′Xᵢ + δdᵢ': r'\(\eta_i = \alpha + \beta E_i + \gamma^{\prime}X_i + \delta_{d_i}\)',
    'Pr(Aᵢ = 1) = Λ(ηᵢ)': r'\(\Pr(A_i=1)=\Lambda(\eta_i)\)',
    'Pr(Cᵢ ≤ k) = Λ(τₖ − ηᵢ)': r'\(\Pr(C_i\leq k)=\Lambda(\tau_k-\eta_i)\)',
    'Eᵢ': r'\(E_i\)', 'Xᵢ': r'\(X_i\)', 'δdᵢ': r'\(\delta_{d_i}\)',
    'Λ': r'\(\Lambda\)', 'τₖ': r'\(\tau_k\)',
}

def tex(s):
    saved = []
    def save(v):
        idx = len(saved); saved.append(v); return f'ZZTOKEN{idx}ZZ'
    for a, b in equations.items(): s = s.replace(a, save(b))
    s = re.sub(r'https?://\S+', lambda m:save(r'\url{'+m.group(0)+'}'), s)
    for a, b in {'–':'--', '—':'---', '“':'``', '”':"''", '’':"'", 'ó':r"\'{o}", 'í':r"\'{i}", 'ä':r'\"{a}', 'Þ':r'\TH{}', 'é':r"\'{e}"}.items():
        s = s.replace(a, save(b))
    s = s.replace('\\', r'\textbackslash{}').replace('&', r'\&').replace('%', r'\%').replace('_', r'\_').replace('#', r'\#')
    s = s.replace('×', r'\(\times\)').replace('≤', r'\(\leq\)').replace('…', r'\ldots{}')
    s = re.sub(r'\*\*(.*?)\*\*', r'\\textbf{\1}', s)
    s = re.sub(r'\*([^*]+)\*', r'\\textit{\1}', s)
    for i, v in enumerate(saved): s = s.replace(f'ZZTOKEN{i}ZZ', v)
    return s

preamble = r'''% Main file: thesis.tex. Default Overleaf compiler: pdfLaTeX.
% The supplied thesisclass.cls is unchanged. Compatibility for local XeTeX QA:
\RequirePackage{iftex}
\ifXeTeX
  \RequirePackage[xetex]{graphicx}
  \makeatletter\@namedef{opt@graphicx.sty}{xetex,pdftex}\makeatother
\fi
\documentclass{thesisclass}
\usepackage{mathptmx,pifont}
\usepackage{amsmath,amssymb,tabularx,longtable,array,colortbl,xurl}
\urlstyle{same}
\setkomafont{disposition}{\bfseries}
\hypersetup{hidelinks}
\renewcommand{\thesection}{\arabic{section}}
\setlength{\emergencystretch}{2em}
\title{A Geospatial Assessment of Artisanal and Small-Scale Gold Mining Exposure and Its Associations with Smallholder Farmers in Ghana}
\author{Mathias Haberger}
\reviewer{Dr. Terese Venus}
\advisor{Franziska Jäckel}
\institute{Bioeconomy Economics Research Group}
\date{29.11.2026}
% The original class only names degree theses; identify this document as a proposal.
\makeatletter\renewcommand{\@type}{Research proposal}\makeatother
\matricle{\strut} % Not supplied; do not use the template's example number.
\begin{document}
\hypersetup{pageanchor=false}
\begingroup\let\Huge\LARGE
\maketitle
\endgroup
\pagenumbering{roman}
\hypersetup{pageanchor=true}
\begin{abstract}
Gold mining can damage agricultural land while providing income that helps households maintain farming. This proposal examines how mapped mining exposure correlates with cashew-income dependence, past participation in sustainable farming projects and environmental concern among surveyed growers in Ghana's Bono and Bono East regions. It links 411 survey records to mining-area and distance measures derived from satellite imagery. A substantial part of the work is the construction of the mining map: manual labelling in QGIS supplies local examples for adapting a pretrained Earth-observation model to the study area. The literature motivates negative associations with cashew-income dependence and past project participation, while also identifying competing livelihood and financing channels. Environmental concern remains exploratory. The analysis builds on the repository's existing regression specifications and plans sensitivity checks for outcome coding, spatial measurement and inference with few communities. Interview coordinates generally locate villages rather than farms, and the cross-sectional design supports correlational interpretation. A later extension is planned for a separate dataset and an additional region.
\end{abstract}
\clearpage
\pagenumbering{arabic}

'''
out = [preamble]
for block in blocks[2:]:
    if block.startswith('## '):
        heading = re.sub(r'^\d+ ', '', block[3:])
        out.append(r'\section{'+heading+'}')
    elif '**H' in block:
        out.append(r'\begin{samepage}'+tex(block)+r'\par\end{samepage}')
    else: out.append(tex(block))
out.append(r'\clearpage\section*{References}\input{references_apa.tex}')
out.append(r'\clearpage\section*{Appendix A Variables and measurement}')
out.append(tex(appendix_intro))
out.append(r"""\begingroup\small\setstretch{1.05}
\renewcommand{\arraystretch}{1.25}\setlength{\tabcolsep}{6pt}
\arrayrulecolor{gray!40}
\begin{longtable}{|>{\raggedright\arraybackslash}p{3.1cm}|>{\raggedright\arraybackslash}p{10.9cm}|}
\hline\rowcolor{gray!15}\textbf{Variable} & \textbf{Wording and analytical treatment}\\\hline\endfirsthead
\hline\rowcolor{gray!15}\textbf{Variable} & \textbf{Wording and analytical treatment}\\\hline\endhead
""")
for left, right in rows:
    shade = r'\cellcolor{yellow!55}' if 'CHECK' in right else ''
    out.append(tex(left)+r' & '+shade+tex(right)+r'\\\hline')
out.append(r'\end{longtable}\endgroup')
out.append(r"""\clearpage
% Original declaration retained as an unsigned form; neither option is selected.
\hypersetup{pageanchor=false}
\printdeclaration
\selectlanguage{ngerman}
\section*{Dokumentation der KI-Nutzung}
\noindent Die folgende Übersicht dokumentiert die Unterstützung bei der Erstellung dieses Research Proposals. Die Erklärung auf der vorangehenden Seite ist nicht unterschrieben; die abschließende Prüfung und Bestätigung liegt beim Autor.
\begingroup\small\setstretch{1.1}
\begin{longtable}{|>{\raggedright\arraybackslash}p{2.2cm}|>{\raggedright\arraybackslash}p{2.1cm}|>{\raggedright\arraybackslash}p{4.6cm}|>{\raggedright\arraybackslash}p{4.2cm}|}
\hline\textbf{Bereich} & \textbf{Werkzeug} & \textbf{Aufgaben} & \textbf{Umgang mit dem Output}\\\hline\endfirsthead
\hline\textbf{Bereich} & \textbf{Werkzeug} & \textbf{Aufgaben} & \textbf{Umgang mit dem Output}\\\hline\endhead
Literatur und Hypothesen & OpenAI Codex; Modellversion nicht durchgängig dokumentiert & Literaturhinweise, Zusammenfassungen und Unterstützung bei der Herleitung sowie Einordnung konkurrierender Mechanismen. & Überarbeitung anhand der Projektunterlagen, Quellen und Rückmeldungen; keine neuen Regressionsergebnisse für das Proposal erzeugt.\\\hline
Text und Methodik & OpenAI Codex & Entwürfe, sprachliche Überarbeitung, Kürzung und Abgleich der Methodenbeschreibung mit Repository und bereitgestellten Daten. & Mehrfach anhand der Hinweise des Autors und der Betreuung korrigiert; kausale Aussagen auf korrelative Interpretation begrenzt.\\\hline
Formatierung & OpenAI Codex & Erstellung von Word- und LaTeX-Dateien, Übernahme der Vorlage und Prüfung der Darstellung. & Quelldateien lokal gespeichert, PDF geprüft und in Overleaf übertragen.\\\hline
\end{longtable}\endgroup
\end{document}""")
(HERE / 'overleaf/thesis.tex').write_text('\n\n'.join(out))
refout = [r'\begingroup\setstretch{1.05}\setlength{\parskip}{9pt}\raggedright']
for ref in REFS:
    refout.append(r'\begin{samepage}\noindent\hangindent=1.27cm\hangafter=1 '+tex(ref['apa_reference'])+r'\par\end{samepage}')
refout.append(r'\endgroup')
(HERE / 'overleaf/references_apa.tex').write_text('\n\n'.join(refout))

print('Created DOCX and LaTeX from identical main text and 15 references.')
