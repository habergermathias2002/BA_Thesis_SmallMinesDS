#!/usr/bin/env python3
"""Render the verified Google Docs snapshot to Markdown and the supplied LaTeX template.

Run this script, then compile overleaf/thesis.tex with pdfLaTeX or Tectonic.
The snapshot is the text source; older numbered versions remain archival.
"""
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / '04_versions/v4/overleaf'
OUT = ROOT / 'overleaf'
DATA = json.loads((ROOT / 'google_doc_snapshot.json').read_text())
BLOCKS = DATA['blocks']
# The proposal stops after the measurement appendix. The full source snapshot
# retains the declaration and AI-use record for the later thesis.
BLOCKS = BLOCKS[:next(i for i, b in enumerate(BLOCKS)
                     if b.get('text') == 'Eidesstattliche Erklärung')]
OUT.mkdir(exist_ok=True)
for asset in ['thesisclass.cls', 'logos/UniPassau_logo.pdf', 'references.bib']:
    dest = OUT / asset
    dest.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(SOURCE / asset, dest)

MATH = {'Yᵢ': r'\(Y_i\)', 'Eᵢ': r'\(E_i\)', 'Xᵢ': r'\(X_i\)',
        'δd(i)': r'\(\delta_{d(i)}\)', 'β': r'\(\beta\)'}
SPECIAL = {'&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#',
           '_': r'\_\allowbreak{}', '{': r'\{', '}': r'\}',
           '\\': r'\textbackslash{}', '~': r'\textasciitilde{}',
           '^': r'\textasciicircum{}', '–': '--', '—': '---',
           '’': "'", '‘': '`', '“': '``', '”': "''", '…': r'\ldots{}',
           '×': r'\(\times\)', 'Þ': r'\TH{}'}

def tex(text):
    # Tokenise math and URLs before escaping prose, so literal underscores remain safe.
    parts = re.split(r'(https?://\S+|Yᵢ|Eᵢ|Xᵢ|δd\(i\)|β)', text)
    rendered = []
    for part in parts:
        if part in MATH:
            rendered.append(MATH[part])
        elif part.startswith(('https://', 'http://')):
            rendered.append(r'\url{' + part + '}')
        else:
            rendered.append(''.join(SPECIAL.get(c, c) for c in part))
    return ''.join(rendered)

def formatted(block):
    pieces = []
    for run in block.get('runs', [{'text': block['text']}]):
        s = tex(run['text'].rstrip('\n'))
        if run.get('italic'):
            s = r'\textit{' + s + '}'
        if run.get('bold'):
            s = r'\textbf{' + s + '}'
        pieces.append(s)
    return ''.join(pieces)

def table(rows, widths):
    spec = '|' + '|'.join(r'>{\raggedright\arraybackslash}p{' + w + 'cm}' for w in widths) + '|'
    header = r'\hline\rowcolor{gray!15}' + ' & '.join(r'\textbf{' + tex(c) + '}' for c in rows[0]) + r'\\\hline'
    lines = [r'\begingroup\small\setstretch{1.05}',
             r'\renewcommand{\arraystretch}{1.2}\setlength{\tabcolsep}{6pt}',
             r'\arrayrulecolor{gray!40}', r'\begin{longtable}{' + spec + '}',
             header + r'\endfirsthead', header + r'\endhead']
    lines += [' & '.join(tex(c) for c in row) + r'\\\hline' for row in rows[1:]]
    return '\n'.join(lines + [r'\end{longtable}\endgroup'])

# Markdown contains the proposal, including all measurement-table cells.
md = []
for block in BLOCKS:
    if block['kind'] == 'table':
        rows = block['rows']
        md.append('| ' + ' | '.join(rows[0]) + ' |')
        md.append('| ' + ' | '.join('---' for _ in rows[0]) + ' |')
        md.extend('| ' + ' | '.join(c.replace('|', '\\|').replace('\n', '<br>') for c in row) + ' |' for row in rows[1:])
        md.append('')
    elif block['text']:
        prefix = '# ' if block['kind'] == 'TITLE' else '## ' if block['kind'] == 'HEADING_1' else ''
        md.extend([prefix + block['text'], ''])
(ROOT / 'PROPOSAL.md').write_text('\n'.join(md))

# Keep the author's university cover. Do not modify the class.
old = (SOURCE / 'thesis.tex').read_text()
preamble = old[:old.index(r'\section{Introduction}')]
preamble = preamble.replace(r'\documentclass{thesisclass}', r'\ifXeTeX\RequirePackage{newunicodechar}\newunicodechar{ß}{\ss{}}\fi' + '\n' + r'\documentclass{thesisclass}')
preamble = preamble.replace(r'\begin{document}', r'\widowpenalty=10000\clubpenalty=10000\displaywidowpenalty=10000' + '\n' + r'\raggedbottom' + '\n' + r'\begin{document}')
out = [preamble.rstrip(), '']
refs = []
section = None
for block in BLOCKS:
    kind = block['kind']
    if kind == 'HEADING_1':
        title = block['text']
        if re.match(r'^[1-4]\. ', title):
            section = 'main'
            out.append(r'\section{' + tex(title[3:]) + '}')
        elif title == 'References':
            section = 'references'
            out.append(r'\clearpage\section*{References}\input{references_apa.tex}')
        elif title.startswith('Appendix A.'):
            section = 'appendix'
            out.append(r'\clearpage\section*{' + tex(title) + '}')
        elif title == 'Eidesstattliche Erklärung':
            section = 'declaration'
            out.append(r'\clearpage\hypersetup{pageanchor=false}\printdeclaration')
        elif title == 'Dokumentation der KI-Nutzung':
            section = 'ai'
            out.append(r'\selectlanguage{ngerman}\section*{' + tex(title) + '}')
        continue
    if section is None or section == 'declaration':
        continue
    if kind == 'table':
        out.append(table(block['rows'], ['3.1', '10.9'] if section == 'appendix' else ['2.2', '2.1', '4.6', '4.2']))
        continue
    if not block.get('text'):
        continue
    if section == 'references':
        refs.append(r'\begin{samepage}\noindent\hangindent=1.27cm\hangafter=1 ' + formatted(block) + r'\par\end{samepage}')
    elif block['text'].startswith('Yᵢ ='):
        out.append(r'\[Y_i = \alpha + \beta E_i + X_i^{\prime}\gamma + \delta_{d(i)} + \varepsilon_i.\]')
    else:
        out.append(formatted(block))
out.append(r'\end{document}')
(OUT / 'thesis.tex').write_text('\n\n'.join(out) + '\n')
(OUT / 'references_apa.tex').write_text(r'\begingroup\setstretch{1.05}\setlength{\parskip}{9pt}\raggedright' + '\n\n' + '\n\n'.join(refs) + '\n\n' + r'\endgroup' + '\n')
assert len(refs) == 15, len(refs)
print(f'Rendered {len(refs)} references and {sum(b["kind"] == "table" for b in BLOCKS)} tables from {DATA["url"]}')
