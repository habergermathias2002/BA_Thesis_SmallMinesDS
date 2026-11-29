# Current research proposal

**A Geospatial Assessment of Artisanal and Small-Scale Gold Mining Exposure and Its Associations with Smallholder Farmers in Ghana**

Source: [Google Docs](https://docs.google.com/document/d/1KpYCgBZReprv78k08cLgBkRuRVMPcb7JqUijOg6U4Fo/edit), synchronised on 29 November 2026 after the author's final two comments.

## Deliverables

- [PROPOSAL.md](PROPOSAL.md): complete text and all table cells.
- [Research_Proposal.pdf](Research_Proposal.pdf): compiled from LaTeX with the supplied university cover.
- [overleaf/thesis.tex](overleaf/thesis.tex): current LaTeX main file.
- [Research_Proposal_Overleaf.zip](Research_Proposal_Overleaf.zip): import package; main file `thesis.tex`, compiler pdfLaTeX.
- [google_doc_snapshot.json](google_doc_snapshot.json): source revision, text, formatting and tables.
- [feedback_2026-11-29.json](feedback_2026-11-29.json): final comments and their implementation.
- [verification.json](verification.json): parity checks, compilation and artifact hashes.

The current PDF contains five main-text pages, two reference pages, one measurement-appendix page and the university cover (nine pages total). At the author's request, the declaration and AI-use documentation are omitted from the proposal PDF and Markdown export. They remain in the full Google Docs snapshot, original class and archived versions for the later thesis. The Google Doc itself was not changed in this removal step. No abstract, printed version label or yellow placeholder was added.

## Rebuild

```sh
python3 build_proposal.py
cd overleaf
pdflatex -interaction=nonstopmode -halt-on-error thesis.tex
pdflatex -interaction=nonstopmode -halt-on-error thesis.tex
```

Tectonic is also supported through the main file's XeTeX compatibility block. The generator reads the frozen Google Docs snapshot and archived cover/template assets. It does not query Drive, read household data or estimate models. Refresh the snapshot before rebuilding after Google Docs edits; manually edited generated files would otherwise be overwritten.

The printed APA bibliography is `references_apa.tex`; `references.bib` contains matching metadata. Older numbered versions are archives. The live Overleaf project was previously compiled successfully with 11 pages. The current repository/package omits the two thesis-only sections; that subsequent removal has not yet been uploaded to the live project.

## Connected files

- [PDF in Drive](https://drive.google.com/file/d/18UFkiN31ftNWjY9gk0-W93Myc5fhtkIs/view)
- [LaTeX package in Drive](https://drive.google.com/file/d/1sfxMYs3VaWlr2C2PUFY-lnPoKuv9o902/view)
- [Existing Overleaf project](https://www.overleaf.com/project/6a6b1872aef573614a552632)
