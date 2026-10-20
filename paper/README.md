# Paper draft

English manuscript for MSCA-Net (Fang Ren): `main.tex` + `references.bib` + `figures/`.

Compile with TeX Live (pdfLaTeX):

```bash
cd paper
latexmk -pdf -interaction=nonstopmode main.tex
```

On Windows, TeX Live is typically at `C:\texlive\2025\bin\windows\`.

## EMBC-format short version

`embc/embc.tex` is a 3-page IEEE-conference version (EMBC 2027 allows 4 pages of content plus a
references page). It shares `figures/` and `references.bib` with the long manuscript.

```bash
cd paper/embc
latexmk -pdf -interaction=nonstopmode embc.tex
```
