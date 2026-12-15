# Final report (LaTeX)

The final report of FactFinder. The style is the same as the proposal (`report/proposal/`).
Limit: about 30 pages, in simple English.

## Who writes what

Each section is one file in `sections/`. Write only in your own files, so we do not get
merge conflicts. In a shared file (`10_discussion.tex`), write only in your own subsections.

| File | Section | Owner |
|---|---|---|
| `00_abstract.tex` | Abstract (write it last) | Hung |
| `system.tex` | Figure 1, the system at a glance (done) | Hung |
| `01_introduction.tex` | 1 Introduction | Hung |
| `02_related_work.tex` | 2 Related Work | Tuan |
| `03_dataset_eda.tex` | 3 Dataset and EDA | Hung |
| `04_lexical.tex` | 4 Lexical Methods | Tuan |
| `05_neural.tex` | 5 Neural Methods | Hung |
| `06_fusion.tex` | 6 Rank Fusion | Hung |
| `07_reranking.tex` | 7 Reranking | Hung |
| `08_rag.tex` | 8 Claim Checking with RAG | Hung |
| `09_results.tex` | 9 Results | Hung |
| `10_discussion.tex` | 10.1 Research questions, 10.4 Limitations | Hung |
| `10_discussion.tex` | 10.2 Error analysis, 10.3 Cost | Tuan |
| `11_demo.tex` | 11 Demo | Tuan |
| `12_conclusion.tex` | 12 Conclusion | Hung |
| `13_teamwork.tex` | 13 Teamwork and Contributions (GitHub link, workflow, contribution table) | Hung |

## How to write

- Each part starts with a red **TODO** box that says what to write and where the facts are.
  Replace the box with your text when the part is done.
- Every number must come from a file in the repo (`results/`, `runs/`, `docs/report-notes.md`).
  Use test numbers for results; dev numbers only for choosing settings.
- Figures go in `report/figures/<topic>/` (for example `report/figures/app/`). Include them
  with `\includegraphics{app/name.png}`: the build already looks in `report/figures/`.
- The tables in `tables/` and the charts in `report/figures/results/` are made by
  `python -m src.common.make_results` (run from the repo root). Never edit them by hand: change
  the result files (for example `results/test/cost.json`) and run the script again.
- Never use a double dash (team rule for the report and the slides): no `--` or `---`, and no
  en or em dash characters. Use a comma, a colon or a new sentence. Write ranges as "1 to 2" and
  empty table cells as "n/a".
- Cite with `\cite{key}`. Add new papers to `references.bib`, with a single hyphen in page
  ranges (`pages = {120-127}`). The style `unsrt-hyphen.bst` keeps it a single hyphen.
- Write a label after every section, figure and table (`\label{fig:...}`), and refer to them
  with `Figure~\ref{fig:...}`, not "the figure below".

## How to build

You need a LaTeX system (MiKTeX on Windows, or TeX Live). In PowerShell, from this folder:

```powershell
.\build.ps1
```

This makes `report.pdf` and `system_standalone.pdf` (Figure 1 alone, for slides).
To hide all TODO boxes, change `\showtodostrue` to `\showtodosfalse` in `report.tex`.

On Overleaf: upload this folder together with `report/figures/` (as `figures/`), and set
`report.tex` as the main file.

Do not commit the build files. `report.pdf` is committed only once, when the report is final.
