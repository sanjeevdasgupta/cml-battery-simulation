# Paper and Supplementary Material

The paper (`dasgupta-final-project.qmd`) and its Supplementary Material
(`dasgupta-final-project-supplementary.qmd`) are written in Quarto and
rendered to `dasgupta-final-project.pdf` and
`dasgupta-final-project-supplementary.pdf`. The references are in
`references.bib` and the APA citation style in `apa.csl`.

## What they read

Both documents read the result files in `../results/` and compute every
number they quote from them, so they change only when the results do.
`RUN` in the setup chunk of the paper names the configuration the
results were run with (`base`).

- **Figures** come from `results/figures/paper/`, drawn without
  headlines and footnotes because the captions carry them (see
  [`scripts/`](../scripts/README.md#figures)).
- **The paper's Table A1** comes from `results/base_realism.csv` (see
  `scripts/check_realism.py`).
- **The Supplementary Material** holds the full performance results by
  outcome and scenario (Tables S1 to S7), the group effects and fleet
  scaling in S0 and S6 (Tables S8 and S9), the comparison of the
  estimators' settings (Table S10) and three further figures. Its
  tables are typeset by `batsim/reporting/tables.py` when it is
  rendered.

## Rendering

Rendering needs Quarto (<https://quarto.org>) with a LaTeX installation
(`quarto install tinytex`) and the `paper` dependency group. From the
root of the repository:

```bash
uv sync --group paper
uv run --group paper quarto render paper/dasgupta-final-project.qmd
uv run --group paper quarto render paper/dasgupta-final-project-supplementary.qmd
```

Each command replaces the PDF of the same name. To redraw the figures
and tables from the results and render both documents in one step, run
`uv run --group paper python scripts/run_all.py --stages outputs`.
