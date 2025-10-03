# Microbe-Metabolite Correlation Analysis

This repository provides a single script, `analysis.py`, for exploring associations between microbial abundances and metabolite measurements. It loads paired count/abundance tables, computes pairwise Spearman correlations, and produces tabular summaries, visualizations, and a written report.

## Features
- Loads microbe (`germ.CSV`) and metabolite (`metabo.CSV`) tables that share the same sample columns.
- Harmonizes the sample set and performs a full microbe-metabolite Spearman correlation matrix.
- Applies several significance thresholds to highlight positive and negative associations.
- Exports heatmaps, distribution plots, scatter panels, and other visuals to an `output/` directory.
- Generates a text report that summarizes key findings and saves filtered result tables for each threshold.

## Requirements
- Python 3.8+
- `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`

Install the dependencies with:

```bash
pip install pandas numpy matplotlib seaborn scipy
```

## Usage
1. Place `germ.CSV` and `metabo.CSV` in the same directory as `analysis.py`.
2. Run the script:

```bash
python analysis.py
```

3. Review the generated figures, CSV files, and the text report in the `output/` folder.

## Output Overview
- Comprehensive correlation and p-value matrices (`CSV`).
- Heatmaps visualizing the full matrix and filtered subsets (`PNG`).
- Bar and scatter plots showing top associations (`PNG`).
- A narrative text report with counts, top pairs, and per-microbe statistics (`report.txt`).

## License
Copyright 2025. All rights reserved. For research and educational use only.

