# Archived Earlier Experiment Outputs (Colab v1 / scikit-learn 1.8.0)

This folder preserves historical outputs generated during an earlier exploratory Google Colab session (`scikit-learn 1.8.0`) prior to pipeline standardization:

- `results/`: Earlier CSV exports (`maternalrisk_*.csv`, `maternalrisk_research_notes.txt`) produced under earlier `StratifiedGroupKFold` partitions (`[170, 261, 191, 203, 189]` validation counts) and an earlier subset of tuned models.
- `dashboards/`: Earlier static infographic PNGs displaying those earlier metrics (`0.6732` / `0.6799` / `0.8015` / `0.3958`) and single-fold permutation importance.
- `visualizations/`: Earlier `.svg` exports, including plots generated from manually entered confusion counts.

**Current Verified Research Outputs:**
All authoritative, code-generated CSVs and synchronized figures for the final reproducible pipeline (`scikit-learn 1.9.1`, `StratifiedGroupKFold` validation sizes `[203, 203, 203, 202, 203]`) live in:
- `results/`
- `assets/visualizations/`
- `assets/dashboards/`
