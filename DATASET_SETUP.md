# Using your shared dataset
1. Open your shared Drive link. Add the relevant folder as a shortcut in My Drive.
2. Open notebooks/training.ipynb in Colab and mount Drive.
3. Run Cell 4. It searches up to three directory levels and prints candidate class roots.
4. If no candidate appears, set SEARCH_ROOT to your shortcut folder and rerun. Images must be inside material class folders.
5. Set DATASET to ONE candidate printed by Cell 4 and rerun. For example only: /content/drive/MyDrive/resizedimgs/240x240. Your actual path may differ.
6. Run Cell 5. Confirm the printed labels are materials, not dimension names. Use only one resolution set, not all resized versions.
7. Run the remaining cells. Both models read the same split. All input dimensions are accepted and resized/transformed for the models.
8. Download trained_assets.zip and merge models and results into this project. Then restart Streamlit.

If your images are not organized by class, the code cannot infer their true labels. Organize them using verified labels or provide an annotation file for an adapted loader. Do not invent labels.
