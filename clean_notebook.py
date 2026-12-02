import json

p = "oct_vit_llama_classification.ipynb"
nb = json.load(open(p, encoding="utf-8"))

# Métadonnées des widgets (inutiles hors Colab)
nb.get("metadata", {}).pop("widgets", None)

removed = 0
for cell in nb["cells"]:
    if cell.get("cell_type") != "code":
        continue
    kept = []
    for out in cell.get("outputs", []):
        data = out.get("data", {})
        # Barres de progression (widgets) et warnings (stderr)
        if "application/vnd.jupyter.widget-view+json" in data or out.get("name") == "stderr":
            removed += 1
            continue
        kept.append(out)
    cell["outputs"] = kept

json.dump(nb, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"✅ {removed} sorties inutiles supprimées")