# 🩺 OCT Retina Classification — ViT-Base + Llama 3.2

Classification d'images de **tomographie par cohérence optique (OCT)** de la rétine avec un **Vision Transformer (ViT-Base)**, suivie de la génération d'un **rapport médical en langage naturel** par **Llama 3.2**, le tout accessible via une application **Streamlit**.

> Projet académique — version soutenance.

---

## 📌 Objectif

1. **Classifier** une image OCT en 4 catégories (fine-tuning de `google/vit-base-patch16-224`).
2. **Expliquer** la prédiction : les probabilités du ViT sont transmises à Llama 3.2, qui rédige un rapport.
3. **Déployer** le tout dans une application web (Streamlit + ngrok) avec deux modes :
   - ⚡ **Mode rapide** : rapport instantané
   - 🧠 **Mode expert** : rapport détaillé par Llama 3.2 (30-60 s)

## 📊 Dataset — OCT2017

| Classe | Description | Images (train complet) |
|--------|-------------|-----------------------:|
| `CNV` | Néovascularisation choroïdienne | 37 205 |
| `DME` | Œdème maculaire diabétique | 11 348 |
| `DRUSEN` | Drusen (dépôts sous-rétiniens) | 8 616 |
| `NORMAL` | Rétine saine | 26 315 |

Pour accélérer l'entraînement, un **sous-échantillon aléatoire de 20 %** du train est utilisé :

| Split | Images |
|-------|-------:|
| Train (sous-échantillon) | 16 696 (CNV 7 441 · DME 2 269 · DRUSEN 1 723 · NORMAL 5 263) |
| Validation | 1 000 |
| Test | 1 000 (250 par classe) |

## 🧠 Architecture

```
Image OCT ──► ViT-Base (fine-tuné) ──► Classe + probabilités
                                              │
                                              ▼
                                  Llama 3.2 ──► Rapport médical
                                              │
                                              ▼
                                  Application Streamlit
```
- **Vision** : `google/vit-base-patch16-224` (Hugging Face Transformers, PyTorch)
- **LLM** : `meta-llama/Llama-3.2-3B-Instruct`, chargé en **4 bits** (quantification NF4 avec `bitsandbytes`) pour tenir sur un GPU Colab
- **Interface** : Streamlit, exposée via un tunnel ngrok

### Hyperparamètres

| Paramètre | Valeur |
|-----------|--------|
| Modèle | `google/vit-base-patch16-224` |
| Couches gelées | 8 premières couches (sur 12) |
| Dropout | 0.1 |
| Batch size (train / éval) | 16 / 32 |
| Learning rate | 2e-5 |
| Weight decay | 0.05 |
| Epochs | 5 max, avec early stopping |
| Sélection du modèle | Meilleure accuracy de validation |

## 📈 Résultats

### Entraînement

| Epoch | Train Acc | Val Acc | Val F1 |
|:-----:|:---------:|:-------:|:------:|
| 1 | 0.8547 | 0.9450 | 0.9447 |
| 2 | 0.8931 | 0.9770 | 0.9769 |
| **3** | 0.8895 | **0.9880** | **0.9880** |
| 4 | 0.9115 | 0.9810 | 0.9810 |
| 5 | 0.9083 | 0.9850 | 0.9850 |

✅ Meilleur modèle sauvegardé à l'epoch 3 (**98,8 %** de validation accuracy).

### Test set (1 000 images)

| Classe | Précision | Rappel | F1-score | Support |
|--------|:---------:|:------:|:--------:|:-------:|
| CNV | 1.00 | 0.98 | 0.99 | 250 |
| DME | 0.98 | 0.99 | 0.99 | 250 |
| DRUSEN | 0.99 | 0.99 | 0.99 | 250 |
| NORMAL | 0.98 | 1.00 | 0.99 | 250 |
| **Accuracy** | | | **0.99** | 1 000 |

**Matrice de confusion** (lignes = vrai, colonnes = prédit) :

|  | CNV | DME | DRUSEN | NORMAL |
|---|:---:|:---:|:---:|:---:|
| **CNV** | 244 | 4 | 2 | 0 |
| **DME** | 1 | 247 | 1 | 1 |
| **DRUSEN** | 0 | 0 | 247 | 3 |
| **NORMAL** | 0 | 0 | 0 | 250 |

→ 988 images correctement classées sur 1 000 (**98,8 %**).

## 📁 Structure du dépôt

```
oct_vit_llama/
├── oct_vit_llama_classification.ipynb   # Notebook principal (version soutenance)
├── clean_notebook.py                    # Script de nettoyage du notebook
├── requirements.txt                     # Dépendances Python
├── .gitignore
└── README.md
```

## ⚙️ Installation

Le notebook est conçu pour **Google Colab** (GPU recommandé) avec Google Drive monté pour sauvegarder le modèle.

```bash
git clone https://github.com/benmassaoudlazher789-creator/oct_vit_llama.git
cd oct_vit_llama
pip install -r requirements.txt
```
### 🔑 Secrets (Google Colab)

Les tokens ne sont jamais écrits dans le code. Dans Colab, ouvre l'icône 🔑 (**Secrets**) et crée :

| Secret | Usage |
|--------|-------|
| `HF_TOKEN` | Token Hugging Face (accès au modèle Llama 3.2) |
| `NGROK_AUTH_TOKEN` | Token ngrok pour le tunnel de l'application Streamlit |

Active ensuite **Notebook access** pour chaque secret. Le code les lit avec :

```python
from google.colab import userdata
hf_token = userdata.get('HF_TOKEN')
```             

> ⚠️ Llama 3.2 est un modèle à accès restreint : accepte la licence sur Hugging Face et connecte-toi avec `huggingface-cli login`.

## 🚀 Utilisation

1. Placer l'archive du dataset **OCT2017** (format RAR) sur Google Drive et adapter les chemins dans le notebook.
2. Exécuter le notebook dans l'ordre :
   1. Extraction du dataset et création du sous-échantillon
   2. Entraînement du ViT (early stopping, sauvegarde du meilleur modèle)
   3. Évaluation (classification report + matrice de confusion)
   4. Génération du rapport médical avec Llama 3.2
   5. Lancement de l'application Streamlit (tunnel ngrok)
3. Ouvrir le lien public ngrok affiché à la fin du notebook.

## 🛠️ Technologies

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?logo=huggingface&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Colab](https://img.shields.io/badge/Google_Colab-F9AB00?logo=googlecolab&logoColor=white)

## ⚠️ Limites

- Le ViT est évalué sur un test set de 1 000 images ; les performances en conditions réelles (autres appareils OCT, autres hôpitaux) peuvent différer.
- Les rapports générés par Llama 3.2 peuvent contenir des **imprécisions ou des erreurs médicales**. Ils ne sont pas validés par un professionnel de santé.
- Ce projet est **pédagogique** et ne doit **jamais** servir à un diagnostic médical réel.

## 👥 Auteurs

- **Lazher Ben Massaoud** — [@benmassaoudlazher789-creator](https://github.com/benmassaoudlazher789-creator)
- **Iheb Guerbaa** — [@Ihebguerbaa](https://github.com/Ihebguerbaa)

## 📄 Licence

Projet académique réalisé dans le cadre d'une soutenance. Tous droits réservés.   
