# 🎙️ Détection des Deepfakes Vocaux (ASVspoof 2019)

![Python](https://img.shields.io/badge/Python-3.10%2B-125E7C?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.39%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![EER](https://img.shields.io/badge/Eval%20EER-2.49%25-10B981?style=flat-square)

Application web et pipeline de **Deep Learning** dédiés à la détection automatique des attaques par usurpation vocale (*Voice Anti-Spoofing* : synthèse vocale **TTS** et conversion de voix **VC**), développés dans le cadre du Master Sciences et Techniques **SIDI** à la **Faculté des Sciences et Techniques d'Errachidia (UMI)**.

---

## 🎯 Aperçu du projet

Face à la montée des deepfakes vocaux, ce projet implémente une chaîne complète d'analyse acoustique et de classification capable de distinguer une **voix réelle (*Bonafide*)** d'une **voix falsifiée (*Spoof*)**, y compris face à des attaques inédites (*Open-Set*).

### Pipeline technique
1. **Extraction des caractéristiques (LFCC)** :
   - Échantillonnage à `16 kHz` (Mono).
   - **20 coefficients cepstraux linéaires (LFCC)** via `spafe` (`nfft=512`, `nfilts=20`), offrant une haute résolution dans les hautes fréquences (`4–8 kHz`) où résident les artefacts de synthèse.
   - Normalisation temporelle fixe à **600 trames** ($\approx 6\text{ s}$) par *padding* ou *truncating*.
2. **Architecture du modèle (Light CNN-9 + AM-Softmax)** :
   - Réseau convolutif léger **LCNN-9** avec activations **MFM** (*Max-Feature-Map*) (~349k paramètres).
   - Tête de classification à marge angulaire **AM-Softmax** (`CosineHead`, facteur d'échelle $s = 30.0$) pour maximiser la séparabilité entre les classes *Bonafide* et *Spoof*.
3. **Décision calibrée** :
   - Score de décision calculé à partir des logits : $\text{score} = \text{logit}_{\text{spoof}} - \text{logit}_{\text{bonafide}}$.
   - Seuil optimal calibré sur le jeu de validation : **`-21.54`**.

---

## 📊 Performances (ASVspoof 2019 – Logical Access)

| Métrique / Propriété | Valeur |
| :--- | :--- |
| **Dataset** | ASVspoof 2019 (LA) |
| **Descripteur acoustique** | LFCC ($600 \times 20$) |
| **Architecture** | Light CNN-9 + AM-Softmax |
| **Nombre de paramètres** | ~349 000 |
| **Equal Error Rate (EER – Eval)** | **2,49 %** (sur 13 attaques inédites) |
| **Seuil de décision calibré** | `-21.54` |

---

## 🗂️ Structure du dépôt

```text
Projet_ASVspoof/
├── deploy_app/
│   └── app.py                                 # Application web Streamlit (interface split-screen)
├── models/
│   └── lcnn_amsoftmax_seed_2026_best.keras    # Modèle entraîné (LCNN-9 + AM-Softmax)
├── notebooks/                                 # Notebooks d'extraction LFCC, entraînement et évaluation
├── logo_umi.png                               # Logo Université Moulay Ismaïl
├── logo_fst.png                               # Logo FST Errachidia
├── requirements.txt                           # Dépendances Python
├── .gitignore                                 # Exclusion des données brutes (.flac, .npy)
└── README.md
```

> **Note :** Les fichiers audio bruts d'ASVspoof 2019 ainsi que les matrices `.npy` ne sont pas inclus dans ce dépôt en raison de leur volume. Ils peuvent être téléchargés depuis le [site officiel ASVspoof 2019](https://www.asvspoof.org/).

---

## 🚀 Installation et lancement

### 1. Cloner le dépôt
```bash
git clone https://github.com/TON_USERNAME/NOM_DU_REPO.git
cd NOM_DU_REPO
```

### 2. Créer un environnement virtuel et installer les dépendances
```bash
python -m venv venv
# Sous Windows :
venv\Scripts\activate
# Sous Linux / macOS :
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Lancer l'application Streamlit
```bash
streamlit run deploy_app/app.py
```

L'interface s'ouvrira automatiquement dans votre navigateur à l'adresse `http://localhost:8501`.

---

## 🖥️ Fonctionnalités de l'interface

- **Importation audio** : Glisser-déposer de fichiers `.wav`, `.flac` ou `.mp3` avec lecteur audio intégré.
- **Analyse en temps réel** : Extraction LFCC, inférence LCNN-9 et affichage clair du verdict (**Voix réelle / Bonafide** ou **Voix falsifiée / Spoof**).
- **Indicateurs clés** : Score de décision, seuil calibré et temps d'inférence.
- **Visualisation acoustique** : Affichage à la demande de l'empreinte spectrale LFCC ($600 \times 20$).

---

## 🎓 Contexte académique

- **Formation** : Master Sciences et Techniques – Systèmes Intelligents et Données Intelligentes (**MST SIDI**)
- **Établissement** : Faculté des Sciences et Techniques d'Errachidia (**FSTE**) – Université Moulay Ismaïl (**UMI**)