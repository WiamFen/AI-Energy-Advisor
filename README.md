# AI Energy Advisor — Denise, avatar conseillère énergie

Application complète qui relie :

- un **backend FastAPI** (calculs et simulations d'énergie + chat + RAG documentaire),
- un **frontend** dans `frontend/index.html` (avatar 3D VRM, voix française, graphique, tableau),
- un **LLM local Ollama** (`llama3.2`) pour répondre aux questions documentaires.

L'avatar, nommé **Denise**, **parle** (voix française neuronale générée côté serveur), **écoute**
(reconnaissance vocale française) et **répond avec les réponses du backend** (simulations chiffrées,
résumé des données de démonstration, ou réponses documentaires RAG). L'interface utilise un thème
sombre moderne (bleu nuit, accents cyan/indigo) et ne comporte aucun import de fichier : les
données de démonstration sont intégrées (5 heures : 18 h → 22 h).

---

## 1. Prérequis

- **Python 3.10+** (testé avec 3.12)
- **Ollama** installé avec le modèle `llama3.2` :
  ```powershell
  ollama pull llama3.2
  ```
  (par défaut `rag/.env` utilise `OLLAMA_MODEL=llama3.2:latest`)
- **Chrome, Edge, Firefox ou Safari récent** pour le micro (l'enregistrement audio utilise
  `getUserMedia` ; la page doit être ouverte sur `http://127.0.0.1:8000/avatar` ou en https).
- **Connexion Internet** : la voix française naturelle de l'avatar est synthétisée côté serveur par
  `edge-tts` (voix neuronales Microsoft : Denise, Henri, Yvette, Yves). Sans Internet, l'avatar se
  rabat sur les voix françaises installées dans le navigateur/système (s'il y en a).
- **Reconnaissance vocale locale** : la transcription du micro est faite sur le PC par Whisper
  (`faster-whisper`, modèle `small`, ~ 460 Mo). Le modèle est téléchargé automatiquement une seule
  fois au premier démarrage dans `models/whisper/` ; ensuite la transcription fonctionne hors ligne
  (aucun service vocal en ligne n'est utilisé pour écouter).

## 2. Installation

Depuis la racine du projet (`AI-Energy-Advisor/`) :

```powershell
python -m pip install -r requirements.txt
```

Vérifiez le fichier `rag/.env` (déjà fourni) :

```env
LLM_PROVIDER=ollama
OLLAMA_URL=http://localhost:11434/api/chat
OLLAMA_MODEL=llama3.2:latest
```

Pour utiliser OpenRouter, OpenAI ou DeepSeek à la place, renseignez la clé API correspondante
dans `rag/.env` et modifiez `LLM_PROVIDER`.

## 3. Lancement

Le plus simple :

```powershell
.\run.bat
```

ou :

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

ou manuellement (avec Ollama démarré : `ollama serve`) :

```powershell
python -m uvicorn backend.avatar_app:app --host 127.0.0.1 --port 8000
```

Puis ouvrez : **http://127.0.0.1:8000/avatar**

> Ne pas ouvrir `frontend/index.html` directement en double-cliquant : la page doit être servie
> par FastAPI pour que `/chat`, `/tts`, `/static/avatar.vrm` et `/health` fonctionnent.

### Prévision de consommation (API ML, port 8001)

Le serveur `main.py` à la racine expose à la fois les routes énergie (`/energy/*`) et le modèle
de prévision (`/ml/*`) sur le port 8001 :

```powershell
# Windows (PowerShell), depuis la racine AI-Energy-Advisor
python -m uvicorn main:app --host 0.0.0.0 --port 8001 --reload
```

Avec un environnement virtuel Linux/macOS : `source .venv/bin/activate && uvicorn main:app --host 0.0.0.0 --port 8001 --reload`.
Documentation interactive : **http://127.0.0.1:8001/docs**

- `GET /ml/health` → `{"status":"ok","window":168,"horizon":24,"cell":"gru","units":128}`
- `GET /ml/demo` → **page de test toute prête** : on choisit un exemple (« Dernier jour du test :
  25/11/2010 », « Exemple avatar_sample.json : 20–21/11/2010 » ou « Prochaine journée »), on voit
  le JSON envoyé, on clique sur **▶ Lancer la prédiction** et on obtient la pointe prévue,
  l'énergie, le tableau heure par heure (avec le réel pour les exemples comparés) et la réponse
  JSON. Le bouton **📂 Importer un JSON** écrit les données converties dans le champ
  `history_kw` / `end_timestamp` **avant** de lancer la prédiction (le champ est mis en
  évidence, les résultats précédents sont effacés ; un fichier invalide ne modifie pas le
  champ) et accepte :
  - `{"history_kw": [...], "end_timestamp": "..."}` (ex. `forecasting/docs/api/samples/predict_request.json`) ;
  - `{"timestamps": [...], "power_kw": [...]}` (ex. `docs/api/ml_exports/processed_sample_last7days.json`,
    les 168 dernières heures sont gardées) ;
  - une liste `[{"timestamp": "...", "power_kw": ...}, ...]` ;
  - un **JSON de résultat de test** comme `forecasting/docs/api/samples/avatar_sample.json`
    (`timestamps`, `forecast_kw`, `actual_kw`, `end_timestamp`) : l'historique des 168 h avant
    `end_timestamp` est retrouvé automatiquement (`GET /ml/demo/history?end_timestamp=...`) pour
    refaire la prédiction et la comparer aux valeurs réelles.
  Le bouton **⬇ Télécharger rapport.json** enregistre le rapport de prévision (entrée, résumé, prévision).
- `POST /ml/predict` avec `{"history_kw": [...], "end_timestamp": "AAAA-MM-JJTHH:MM:SS"}` :
  il faut **168 valeurs horaires** (7 jours) en kW ; la réponse contient les 24 heures suivantes
  (`timestamps`, `forecast_kw`), soit la prévision du lendemain.
- 422 si l'historique est trop court, 503 si le modèle est absent.

Le modèle entraîné (`forecasting/ml/models/best_model.keras`, GRU 128 unités) est chargé par
`forecasting/ml/predict.py`. L'inférence se fait en NumPy pur (`forecasting/ml/gru_numpy.py`,
paquets `joblib`, `scikit-learn`, `h5py`) : TensorFlow n'est pas nécessaire, et si TensorFlow est
installé mais bloqué par une politique Windows, la prévision fonctionne quand même.

Exemple de test « dernier jour » (dernier jour du jeu de test, 25/11/2010) :

```powershell
python -c "import json, numpy as np, pandas as pd, urllib.request as u; h=pd.read_csv('docs/api/ml_exports/processed_hourly.csv',index_col=0,parse_dates=True)['power']; e=pd.Timestamp('2010-11-24 23:00'); req=u.Request('http://127.0.0.1:8001/ml/predict',json.dumps({'history_kw':h.loc[e-pd.Timedelta(hours=167):e].tolist(),'end_timestamp':e.isoformat()}).encode(),{'Content-Type':'application/json'}); r=json.load(u.urlopen(req)); print(r['timestamps'][0], '->', r['timestamps'][-1], 'pointe', max(r['forecast_kw']), 'kW')"
```

## 4. Utilisation

- **Écrire** une question puis `Envoyer` (ou touche Entrée) : Denise réfléchit, répond, parle
  à voix haute (voix française naturelle, voix fixe **Denise**) et le graphique/les KPI se
  mettent à jour.
- **Synchronisation bouche/voix** : le serveur renvoie les mots horodatés avec l'audio ; la bouche
  de l'avatar (visèmes VRM `aa`, `ee`, `ih`, `oh`, `ou`) suit les mots réellement prononcés.
- **🎤 Parler** : cliquez sur `🎤 Parler` (autorisez le microphone), parlez en français puis marquez
  une pause : l'enregistrement s'arrête tout seul après ~1 seconde de silence, le texte transcrit
  apparaît dans le champ et la question est envoyée automatiquement. Le bouton `⏹ Arrêter` coupe
  l'écoute immédiatement. La transcription est faite sur le serveur (`POST /stt`, Whisper local,
  ~2 secondes pour une phrase) : aucun service vocal du navigateur ni connexion Internet n'est
  nécessaire pour écouter.
- **🔊 Écouter** : rejoue la réponse d'un message avec la voix (instantané, l'audio est en cache).
- **Exemples** : boutons de questions prédéfinies.
- Aucun import de fichier (ni CSV, ni avatar .vrm) : l'avatar `frontend/avatar.vrm` et les données
  de démonstration sont chargés automatiquement.

### Ce que l'avatar sait faire (routage de `/chat`)

| Type de question | Exemple | Traitement |
|---|---|---|
| Simulation chiffrée | « Comment réduire ma pointe en soirée ? », « Simule une réduction de 15 % et un décalage de 20 % », « Baisse ma consommation de 25% », « 19h 4 kW » | Outils énergie (`compare_energy_scenarios`, etc.) → chiffres + graphique |
| Résumé de mes données | « Quelle est ma consommation totale ? », « Quelle est ma pointe ? » | Calculs sur les données envoyées (total, pointe, moyenne) |
| Base documentaire (FAQ) | « Comment réduire la consommation des appareils en veille ? » | Réponse directe depuis `rag/reponses_avatar.json` (instantané) |
| Base documentaire (guides) | « Comment entretenir mon réfrigérateur ? » | Recherche BM25 dans `rag/documents/raw/` + génération Ollama |
| Question générale | « Qui es-tu ? » | Réponse générale Ollama |

## 5. Architecture

```
main.py                      API énergie + prévision sur le port 8001 (/energy/*, /ml/*, /docs)
forecasting/ml/              modèle GRU (preprocessing, predict.py, gru_numpy.py, models/best_model.keras)
frontend/index.html          page unique : avatar three.js/VRM, lecture audio + lipsync, STT, Chart.js, thème sombre
        │  POST /chat  {message, consumption_data}      POST /tts  {text, voice}
        ▼                                               ▼
backend/avatar_app.py        serveur de l'avatar sur le port 8000 : /avatar, /chat, /tts, /stt, /health, /static + routes énergie
        ├── backend/tts_service.py  voix française edge-tts + horodatage des mots (cache)
        ├── backend/stt_service.py  transcription vocale locale faster-whisper (modèle dans models/whisper/)
        ├── backend/energy/  calculs et simulations (réduction, décalage, comparaison)
        └── rag/             rag_pipeline.py (RAG léger BM25 + LLM, ou RAG complet si index dispo)
                └── llm.py   Ollama / OpenRouter / OpenAI / DeepSeek
```

La parole fonctionne ainsi : le texte de la réponse est découpé en phrases courtes ; chaque
phrase est envoyée à `POST /tts` qui renvoie un audio MP3 (voix neuronale française) et la liste
des mots avec leur début/fin en secondes ; le navigateur lit les audios à la suite (le morceau
suivant est préchargé pendant la lecture du courant) et la bouche 3D suit le mot en cours grâce
aux horodatages. Si `/tts` échoue (pas d'Internet, paquet manquant), le front se rabat sur
`speechSynthesis` du navigateur avec une voix française si elle existe.

L'écoute fonctionne ainsi : le navigateur enregistre la voix (Web Audio API, niveau sonore surveillé
en temps réel), s'arrête après ~1 seconde de silence (ou 20 s au maximum), rééchantillonne en
16 kHz, encode un WAV et l'envoie à `POST /stt`. Le serveur transcrit avec Whisper (`small`, local)
et renvoie le texte, qui part aussitôt dans `POST /chat`. Le service `SpeechRecognition` du
navigateur n'est plus utilisé (il exige Internet et renvoyait parfois l'erreur « network »).

### Routes principales

- `GET /` → redirige vers `/avatar`
- `GET /avatar` → page de l'avatar
- `POST /chat` → conversation (voir ci-dessus)
- `POST /tts` → `{text, voice}` → `{audio_b64, mime, boundaries, duration, voice}` (voix : `Denise`, `Henri`, `Yvette`, `Yves`)
- `POST /stt` → audio (champ multipart `file`, ou corps brut WAV/WebM/OGG/MP3) → `{text, duration, model, ms}` ;
  400 si l'audio est illisible ou trop court, 503 si le modèle de transcription n'a pas pu être chargé
- `GET /health` → état du serveur (dont `tts_voices`, `tts_default`, `stt`)
- `GET /docs` → documentation interactive de l'API
- `/energy/*` → endpoints d'origine (`/energy/health`, `/energy/simulate/reduction`, `/energy/compare`, …)

## 6. Module RAG : deux modes

1. **Mode local léger (par défaut, aucun téléchargement lourd)**
   - Base FAQ : `rag/reponses_avatar.json` (réponses directes aux questions proches).
   - Corpus Markdown : `rag/documents/raw/guide-economies-energie.md`.
   - Recherche BM25 (`rank-bm25`) + génération Ollama.
   - Si Ollama n'est pas disponible : réponse directe FAQ, sinon extrait du meilleur passage.

2. **Mode complet (optionnel)** : embeddings `intfloat/multilingual-e5-base` + BM25 + reranker
   `BAAI/bge-reranker-v2-m3`.
   ```powershell
   pip install sentence-transformers pypdf
   cd rag
   python retrieval.py      # construit rag/vector_store/ à partir de rag/documents/raw/ (PDF/MD)
   ```
   Le pipeline bascule automatiquement sur ce mode si `rag/vector_store/vecteurs.npy` et
   `passages.json` existent et que les dépendances sont installées.

## 7. Tests

```powershell
python -m pytest backend/energy/tests -q
```

## 8. Dépannage

- **« Le serveur n'a pas répondu »** : vérifiez que `uvicorn` tourne sur le port 8000
  (`http://127.0.0.1:8000/health` doit répondre `{"status":"ok", ...}`).
- **Réponse lente (10–30 s) sur une question documentaire** : c'est la génération Ollama sur CPU.
  Les questions de la FAQ et les simulations sont instantanées.
- **Pas de voix / voix incompréhensible** : la voix française est générée par le serveur avec
  `edge-tts` (`pip install -r requirements.txt`). Elle a besoin d'Internet : si le message
  « Voix française indisponible » s'affiche, vérifiez la connexion puis posez à nouveau une
  question (ou cliquez sur **🔊 Écouter**). Le premier appel à une nouvelle phrase prend 2 à
  5 secondes (état « Je prépare ma voix… »), puis l'audio est en cache et les relectures sont
  instantanées.
- **La voix du navigateur (repli)** n'est utilisée que si le serveur TTS échoue ; elle nécessite
  une voix française installée dans Windows (Paramètres → Heure et langue → Parole → Ajouter des
  voix, français). Sans voix française, le repli est ignoré et un message l'explique.
- **Micro refusé** : autorisez le microphone dans la barre d'adresse du navigateur
  (l'application doit être ouverte sur `http://127.0.0.1:8000` ou `http://localhost:8000`).
  En cas de refus définitif : icône micro/cadenas à gauche de l'URL → Autoriser → rechargez la page.
- **« Erreur micro : le serveur de transcription ne répond pas »** : vérifiez que le serveur de
  Denise tourne sur le port 8000 (`/stt` est alors indisponible). Si la demande d'autorisation du
  micro reste sans réponse, le bouton revient à `🎤 Parler` au bout de 20 secondes : autorisez le
  micro via l'icône micro/cadenas de la barre d'adresse puis réessayez.
- **« Impossible de charger le modèle de transcription »** : le premier lancement télécharge le
  modèle Whisper `small` (~460 Mo) depuis Hugging Face (Internet requis une seule fois). Vérifiez la
  connexion puis relancez le serveur ; le modèle est ensuite dans `models/whisper/`, la
  transcription fonctionne hors ligne. (`DENISE_STT_MODEL=base` ou `tiny` pour un modèle plus léger,
  `DENISE_STT_DIR` pour changer le dossier.)
- **« Je n'ai rien entendu »** : parlez plus fort et plus près du micro ; l'enregistrement s'arrête
  tout seul après 6,5 s sans parole détectée. Sinon dictez au clavier avec `Windows + H` puis envoyez.
- **Avatar 3D non affiché** : une connexion Internet est nécessaire pour charger three.js et
  `@pixiv/three-vrm` depuis le CDN jsDelivr (le chat continue de fonctionner sans 3D).
- **Ollama** : `ollama serve` doit tourner ; `ollama list` doit contenir `llama3.2:latest`.
