# AI Energy Advisor Avatar

**Conseiller énergétique virtuel intelligent, multimodal et interactif**

## 1. Présentation du projet

AI Energy Advisor est un avatar intelligent destiné à accompagner les utilisateurs dans la compréhension et l'optimisation de leur consommation électrique.

L'application s'appuie sur des modèles de Deep Learning pour prévoir la consommation énergétique, un système RAG pour fournir des explications à partir de connaissances spécialisées et des outils de simulation pour comparer différents scénarios d'économie d'énergie.

Un avatar virtuel interactif permet à l'utilisateur de consulter les résultats, d'obtenir des explications et de visualiser les recommandations énergétiques.

## 2. Objectifs

Le projet vise à développer un conseiller énergétique capable de :

- Analyser les historiques de consommation électrique.
- Prévoir la consommation des prochaines 24 heures.
- Détecter les comportements énergétiques anormaux.
- Répondre aux questions sur l'efficacité énergétique grâce à une base de connaissances.
- Simuler des scénarios de réduction et de déplacement de charge.
- Comparer les économies d'énergie et les variations de puissance.
- Présenter les résultats à travers des graphiques interactifs et un avatar animé et parlant.

## 3. Architecture fonctionnelle

L'application est organisée autour de plusieurs modules complémentaires :

```text
                  UTILISATEUR
                       |
          Texte - Voix - Documents - Données
                       |
                       v
              APPLICATION INTERACTIVE
                       |
          +------------+---------------+
          |            |               |
          v            v               v
      Prévision       RAG           Simulation 
     énergétique       |           énergétique 
          |            |               |
          +------------+---------------+
                       |
                       v
              INTELLIGENCE AGENTIQUE
             Sélection et exécution
                  des outils
                       |
                       v
                AVATAR INTERACTIF
                       |
          Voix - Expressions - Gestes
             Graphiques - Résultats
```

## 4. Organisation des modules

### 4.1. Prévision énergétique — BOULMANE Hajar

Ce module utilise un modèle GRU de 128 unités pour prévoir la consommation électrique.

Le modèle exploite les 168 dernières heures de consommation (7 jours) afin de prédire les 24 heures suivantes.

**Fonctionnalités :**
- Prétraitement des séries temporelles.
- Entraînement et expérimentation de modèles.
- Évaluation et analyse des erreurs.
- Détection d'anomalies.
- Prévision de la consommation énergétique.

**Technologies :**
- Python
- TensorFlow / Keras
- GRU
- Pandas et NumPy
- FastAPI

**API :**

| Endpoint | Description |
|---|---|
| `GET /ml/health` | Vérifier la disponibilité du modèle. |
| `POST /ml/predict` | Générer une prévision sur les prochaines 24 heures. |

**Paramètres principaux de prévision :**
- Historique de consommation : 168 valeurs horaires.
- Horizon de prévision : 24 heures.
- Variables : puissance, heure de la journée et jour de la semaine.

Documentation détaillée : `forecasting/README.md`.

### 4.2. Intelligence générative et RAG — BIYI Wissal

Ce module permet à l'application de fournir des réponses contextualisées sur l'énergie et l'efficacité énergétique.

**Objectifs :**
- Constituer un corpus documentaire spécialisé dans le domaine énergétique.
- Construire une base de connaissances.
- Retrouver les informations pertinentes selon la question de l'utilisateur.
- Générer des explications contextualisées et sourcées.
- Optimiser les prompts utilisés par le modèle de langage.

Le RAG permet de compléter les réponses du modèle de langage avec des informations issues de la documentation énergétique.

### 4.3. Simulation énergétique — FENJIRO Wiam

Ce module permet d'analyser les données de consommation et de simuler des stratégies d'optimisation énergétique.

Il utilise un dataset de consommation électrique intégré au backend ainsi que des données fournies directement dans les requêtes.

**Fonctionnalités :**

**Réduction de consommation**
- Appliquer un pourcentage de réduction.
- Calculer l'énergie économisée en kWh.
- Comparer la consommation avant et après réduction.
- Mesurer la variation de la puissance maximale et moyenne.

**Déplacement de charge (Load Shifting)**
- Définir les heures de pointe.
- Définir les heures creuses.
- Déplacer une partie de la consommation vers les heures creuses.
- Conserver l'énergie totale tout en modifiant le profil de puissance.

**Comparaison des scénarios**
- Comparer la situation initiale avec les scénarios simulés.
- Calculer les économies d'énergie.
- Mesurer les variations de puissance maximale.
- Fournir des résultats structurés pour leur visualisation.

**API de simulation :**

| Endpoint | Description |
|---|---|
| `POST /energy/simulate/reduction` | Simuler une réduction sur des données fournies. |
| `POST /energy/simulate/load-shifting` | Simuler un déplacement de charge sur des données fournies. |
| `POST /energy/compare` | Comparer les deux scénarios sur des données fournies. |
| `POST /energy/simulate/reduction/from-dataset` | Simuler une réduction à partir du dataset intégré. |
| `POST /energy/simulate/load-shifting/from-dataset` | Simuler un déplacement de charge à partir du dataset intégré. |
| `POST /energy/compare/from-dataset` | Comparer les deux scénarios à partir du dataset intégré. |

**Indicateurs calculés :**
- Énergie totale consommée (kWh).
- Puissance maximale (kW).
- Puissance moyenne (kW).
- Énergie économisée (kWh).
- Variation de la puissance maximale (kW).

### 4.4. Avatar et interface interactive — EL-BOUJAMAI Ouardia

Ce module est consacré à la création de l'avatar conseiller énergétique et à son intégration dans l'application.

**Objectifs :**
- Afficher un avatar virtuel visible et interactif.
- Permettre une interaction avec l'utilisateur.
- Présenter oralement les résultats des analyses et des prévisions.
- Intégrer des graphiques interactifs de consommation.
- Synchroniser la parole avec les mouvements de la bouche.
- Utiliser des expressions et des gestes adaptés au contexte.
- Visualiser les résultats des scénarios énergétiques.

L'avatar constitue l'interface principale entre l'utilisateur et les différents modules intelligents.

## 5. Technologies utilisées

| Domaine | Technologies |
|---|---|
| Backend et API | Python, FastAPI |
| Deep Learning | TensorFlow, Keras, GRU |
| Traitement des données | Pandas, NumPy |
| Intelligence générative | LLM, Prompt Engineering |
| Base de connaissances | RAG |
| Frontend | Technologies frontend du projet |
| Avatar 3D | Technologies d'animation et de rendu 3D |
| Collaboration | Git, GitHub |

## 6. Scénario de démonstration

L'utilisateur demande à l'avatar :

**« Comment puis-je réduire ma consommation électrique pendant les heures de pointe en soirée ? »**

Le système réalise les opérations suivantes :

1. Analyse l'historique de consommation électrique.
2. Consulte les prévisions énergétiques.
3. Identifie les périodes de forte consommation.
4. Calcule un scénario de réduction de consommation.
5. Calcule un scénario de déplacement de charge.
6. Compare les résultats et vérifie les unités.
7. Affiche les graphiques et les économies estimées.
8. L'avatar explique oralement les résultats et présente les recommandations.

Les résultats sont accompagnés des hypothèses utilisées pour les simulations.

## 7. Installation et lancement

Les modules disposent de leurs propres dépendances et instructions de lancement.

Avant de démarrer l'application, récupérer le projet :

```bash
git clone https://github.com/WiamFen/AI-Energy-Advisor.git
cd AI-Energy-Advisor
```

## 8. Équipe du projet

Projet académique réalisé dans le cadre du développement d'avatars intelligents multimodaux, animés, interactifs et capables d'agir.

| Membre | Responsabilité |
|---|---|
| BOULMANE Hajar | Prévision énergétique et Deep Learning |
| BIYI Wissal | RAG, corpus énergétique et intelligence générative |
| FENJIRO Wiam | Simulation énergétique, calculs et API |
| EL-BOUJAMAI Ouardia | Avatar interactif, graphiques, voix et animations |

## 9. Dépôt GitHub

Repository : https://github.com/WiamFen/AI-Energy-Advisor