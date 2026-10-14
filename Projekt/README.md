# Chest X-Ray Pneumonia

Deep-Learning-Projekt zur binären Klassifikation von Thorax-Röntgenbildern
(Modul Deep Learning, BSc Business Artificial Intelligence, FHNW, HS 2026):

- `NORMAL`
- `PNEUMONIA`

Untersucht werden ein vortrainiertes **ResNet-18** mittels Transfer Learning und
ein selbst entwickeltes CNN namens **PneumoNet**. Der Schwerpunkt liegt nicht
auf einer möglichst hohen Accuracy, sondern auf reproduzierbaren Experimenten,
der Interpretation der Modellentscheidungen und einer ehrlichen Diskussion der
Limitationen.

## Datensatz

Verwendet wird der Kaggle-Datensatz «Chest X-Ray Pneumonia» von Paul Timothy
Mooney. Die Bilder stammen aus dem Kermany-Datensatz und enthalten normale
Aufnahmen sowie bakterielle und virale Pneumonien.

Quelle:

<https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia>

Der Datensatz muss lokal unter `Projekt/Datensatz/` liegen (mit den Ordnern
`train/`, `val/` und `test/`). Die Rohdaten werden nicht verändert und sind von
Git ausgeschlossen.

## Projektinhalte

Das Notebook [`pneumonia_projekt.ipynb`](./pneumonia_projekt.ipynb) enthält:

1. Setup und reproduzierbare Konfiguration
2. Datensatzanalyse und Visualisierungen
3. Gruppiertes und stratifiziertes Daten-Splitting
4. Metriken und Baselines
5. Data-Augmentation-Strategie
6. Begründung der Lossfunktion
7. ResNet-18 mit Transfer Learning
8. Eigenes CNN PneumoNet
9. Trainingspipeline und Sanity-Checks
10. Kontrollierte Parameterstudien
11. Finale Evaluation auf dem Hold-out-Testset
12. Fehleranalyse
13. Explainability mit Grad-CAM und Abdeck-Test (Okklusion)
14. Fazit, Limitationen und Ausblick
15. Chronologisches Experimentierjournal und Quellen

## Aktueller Stand

Alle Kapitel des Notebooks sind ausgearbeitet. Die Parameterstudien (26
Trainingsläufe) und die finale Evaluation auf dem Testset sind abgeschlossen.
Validierungs- und Testresultate sind unter `outputs/` gespeichert.

Wichtige methodische Regeln:

- Das Testset wird ausschliesslich für die finale Evaluation verwendet. Der
  Zeitpunkt der ersten Öffnung ist in `outputs/test_opened.json` festgehalten.
- Bilder derselben Patientengruppe bleiben im selben Split.
- Normalisierungsstatistiken werden nur aus den Trainingsdaten, Schwellenwerte
  nur aus den Validierungsdaten bestimmt.
- Alle Experimente verwenden denselben gespeicherten Split.
- Rohdaten, Bild-Caches und Modell-Checkpoints werden nicht in Git eingecheckt.

## Lokale Ausführung

Die lokale Umgebung verwendet Python 3.12 und befindet sich in
`Projekt/.venv/`. Da der Ordner nicht in Git eingecheckt ist, muss er nach dem
Klonen neu erstellt werden:

```bash
cd Projekt
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter notebook pneumonia_projekt.ipynb
```

Alternativ kann das Notebook in VS Code geöffnet und als Kernel
`Projekt/.venv/bin/python` ausgewählt werden.

Die verwendeten Python-Pakete sind in
[`requirements.txt`](./requirements.txt) dokumentiert. Das Notebook erkennt
CUDA (z. B. in Google Colab) und Apple Silicon mit MPS und fällt andernfalls auf
die CPU zurück.

## Ausführung in Google Colab

In Colab wird Google Drive eingebunden und als Projektordner
`MyDrive/DL-HS26-Pneumonie/` verwendet. Der Datensatz wird automatisch über
`kagglehub` heruntergeladen (allenfalls ist ein Kaggle-API-Token nötig). Damit
die gespeicherten Trainingsläufe geladen werden können, muss der Ordner
`outputs/` inklusive Checkpoints in diesen Drive-Ordner kopiert werden.

## Reproduzierbarkeit

Die zentrale Konfiguration befindet sich im Notebook. Unter anderem werden
folgende Werte verwendet:

- Seed: `42` (Seed-Streuung zusätzlich mit `43` und `44`)
- Bildgrösse: `224 × 224`
- Eingabe für PneumoNet: ein Graustufenkanal
- Eingabe für ResNet-18: drei identische Kanäle mit ImageNet-Normalisierung
- Gespeicherter Split: `outputs/splits.csv`

Die Ausgaben werden in `outputs/` abgelegt:

```text
outputs/
├── metadata.csv            Metadaten aller Bilder
├── splits.csv              gespeicherter Split
├── norm_stats.json         Normalisierungsstatistiken (Trainingsdaten)
├── baselines_val.csv       Baselines auf den Validierungsdaten
├── baselines_val_preds.csv
├── sanity.json             Resultate der Sanity-Checks
├── results.csv             Validierungsresultate aller Läufe
├── test_opened.json        Zeitpunkt der ersten Öffnung des Testsets
├── test_results.csv        Testresultate
├── cache/                  Bild-Caches (nicht in Git)
├── figures/                alle Abbildungen des Notebooks
├── runs/                   ein Ordner pro Trainingslauf, Checkpoints nicht in Git
└── test_preds/             Testvorhersagen pro Lauf
```

Standardmässig ist im Notebook `RUN_TRAINING = False` gesetzt. Dann werden nur
gespeicherte Trainingsläufe geladen, fehlende Läufe führen zu einem Fehler. Die
Bild-Caches werden bei Bedarf aus dem Datensatz neu erzeugt. Die
Modell-Checkpoints (`runs/*/best.pt`) sind hingegen nicht in Git enthalten und
müssen entweder separat übertragen oder mit `RUN_TRAINING = True` neu trainiert
werden (Dauer: mehrere Stunden).

## Einschränkungen

Der Datensatz besteht überwiegend aus pädiatrischen Röntgenbildern einer
einzelnen Quelle. Die Resultate lassen sich deshalb nicht ohne Weiteres auf
Erwachsene, andere Kliniken oder andere Aufnahmebedingungen übertragen.

Zusätzlich bestehen mögliche Unterschiede zwischen den Klassen bei
Bildgrösse, Ausschnitt und Aufnahmebedingungen. Diese möglichen Shortcuts
werden im Notebook mit einer Metadaten-Baseline, einer Fehleranalyse und
Explainability-Methoden untersucht.

## Lizenz und Quellen

Der Code in diesem Repository steht unter der MIT-Lizenz (siehe
[`LICENSE`](../LICENSE)). Für den Datensatz gelten die Lizenzbedingungen der
Originalquelle. Diese sind vor einer Weitergabe oder Veröffentlichung zu prüfen.
Die wissenschaftlichen Quellen und die verwendeten Methoden sind im Notebook in
Kapitel 15 dokumentiert.
