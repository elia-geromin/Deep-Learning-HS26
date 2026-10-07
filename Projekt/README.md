# Chest X-Ray Pneumonia

Deep-Learning-Projekt zur binären Klassifikation von Thorax-Röntgenbildern:

- `NORMAL`
- `PNEUMONIA`

Untersucht werden ein vortrainiertes **ResNet-18** mittels Transfer Learning und
ein selbst entwickeltes CNN namens **PneumoNet**. Der Schwerpunkt liegt nicht
auf einer möglichst hohen Accuracy, sondern auf reproduzierbaren Experimenten,
der Interpretation der Modellentscheidungen und einer ehrlichen Diskussion der
Limitationen.

## Datensatz

Verwendet wird der Kaggle-Datensatz **Chest X-Ray Pneumonia** von Paul Timothy
Mooney. Die Bilder stammen aus dem Kermany-Datensatz und enthalten normale
Aufnahmen sowie bakterielle und virale Pneumonien.

Quelle:

<https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia>

Der Datensatz muss lokal unter `Projekt/Datensatz/` vorhanden sein. Die Rohdaten
werden nicht verändert und sind von Git ausgeschlossen.

## Projektinhalte

Das Notebook [`pneumonia_projekt.ipynb`](./pneumonia_projekt.ipynb) enthält:

1. Setup und reproduzierbare Konfiguration
2. Datensatzanalyse und Visualisierungen
3. Gruppiertes und stratifiziertes Daten-Splitting
4. Metriken und Baselines
5. Data-Augmentation-Strategien
6. Begründung der Lossfunktion
7. ResNet-18 mit Transfer Learning
8. eigenes CNN PneumoNet
9. Trainingspipeline und Sanity-Checks
10. kontrollierte Parameterstudien
11. finale Evaluation auf dem Hold-out-Testset
12. Fehleranalyse
13. Explainability mit Grad-CAM und Okklusionstest
14. Fazit, Limitationen und Ausblick
15. chronologisches Experimentierjournal und Quellen

## Aktueller Stand

Das Notebook enthält die Analyse-, Split-, Preprocessing-, Modell- und
Trainingspipeline. Die Experimente und die finale Dokumentation werden laufend
ergänzt. Validierungs- und Testresultate werden unter `outputs/` gespeichert.

Wichtige methodische Regeln:

- Das Testset wird erst für die finale Evaluation verwendet.
- Bilder derselben Patientengruppe bleiben im selben Split.
- Normalisierungsstatistiken und Schwellenwerte werden nur aus den Trainings-
  bzw. Validierungsdaten bestimmt.
- Alle Experimente verwenden denselben gespeicherten Split.
- Rohdaten, Bild-Caches und Modell-Checkpoints werden nicht in Git eingecheckt.

## Lokale Ausführung

Die lokale Umgebung verwendet Python 3.12 und befindet sich in
`Projekt/.venv/`.

```bash
cd Projekt
.venv/bin/jupyter notebook pneumonia_projekt.ipynb
```

Alternativ kann das Notebook in VS Code geöffnet und als Kernel
`Projekt/.venv/bin/python` ausgewählt werden.

Die verwendeten Python-Pakete sind in
[`requirements.txt`](./requirements.txt) dokumentiert. Das Notebook erkennt
Apple Silicon mit MPS, CUDA in Google Colab und fällt andernfalls auf CPU
zurück.

## Reproduzierbarkeit

Die zentrale Konfiguration befindet sich im Notebook. Unter anderem werden
folgende Werte verwendet:

- Seed: `42`
- Bildgrösse: `224 × 224`
- Eingabe für PneumoNet: ein Graustufenkanal
- Eingabe für ResNet-18: drei identische Kanäle mit ImageNet-Normalisierung
- gespeicherter Split: `outputs/splits.csv`

Die Ausgaben werden in `outputs/` abgelegt:

```text
outputs/
├── metadata.csv
├── splits.csv
├── norm_stats.json
├── results.csv
├── baselines_val.csv
├── cache/
├── figures/
├── runs/
└── test_preds/
```

Für eine Ausführung ohne erneutes Training kann im Notebook
`RUN_TRAINING = False` gesetzt werden, sofern die benötigten Runs bereits
vorhanden sind.

## Einschränkungen

Der Datensatz besteht überwiegend aus pädiatrischen Röntgenbildern einer
einzelnen Quelle. Ergebnisse können deshalb nicht ohne Weiteres auf Erwachsene,
andere Kliniken oder andere Aufnahmebedingungen übertragen werden.

Zusätzlich bestehen mögliche Unterschiede zwischen den Klassen bei
Bildgrösse, Ausschnitt und Aufnahmebedingungen. Diese möglichen Shortcuts
werden im Notebook mit einer Metadaten-Baseline, einer Fehleranalyse und
Explainability-Methoden untersucht.

## Lizenz und Quellen

Die Lizenzbedingungen und die Originalquelle des Datensatzes sind vor einer
Weitergabe oder Veröffentlichung zu prüfen. Die wissenschaftlichen Quellen und
die verwendeten Methoden sind im Notebook in Kapitel 15 dokumentiert.
