# Handoff: Deduction-v5 auf Azure ML

Stand: 28.12.2026, aufbauend auf Commit `711c4bb`. Das v5-Trainingsset und der
Benchmark für Stage 2b sind gebaut, geprüft und als Release verfügbar (siehe
„Dateien holen“). Es fehlen die
Loop-Zustände von E11, die Azure-Dateien und `PLAN.md`. In Azure wurde nichts
angelegt.

## Dateien holen

`artifacts/` ist nicht in Git. Set und E11-Adapter liegen im Release
[deduction-v5-data](https://github.com/JanSHecker/Sudoku-Finetune/releases/tag/deduction-v5-data)
(zusammen rund 560 MB, Prüfsummen in der Beschreibung). In PowerShell:

```powershell
git clone -b deduction-v5-dataset https://github.com/JanSHecker/Sudoku-Finetune.git
cd Sudoku-Finetune
$u = "https://github.com/JanSHecker/Sudoku-Finetune/releases/download/deduction-v5-data"
curl.exe -fLO "$u/v5-data.zip"
curl.exe -fLO "$u/e11-adapter.zip"
tar -xf v5-data.zip
tar -xf e11-adapter.zip
```

## Ziel

Der nächste Lauf trainiert LFM3-1.7B zusätzlich auf fortgeschrittene Techniken
bis einschließlich Chains (Idee D7 in [IDEAS.md](../IDEAS.md)) und verbessert
gleichzeitig Singles auf dünn besetzten Brettern (D8). Er soll möglichst günstig
über Azure ML Serverless laufen.

## Warum neue Techniken allein nicht reichen

Im v4-Lauf scheiterte E11 (bestes Modell) fast nie an fehlenden Techniken:

- Strict-Loop: 431 von 500 Rätseln blieben stecken. Beim letzten Zustand war in
  419 Fällen ein Single verfügbar, in 12 ein Subset, **in keinem eine
  fortgeschrittene Technik nötig**.
- Lenient-Loop: 221 blieben stecken, 214 an einem Single, 7 an einem Subset.
- In der Spalte „beyond“ löste E11 strict 0/100 (1 Versuch) und 7/100
  (5 Versuche). 89 der 93 Fehlschläge endeten an einem Single.

Die Fehler häufen sich in der Eröffnung: 348 der 431 festgefahrenen
Strict-Läufe (81 %) endeten bei 40 oder mehr leeren Zellen. Zustände mit
verfügbarem Single im Strict-Loop von E11:

| Leere Zellen | Zustände | 1. Versuch richtig | innerhalb von 5 Versuchen |
|---|---|---|---|
| 50+ | 3.304 | 80,5 % | 93,4 % |
| 40–49 | 2.315 | 83,6 % | 95,0 % |
| 30–39 | 1.362 | 92,8 % | 97,7 % |
| 20–29 | 1.043 | 97,2 % | 99,0 % |
| 0–19 | 1.439 | 99,3 % | 100,0 % |

v4 hat hier schon mit D1 (mehr Eröffnung) und D2 (eigene Loop-Zustände)
angesetzt. Auf B1 stiegen Single-Zustände mit 50+ leeren Zellen von 84,4 % (E1)
auf 87,4 % (E11), bei 40–49 von 83,6 % auf 89,1 %. Die Loop-Zustände für D2
stammten aber von E1, nicht von E11.

## Entschieden (vom Nutzer)

- Techniken bis Chains, ohne Uniqueness, ALS und Contradiction:
  `--techniques all --exclude-techniques uniqueness,als,contradiction`.
- Azure ML Serverless statt eigener Cluster; möglichst billig.
- Stage 2 bekommt eine Stufe **2b**: jede trainierte Technik isoliert.
- v5 geht auch die Single-Fehler an (28.12.):
  - Loop-Zustände von E11 auf Trainingsrätseln sammeln, Fehler stärker gewichten.
  - Singles bei 40+ leeren Zellen stärker gewichten, dafür weniger Zustände
    unter 30 leeren Zellen.
  - Chains, Wings und Finned Fish zusammen nur etwa 10–15 % des Sets.

## Vorgeschlagen, noch nicht bestätigt

- Nur LFM3, Start vom E11-Adapter, Format `v4think`, Rang 128, bf16.
- 96.002 Zeilen aus neu erzeugten Rätseln, ein Durchgang, also 3.000 Schritte.
- Chains mit höchstens 10 Knoten (so gebaut).
- B1 und B3 (500 Loop-Rätsel) unverändert lassen, damit v4 vergleichbar bleibt.

## Messwerte

CPU-Stichprobe vom 28.12.: 297 Beyond-Rätsel, 1.416 fortgeschrittene Schritte,
Tokenizer von E11, Format `v4think`:

| Familie | Schritte | Antwort-Tokens Median / p99 / max | Prompt + Antwort max |
|---|---|---|---|
| Finned Fish | 351 | 164 / 260 / 285 | 697 |
| Wing | 264 | 69 / 128 / 132 | 537 |
| Chain | 801 | 117 / 192 / 225 | 637 |

- `--max-length 1280` und 512 neue Tokens aus v4 reichen damit aus.
- Der Strict-Prüfer (`judge`) hat alle 1.416 Schritte akzeptiert.
- Verteilung: AIC 752, W-Wing 122, XY-Wing 102, XYZ-Wing 40, X-Chain 39,
  **XY-Chain nur 10**. Mindestmengen pro Unterart brauchen also viele Rätsel.
- Abdeckung laut Messung vom 19.12.: rund 98 % aller Rätsel im Pool.

Training von E11 auf der RTX 5090 (v4):

- Batch 32 mit Gradient Checkpointing, rund 15 GiB belegt, 2,5 s pro Schritt.
- Alle Auswertungen von E11 zusammen: rund 1,5 h (davon Vote5 0,74 h).

## Was gebaut werden muss

1. **v5-Set: gebaut** mit `evaluation/build_deduction_v5.py`, Ausgabe in
   `artifacts/datasets/deduction-v5/` (nicht in Git). Zahlen, Prüfungen und
   Befehle stehen im README-Eintrag vom 28.12.
   - `train-v5mix-path.v4think.jsonl`: vollständiges Set, bisher nur Zustände
     aus dem Lösungsweg der Engine. 0 Fehler, höchstens 798 Tokens.
   - **Noch offen:** Strict- und Lenient-Loop von E11 mit `--record-states` auf
     `collect-loop.jsonl` (1.000 neue Rätsel, GPU, grob 1 h). Danach
     `train-data --own-states <strict> --own-states <lenient> --name v5mix`
     und `verify`. Rund ein Viertel der Zeilen wird ersetzt, die Mischung
     bleibt gleich. Die vorhandenen E11-Läufe sind tabu: Sie stammen von den
     Benchmark-Rätseln.
2. **Stage 2b: gebaut** als `bench-isolated-2b.v4think.jsonl`: die 1.000 Zeilen
   von B2 unverändert, dann je 250 für Finned Fish, Wing und Chain. Ein Lauf
   liefert B2 und 2b.
3. **Loop-Statistik:** `evaluate_sudoku_loop.py` kennt in `STATE_FAMILIES`
   (Zeile 82) nur die Basis-Familien und ruft `easiest_family` in Zeile 372 ohne
   v5-Auswahl auf. Fortgeschrittene Zustände erscheinen deshalb als `none`. Als
   Option ergänzen, damit v4-Zahlen gleich bleiben.
4. **Sequence Packing (T6)**, optional. Die Loss-Maske muss danach geprüft
   werden, weil `AnswerOnlyLogitsTrainer` eigene Logik nutzt.
5. **Azure-Dateien:** Docker-Image, Job-YAMLs, Submit-Skript, `RUNBOOK.md`.

Checkpoints und Fortsetzen gibt es in `train_sudoku.py` schon (`--save-steps`,
`--resume`). Neu ist nur der dauerhafte Speicherort in Azure.

## Azure

**Vom Nutzer oder Admin zu klären:**

- **Lizenz von LFM3, vor dem ersten Job.** Die
  [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f382538cba9c99c6706a608e91c567c7b530b751/LICENSE)
  erlaubt Firmen mit mindestens 10 Mio. USD Jahresumsatz keine kommerzielle
  Nutzung. Als kommerziell gilt jede Nutzung für einen direkten oder indirekten
  geschäftlichen Vorteil. Das gilt auch für abgeleitete Modelle wie E11 und v5.
  Ob der geplante Lauf darunter fällt, muss die zuständige Stelle entscheiden.
  Ohne Freigabe: siehe „Ersatz für LFM3“.
- Freigabe für die Azure-Umgebung, Budgetalarm.
- Freigabe für LFM3: Das Modell lädt Code aus seinem Repository
  (`trust_remote_code`, feste Revision in `train_sudoku.py`).
- Workspace mit Rolle *AzureML Data Scientist* oder *Contributor*, Region.
- Ausgehender Zugriff auf PyPI, PyTorch und Hugging Face.
- **Quota:** Dedizierte GPU-Kerne stehen standardmäßig auf 0. Low-Priority-Kerne
  haben einen gemeinsamen Standardwert von 100 bis 3.000 über alle VM-Familien.
  Ein A100-Job braucht 24. Spot geht also vielleicht ohne Antrag; zuerst unter
  „Usage + quotas“ nachsehen.

**Job-Einstellungen:** `compute` weglassen, dann läuft der Job serverless. Dazu
`resources.instance_type: Standard_NC24ads_A100_v4` und
`queue_settings.job_tier: Spot`.

**Unterbrechungen:** Spot-Jobs können jederzeit abgebrochen werden. Checkpoints
deshalb in einen festen Datastore-Pfad schreiben, nicht in den Ausgabeordner
des einzelnen Jobs. Abbruch und Fortsetzen im Smoke-Test prüfen.

**Umgebung:** LFM3 braucht `transformers==5.20.0` aus
[requirements-lfm3.txt](../2026-12-deduction-v4/requirements-lfm3.txt), dazu TRL,
PEFT usw. aus [requirements-gpu.txt](../2026-12-deduction-v4/requirements-gpu.txt).
Mit torch 2.7 ist der Import-Shim aus
[setup_vast.sh](../2026-12-deduction-v4/setup_vast.sh) nötig, ab 2.8 laut
Kommentar dort nicht. `fla-core` und `causal-conv1d` wurden für Qwen installiert;
ob LFM3 ohne sie gleich schnell läuft, ist ungeprüft.

### Ersatz für LFM3

Falls LFM3 nicht erlaubt ist, kommt Qwen3.5-2B (Apache 2.0) infrage:

- **E10** nutzt wie E11 das Format `v4think` und kann das v5-Set unverändert
  verwenden. In v4 war es auf ganzen Rätseln schwächer: Strict@1 15/500 (E11:
  26), Lenient@4 245/500 (E11: 279).
- **E7** war etwas stärker als E10 (Strict@1 22/500), braucht aber das Format
  `v4`. Der Builder schreibt bisher nur `v4think`; die Antworten müssten neu
  formatiert werden, neue Rätsel sind nicht nötig.
- Beide Adapter bauen auf einem Warmstart-Adapter auf (`merged_base_adapter.json`)
  und fehlen im Release. Das Training dauerte in v4 länger als bei LFM3, und die
  schnellen Kernel (`fla-core`, `causal-conv1d`) werden gebraucht. Die eigenen
  Loop-Zustände müssten dann vom gewählten Qwen-Modell stammen.

### Preise

Öffentliche Azure-Listenpreise vom 28.12.2026, USD pro Stunde, Linux. Der
Firmentarif kann abweichen.

| VM | East US dediziert / Low Priority | West Europe dediziert / Low Priority |
|---|---|---|
| `NC24ads_A100_v4` (80 GB) | 3,67 / 0,74 | 4,78 / 0,96 |
| `NC40ads_H100_v5` | 6,98 / 1,40 | 9,08 / 1,82 |
| `NV36ads_A10_v5` (24 GB) | 3,20 / 0,64 | 4,16 / 0,83 |
| `NC4as_T4_v3` (16 GB, kein bf16) | 0,53 / 0,11 | 0,66 / 0,13 |

Empfehlung: A100 mit Low Priority. Die A10 kostet nur rund 13 % weniger und ist
voraussichtlich deutlich langsamer. Die T4 kann kein bf16.

### Kostenschätzung

Annahme: Die A100 ist so schnell wie die 5090. **Das ist nicht gemessen**; der
Smoke-Test muss es klären.

| Umfang | GPU-Stunden | Low Priority | Dediziert |
|---|---|---|---|
| Ein Arm: E11-Zustände sammeln (~1 h), 3.000 Schritte (2,1 h), Auswertung (1,5 h), Smoke-Test und Job-Starts (~1,4 h) | ~6 | ~4–6 $ | ~22–29 $ |
| Zusätzlich ein Kontroll-Arm | ~10 | ~7–10 $ | ~37–48 $ |

Dazu kommen Wiederholungen nach Abbrüchen sowie Registry und Speicher.

## Ablauf

1. Lizenz von LFM3 und offene Entscheidungen klären, dann `PLAN.md` mit Regeln vor dem Lauf schreiben.
2. Loop-Statistik lokal ergänzen und testen. Set und Stage 2b sind fertig.
3. Azure-Dateien bauen, Daten, LFM3-Gewichte und E11-Adapter hochladen.
4. Smoke-Test: Vorwärts- und Rückwärtslauf, 50 Schritte, Abbruch und Fortsetzen,
   Geschwindigkeit messen, Kosten neu berechnen. Danach Freigabe einholen.
5. E11-Zustände sammeln, herunterladen und den Trainingsdatensatz lokal fertig
   bauen. Erst danach steht das endgültige Set fest.
6. Training, ein Job pro GPU. Zwei Trainings auf einer Karte waren in v3 langsamer.
7. Auswertung mit denselben Einstellungen wie v4:
   - Stage 2: B1, B2 und B2b, B1 zusätzlich nach leeren Zellen
   - Stage 3: Strict (5 Versuche) und Lenient (4 Versuche)
   - Stage 4: Free und Vote5
8. Ergebnisse herunterladen, `RESULTS.md`, README, IDEAS und Site aktualisieren.

E11 muss B2b ebenfalls durchlaufen, sonst fehlt der Ausgangswert.

## Vergleichswerte von E11

| B1 | B2 | Strict@1 | Strict@5 | Lenient@4 | Free | Vote5 |
|---|---|---|---|---|---|---|
| 89,0 % | 57,9 % | 26/500 | 69/500 | 279/500 | 66/500 | 78/500 |

## Offene Entscheidungen

1. Kontroll-Arm mit gleich vielen Schritten auf frischen Rätseln, aber in der
   v4-Mischung? Empfohlen: Ohne ihn lässt sich nicht trennen, ob neue Daten oder bloß mehr Training geholfen
   haben. Er trennt aber nicht zwischen neuen Techniken und mehr Eröffnung.
2. Lernrate: 2e-4 und 4e-4 waren für einen Start ohne Vortraining gedacht. Beim
   Weitertrainieren von E11 sind 1e-4 und 2e-4 die sinnvolleren Kandidaten.

## Korrekturen zum bisherigen Chat

- „LFM3 braucht 9 GiB“ war falsch: Der Wert stammt von Qwen mit Batch 8.
- „Beyond 100“ im Diagramm ist kein eigener Test, sondern eine Spalte von B3.
- Checkpoint-Resume muss nicht gebaut werden, es ist vorhanden.
- Dass E11 bei Chains nahe 0 % liegt, wurde nie gemessen.

## Regeln und Orte

- Keine GPU-Jobs auf der lokalen RTX 4070 ohne Zustimmung. Kostenpflichtige
  Azure-Jobs und Commits ebenfalls erst nach Freigabe.
- E11-Adapter: `artifacts/checkpoints/deduction-v4/E11-lfm3-v4think`
  (nicht in Git). Zwischen-Checkpoints mit Optimizer liegen dort nicht.
- v4-Archiv: `downloads-v4/deduction-v4-results.tar.gz`.
- Tests vom Repo-Stammordner starten. `test_sudoku_advanced.py` braucht pytest,
  das in keiner Projektumgebung installiert ist. Am 28.12. liefen die Tests für
  Engine, fortgeschrittene Techniken, Antwortformat und Loop fehlerfrei.

Quellen: [Serverless Compute](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-use-serverless-compute),
[Quotas](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-manage-quotas),
[Azure Retail Prices API](https://prices.azure.com/api/retail/prices).
