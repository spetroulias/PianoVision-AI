# PianoVision
#The following text is AI generated.
Identify music being played on a piano using video frames, without using the audio.

## Run the demo

Open a terminal in the folder containing `run_pipeline.py`, using your Python environment on a desktop with a display. Install the dependencies once, then launch the demo:

```bash
python -m pip install -r requirements.txt
python run_pipeline.py
```

The demo uses seconds 15–30 of the bundled Clementi video and compares the detected notes with the included 20-recording MIDI library. Click the OpenCV window and press a key to advance past the keyboard map, transcription, and final prediction. Results are saved in `Data/runs/Sonatine_Op36/`. The demo video is the PianoVAM recording `2024-09-04_22-06-40`; see the dataset credit below.

To use another video, run `python run_pipeline.py "path/to/video.mp4"`. An explicit video or dataset recording ID starts at zero seconds by default. Use `--start` and `--duration` to select an excerpt.

## Team and responsibilities

| Team member | Module | Task |
|---|---|---|
| Stamatios Petroulias | Module 1 | Detect the keyboard and map its 88 keys to notes. |
| Nikolaos Efraim Sofikitis | Module 2 | Detect pressed keys and track their onset and duration. |
| Aikaterini Maria Tzioumari | Module 3 | Transcribe detected events into a musical sequence and evaluate note accuracy. |
| Anargyros Polyzos | Module 4 | Build the MIDI and sheet music libraries, match sequences and evaluate song recognition. |

## Project structure

- `Module_1_Petroulias/`: keyboard detection.
- `Module_2_Sofikitis/`: pressed-key detection and tracking.
- `Module_3_Tzioumari/`: musical transcription and noise simulation.
- `Module_4_Polyzos/`: note-event format, music libraries, matching and evaluation.
- `Data/`: dataset downloader, videos, MIDI files, keyboard maps, sheet music and reference libraries.
- `run_pipeline.py`: connects the four modules.
- `batch_pipeline.py`: evaluates all 20 dataset recordings.

## Reproduce the full evaluation

Download the dataset videos and evaluate all 20 recordings:

```bash
python Data/download_dataset.py
python batch_pipeline.py --refresh-geometry --output Data/runs/evaluation
```

To regenerate the included MIDI library from the reference files, run `python -m Module_4_Polyzos.cli build`. For one known recording ID, `--evaluate` compares the result with its reference MIDI and `--hybrid` also ranks the six visual-score references.

Each run saves the keyboard map, background image, detected note events, transcription, standardized note-event CSV and ranked results. DTW is the selected recognition method; the other rankings are retained for comparison. The batch run also saves `summary.json` with the aggregate results.

To rebuild the visual-score library from the included PDFs:

```bash
python -m Module_4_Polyzos.visual_score_library build Data/sheet_music/visual_manifest.json
```

PDF rendering requires PyMuPDF (`python -m pip install pymupdf`), Poppler, or the macOS Swift PDFKit renderer. The existing visual-score library can be used without installing a PDF renderer.

Module 4's optional experiments are grouped into two commands:

```bash
python -m Module_4_Polyzos.experiments --help
python -m Module_4_Polyzos.score_experiments --help
```

Dataset: [PianoVAM](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1) (CC BY-NC 4.0). Algorithm references are listed next to the relevant code to explain the techniques; these links do not imply that the implementations were copied from those sources. Sheet music sources are listed in `Data/sheet_music/score_sources.csv`.
