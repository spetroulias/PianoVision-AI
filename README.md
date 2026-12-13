# PianoVision
#The following text is AI generated.
Identify music being played on a piano using video frames, without using the audio.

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

## How to run

Run the following commands from the project directory.

1. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

2. If the dataset is missing, download it:

   ```bash
   python Data/download_dataset.py
   ```

3. If the MIDI library is missing, build it:

   ```bash
   python -m Module_4_Polyzos.cli build
   ```

4. Run a 15-second excerpt of Sonatine Op. 36 through the complete visual pipeline:

   ```bash
   python run_pipeline.py Data/demo/Sonatine_Op36.mp4 --start 15 --duration 15
   ```

   If the named demo video is missing, copy `Data/videos/2024-09-04_22-06-40.mp4` to `Data/demo/Sonatine_Op36.mp4`, or pass the original video path directly. You can also pass the path to another MP4 file. The four stages are shown in OpenCV windows and the terminal. The final screen displays the predicted song and top three matches. Press `q` during the video to stop the excerpt early. Results are saved in `Data/runs/<video filename>` unless an output folder is specified.

   The keyboard map, transcription and final prediction remain visible until you press a key while the OpenCV window is active.

   For a known dataset recording ID, use `--evaluate` to compare against the reference MIDI after recognition, and `--hybrid` to include the six available visual-score references in a separate ranking. Other recording IDs are listed in `Data/dataset_config.json`.

## Evaluation

```bash
python batch_pipeline.py --refresh-geometry --output Data/runs/evaluation
```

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
