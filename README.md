# ASL Live Captioning

Real-time American Sign Language to English captions from a laptop webcam.

The system recognizes 40 everyday conversational signs (plus a "no sign" state) from hand
and body landmarks, groups them into sentences, and rewrites each sentence as grammatical
English with a small language model (Qwen3) running locally.

AI 485 Capstone, University of Wisconsin–Eau Claire, fall 2026 — Meyah Whitman and Noah Sutherland.

| | |
|---|---|
| Vocabulary | 40 signs + `NOSIGN` (see `scripts/training/artifacts/vocab.json`) |
| Recognition accuracy | 86.7% ± 1.7% top-1 on ASL Citizen test signers never seen in training (3 runs); top-5 ≈ 98% |
| Translation | Qwen3 1.7B through Ollama, with example sentences picked for each input |
| Runs on | Any laptop CPU with a webcam; training ran on the UWEC BOSE cluster |

---

## How it works

```
webcam frame ─► MediaPipe Hand + Pose ─► 150 values per frame
            ─► last 2 s resampled to 48 frames (+ velocities) = 48 × 282
            ─► bidirectional GRU, every 0.2 s ─► probabilities for 41 classes
            ─► gloss decoder: confidence ≥ 0.6, same sign 3× in a row, no repeats
            ─► 1 s pause ends the sentence ─► Qwen3 (background thread) ─► English caption
```

Raw glosses appear on screen immediately; the English sentence replaces them when the
language model returns, so the video never waits for translation.

---

## Repository layout

```
ASL_ComputerVision/
├── requirements.txt
├── scripts/
│   ├── live_caption.py            live app: webcam → signs → captions
│   ├── caption_ui.py              caption window (caption bar, control panel, no-hands card)
│   ├── landmarks.py               shared MediaPipe extractor (150-value frame layout)
│   ├── extract_dataset.py         batch landmark extraction (sharded, resumable)
│   ├── extract_landmarks.sbatch   Slurm array job for extraction
│   ├── download_models.sh         downloads the MediaPipe .task files
│   ├── ncslgr_gloss_pairs.py      NCSLGR annotations → gloss/English pairs
│   ├── live_demo.py               webcam landmark viewer / recorder (debug tool)
│   ├── read_npz.py                draws extracted landmarks onto videos (debug tool)
│   ├── mediapipe.ipynb            early MediaPipe prototype (Sprint 2)
│   ├── captions/
│   │   ├── translate.py           glosses → English with Qwen3 (used by live_caption.py)
│   │   ├── seed_pairs.jsonl       58 hand-written example sentences
│   │   ├── test_sentences.jsonl   translation test set with reference English
│   │   ├── inspect_gloss_pairs.py analysis of the NCSLGR pairs vs. our vocabulary
│   │   └── gloss_coverage.json    output of inspect_gloss_pairs.py
│   ├── eval/
│   │   ├── check_accuracy.py      scores a live caption log against scripted sentences
│   │   └── accuracy_test_sentences.jsonl
│   ├── training/
│   │   ├── build_labels.py        ASL Citizen splits → labels.csv, vocab.json
│   │   ├── my_glosses.txt         the 40-sign vocabulary
│   │   ├── preprocess_landmarks.py  raw frames → 48 × 282 model input (+ augmentation)
│   │   ├── dataset.py             PyTorch dataset
│   │   ├── model.py               bidirectional GRU, checkpoint save/load
│   │   ├── data_utils.py          helpers for the scripts below
│   │   ├── check_preprocess.py    sanity checks before training
│   │   ├── train.py / train.sbatch  training (+ evaluation) as a Slurm job
│   │   ├── evaluate.py            test accuracy, per-gloss accuracy, confusion matrix
│   │   ├── make_nosign_clips.py   long no-sign recordings → NOSIGN training clips
│   │   └── artifacts/             labels.csv, labels_all.csv, vocab.json
│   └── verifymediapipe/
│       └── check_duplicate_hands.py  flags clips where both hand detections overlap
└── data/ncslgr/                   NCSLGR annotations and gloss_pairs.jsonl
```

**Not in Git** (see `.gitignore`): `.venv/`, `models/` (MediaPipe files and the trained
`best.pt`), `runs/`, `logs/`, and all datasets and extracted landmarks except `data/ncslgr/`.
The datasets and training runs live in the team folder on the BOSE cluster.

---

## Setup (Mac or Linux)

Requires Python 3.11 and a webcam.

```bash
git clone https://github.com/noahsutherland/ASL_ComputerVision.git
cd ASL_ComputerVision

# Python 3.11 environment (uv shown; python3.11 -m venv .venv works too)
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# MediaPipe model files → models/mediapipe/
bash scripts/download_models.sh
```

Copy the trained checkpoint into `models/best.pt` (it is not in Git):

```bash
mkdir -p models
rsync -avh <user>@bose.hpc.uwec.edu:<repo on cluster>/runs/<run name>/best.pt models/
```

On macOS, allow camera access for Terminal or VS Code under
**System Settings → Privacy & Security → Camera**.
Keep the project outside an iCloud-synced folder (such as `~/Documents` with
"Desktop & Documents" sync on); evicted files break the virtual environment.

### Translation (optional, recommended)

Install [Ollama](https://ollama.com), then:

```bash
ollama pull qwen3:1.7b
ollama serve            # if the Ollama app is not already running
```

Other models can be set with `ASL_LLM_MODEL` (for example `qwen3:4b-instruct`; plain
`qwen3:4b` only runs in thinking mode and is slow). `OLLAMA_HOST` changes the server address.
Without Ollama, captions still work: a simple rule-based sentence is shown instead.

---

## Run the live captions

```bash
# signs + English captions
python scripts/live_caption.py --ckpt models/best.pt \
    --translator scripts/captions/translate.py:gloss_to_english

# signs only (no language model)
python scripts/live_caption.py --ckpt models/best.pt

# run on a recorded video instead of the webcam
python scripts/live_caption.py --ckpt models/best.pt --video clip.mp4
```

| Key | Action |
|---|---|
| Space | Pause / resume translation |
| `c` | Clear captions |
| `+` / `-` | Caption size |
| `o` | Caption background opacity |
| `h` | Hide / show captions |
| `d` | Show / hide the model's top predictions |
| `k` | Show / hide the hand skeleton |
| `q` or Esc | Quit |

All controls are also clickable. Every finished sentence is appended to
`captions_log.jsonl` (glosses, top-3 guesses per gloss, English caption).

Useful options:

| Option | Default | Meaning |
|---|---|---|
| `--threshold` | 0.6 | minimum probability to accept a sign |
| `--stable` | 3 | same sign this many predictions in a row |
| `--window` | 2.0 | seconds of history the model sees |
| `--pause` | 1.0 | seconds without a sign that end a sentence |
| `--no-hands-timeout` | 6.0 | seconds before the "No hands detected" card (0 = never) |
| `--display-height` | 560 | window height in pixels |
| `--log` | `captions_log.jsonl` | where finished sentences are written |

### Try the translator on its own

```bash
python scripts/captions/translate.py MOTHER SICK
python scripts/captions/translate.py WANT1 WATER --show-prompt
python scripts/captions/translate.py --stats      # example pairs available (no Ollama needed)
```

### Measure live accuracy

Sign the sentences in `scripts/eval/accuracy_test_sentences.jsonl` in order, pausing
between them, with a separate log file:

```bash
python scripts/live_caption.py --ckpt models/best.pt --log logs/accuracy_run.jsonl \
    --translator scripts/captions/translate.py:gloss_to_english
python scripts/eval/check_accuracy.py logs/accuracy_run.jsonl
```

It reports sentence accuracy (every sign right) and sign accuracy.

---

## Retraining (BOSE cluster)

Run from the repository root with the environment active. Expected data layout:
`data/ASL_Citizen/videos/`, `data/ASL_Citizen/splits/`.

```bash
# 1. landmarks for every video (8-way Slurm array; resubmit to resume)
sbatch scripts/extract_landmarks.sbatch video data/ASL_Citizen/videos data/landmarks/asl_citizen

# 2. label index for the vocabulary in my_glosses.txt
python scripts/training/build_labels.py

# 3. no-sign clips (one person per split)
python scripts/training/make_nosign_clips.py \
    --npz data/landmarks/no_sign/<recording>.npz --participant NS --split train --stride 6

# 4. check, then train 3 seeds (each job also evaluates on the test split)
python scripts/training/check_preprocess.py
for s in 1 2 3; do
  sbatch scripts/training/train.sbatch gru_s$s --epochs 60 --patience 25 --seed $s
done
```

Results go to `runs/<run name>/`: `best.pt`, `history.csv` and `eval_test/`
(metrics, per-gloss accuracy, confusion matrix, per-clip predictions).
Pick the run with the best **validation** accuracy for the live app.

`build_labels.py` rewrites `labels.csv`, so run `make_nosign_clips.py` again afterwards.

To rebuild the translation examples from the NCSLGR annotations:

```bash
python scripts/ncslgr_gloss_pairs.py data/ncslgr/elanBUcorpus data/ncslgr/gloss_pairs.jsonl
```

---

## Results

| Model | Test top-1 (mean ± SD, 3 runs) |
|---|---|
| 40 signs | 86.9% ± 2.0% |
| 40 signs + NOSIGN (final) | 86.7% ± 1.7% |

507 test clips from ASL Citizen signers not seen in training; chance is 2.5%.
Most errors are between signs that start at the chin (THANK YOU, BAD and GOOD).

## Limitations

- 40-sign vocabulary; no fingerspelling.
- Signs need short pauses between them; a sign repeated twice in a row is captioned once.
- Face landmarks are not used, so facial grammar (questions, negation) is missed.
- The NOSIGN class was trained on one person.
- Captions appear in the app's own window; the planned browser extension was not built.

## Data and credits

- **ASL Citizen** (Microsoft Research): isolated-sign videos used for training and testing.
- **NCSLGR corpus** (Boston University, ASLLRP): gloss/English sentence pairs for the translator.
- **SignAlphaSet** (Mendeley Data, DOI 10.17632/8fmvr9m98w.3): landmarks extracted for a
  fingerspelling branch that was not completed.
- **MediaPipe** (Google) hand and pose landmark models; **Qwen3** (Alibaba) through **Ollama**.

Each dataset has its own license and citation; see its source before reuse.
