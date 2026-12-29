# Machining Assistant | Operator guide

Use this guide on the **Ubuntu computer that will run the model**. The first exercise uses a file supplied by the demo generator and the included CNN model. It works without a CNC machine, camera or training dataset.

| What would you like to do? | Start here | What you should see |
|---|---|---|
| Try the software for the first time | [Install](#install), then [run the first recording](#run-the-first-recording) | Two window results from a ten-second file |
| Analyze a recording from the shop | [Use a plant recording](#use-a-plant-recording) | A quality label for each complete five seconds |
| Build a dataset from audio, settings and ratings | [Build a dataset](#build-a-dataset) | A checked CSV with separate train, validation and test sources |
| Practice training or train on your recordings | [Train a model](#train-a-model) | A new model file called `best.pt` |
| Watch results appear as a file plays | [Stream audio](#stream-audio) | A new result about every five seconds |
| Listen to a live machine or a Mac microphone | [Stream audio](#stream-audio) | A saved audio recording and window results |
| Find the cause of an error | [Troubleshooting](#troubleshooting) | A check you can run before trying again |

**A few words you will see.** *Training* learns from examples that already have labels. *Inference* uses a trained model to predict a label for new audio. A *checkpoint* is a `.pt` file containing model weights. A *window* is the stretch of audio behind one prediction. This application uses five-second windows.

## Install

### 1. Find the right computer and folder

- **On an Ubuntu desktop**, open **Terminal** from the applications menu or press **Ctrl+Alt+T**. Use **Ctrl+Shift+V** to paste commands into the terminal.
- **From a laptop connected to an Ubuntu server**, open Terminal on your laptop. Run the SSH command your site administrator provided. Once the remote prompt appears, type the guide's commands there. The code, recordings and model file must be accessible on that server.
- **If your team already installed the project**, ask for the folder containing `main.py` and go straight to step 2. A server previously configured by your team may use `~/MachiningAssistant`.

**First installation from GitHub.** On the Ubuntu desktop, sign in to GitHub with your invited account, open the [private repository](https://github.com/LuckyAI-wb/machining-assistant), and choose **Code → Download ZIP**. In the Files app, open **Downloads**, right-click the ZIP, and choose **Extract Here**. Move the extracted folder containing `main.py` to **Home** and name it `machining-assistant`. For a terminal-only server, ask the site administrator to place the private checkout in your home folder and tell you its path.

### 2. Open the project in Terminal

For the folder you created under **Home**, run:

```bash
cd "$HOME/machining-assistant"
pwd
ls main.py models/cnn-quality-demo.pt
```

If the installed folder is named `MachiningAssistant`, use `cd "$HOME/MachiningAssistant"` for the first line. Linux distinguishes uppercase from lowercase. The last line should list **both files**. If it says `No such file or directory`, find `main.py` in Files, right-click in that folder and choose **Open in Terminal**, then run the `ls` line again.

Run the remaining blocks from this folder. Paste each entire block and press **Enter**. In a multi-line command, the `\` at the end of a line continues the same command. Wait for the prompt to return before running the next block.

### 3. Activate the Python environment

If `.venv` is already set up, run this block and continue to step 5.

```bash
source .venv/bin/activate
which python
```

The path printed by `which python` should end in `/.venv/bin/python`. Repeat these two commands after opening a new terminal. If `activate` is missing on a new installation, use the next step.

### 4. Set up Python once on a new Ubuntu 24.04 workstation

An administrator can run the two `sudo` commands for you. Ubuntu may ask for your workstation password. The terminal hides the characters as you type.

```bash
sudo apt update
sudo apt install -y python3.12-venv ffmpeg
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy==1.26.4
```

Choose **one** PyTorch installation. Use the CPU command for the first exercise if you are unsure which GPU the workstation has.

**CPU installation**

```bash
python -m pip install torch==2.2.2 \
  --index-url https://download.pytorch.org/whl/cpu
```

**NVIDIA GB10, ARM64 Ubuntu**

The project was tested with an NVIDIA driver supporting CUDA 13.0 and this PyTorch build. Run `nvidia-smi` to check the installed GPU and driver on that workstation.

```bash
python -m pip install torch==2.10.0+cu130 \
  --index-url https://download.pytorch.org/whl/cu130
```

Finish either installation with:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

### 5. Confirm the software is ready

```bash
python main.py --help
python -c "from device_support import resolve_device; print(resolve_device('auto'))"
ffprobe -version
```

The first command lists training and inference options. The second prints `cpu` or `cuda`, and either works for this guide. The last command prints the FFmpeg tools version, which you will use for live audio. On an existing installation, ask the administrator to install `ffmpeg` if that command is missing.

## Run the first recording

### 1. Make a sample recording

```bash
python tools/make_demo_input.py --output-dir demo_input
ls demo_input
```

You should see `audio_000000.wav` (the sound) and `contexts.json` (the CNC settings on the same timeline). The sound is generated locally. If you already generated these files, reuse them for the next step.

### 2. Predict quality using the included model

```bash
python main.py --mode infer --input-mode file \
  --model cnn --device auto \
  --checkpoint models/cnn-quality-demo.pt \
  --wav demo_input/audio_000000.wav \
  --context demo_input/contexts.json
```

`--model cnn` selects the CNN architecture. `--checkpoint` tells it which learned weights to use. `--wav` and `--context` identify the recording and its matching settings. The terminal prints `Checkpoint loaded successfully` and begins processing. File mode processes the complete recording without waiting for it to play.

### 3. Check and open your results

For the supplied demo, expect **two results** for **0–5 s** and **5–10 s**. The bundled model produced **Excellent** and **Deficient** respectively in our check. The generated signal changes in the right channel at 5 s; both adjustment settings remain at 100%.

Near the end, find the lines starting `Report:` and `Responses:`. They contain the exact file paths for your run. In Ubuntu **Files**, press **Ctrl+L**, paste a path and press **Enter**. If working entirely in the terminal, run the first line below, paste the path from `Responses:` when prompted, then run the second line to read the first record.

```bash
read -r -p 'Paste the Responses file path here: ' MA_RESPONSES
```

After entering the path, run:

```bash
head -n 1 "$MA_RESPONSES" | python -m json.tool
```

| File | What it contains |
|---|---|
| `responses.jsonl` | One line per complete window, with the time, quality class, context and recommendation fields |
| `report.json` | The model, device, recording duration, number of windows and any unused tail |

Each invocation creates a timestamped folder under `runs/inference/`. The timestamp lets you keep the outputs from a second run alongside the first.

## Read a result

```text
------------------------ Input Context -------------------------
Time window: 0.000–5.000 s
Material: Steel
Operation: Roughing
Strategy: Vortex
Tool: End mill | 12 mm diameter | 5 flutes
Current feed adjustment: 100%
Current spindle adjustment: 100%
---------------------- Prediction Results ----------------------
Predicted quality: Excellent
Recommended feed adjustment: Unavailable
Recommended spindle adjustment: Unavailable
```

The **current adjustments** describe the machine settings during the window. **100%** means the programmed value. The **recommended adjustments** show `Unavailable` because this release reserves those fields for a future model. The JSON represents each missing recommendation as `null`.

The five demonstration labels run from **Non-conforming**, **Deficient**, **Conforming**, **Good** to **Excellent**. The demo CNN learned grades created by adding different amounts of synthetic interference. For use as production quality grades, the site needs a model validated against recorded inspection results. The bundled model predicts from audio. It can display supplied context and use material for routing. A model trained with `--with-context` also uses the CNC fields to compute its prediction.

## Use a plant recording

1. Place an authorized WAV on the Ubuntu machine. For example, create a folder under the project and copy a recording into it using the Files app.

   ```bash
   mkdir -p plant_input
   ```

2. Name your copy `recording.wav` in `plant_input`. Check the file format with the following command.

   ```bash
   ffprobe -v error -select_streams a:0 \
     -show_entries stream=codec_name,sample_rate,channels:format=duration \
     -of default=noprint_wrappers=1 plant_input/recording.wav
   ```

   Expect `pcm_s16le`, `44100`, `2` and a duration of at least five seconds. The classifier expects signed 16-bit stereo PCM. Ask the site team which physical signal is assigned to each channel. A 21.5-second file produces four windows and a 1.5-second unused tail.

3. If the site supplied a matching CNC context file, place it alongside the WAV as `plant_input/contexts.json`. Run:

   ```bash
   python main.py --mode infer --input-mode file \
     --model cnn --device auto \
     --checkpoint models/cnn-quality-demo.pt \
     --wav plant_input/recording.wav \
     --context plant_input/contexts.json
   ```

   **If you have only the WAV**, use this complete command with the bundled audio-only CNN:

   ```bash
   python main.py --mode infer --input-mode file --model cnn \
     --checkpoint models/cnn-quality-demo.pt --wav plant_input/recording.wav
   ```

   A checkpoint trained to use context requires the matching context input. A site LSTM checkpoint uses `--model lstm` and its own file path. The [training chapter](#train-a-model) gives a complete example using weights you train yourself.

4. Read the `Input Context` and `Prediction Results` blocks for each window. If settings appear missing, check the context belongs to this recording. In a native recording folder, `audio_000000.wav` is paired automatically with `contexts.json` or an older `metadata.json`. A matching `events.json` can supply timed adjustment changes. For an excerpt, timestamps must refer to the start of **that excerpt**. The generated `demo_input/contexts.json` shows the timeline format.

| Display | What it means |
|---|---|
| A percentage followed by `outside model range` | The recorded setting is displayed. The current context encoder masks values outside 70–150%. |
| `Changed during this window` | The setting changed inside the five seconds. A change at exactly 5.000 s belongs to the next window. |
| `Partially recorded` | Some of the window lacks a setting. |
| `Unavailable` in a current context field | The recording has no usable value for that field in this window. |

## Build a dataset

A dataset connects **one audio window**, **one target label** and **one source recording**. In this chapter you will make all three, see where each value comes from, and check the result before training. Run the steps in your Ubuntu project folder with `.venv` active. Allow approximately 2 GB of free space if you will also complete the training and resume exercises.

### 1. Create a practice recording batch

```bash
python tools/make_training_example.py --annotated --output-dir dataset_practice
```

Expect `Created three synthetic twelve-second recordings with fictional grades 2 and 4.` If you already created this **annotated** practice batch, use it again. The generator requires a new output directory. In Ubuntu Files open `dataset_practice`, then `raw`. The first recording has this layout. The other two recording folders contain the same four filenames.

```text
dataset_practice/
  source_splits.csv
  raw/
    practice_train/
      audio_000000.wav
      metadata.json
      contexts.json
      events.json
    practice_val/
    practice_test/
```

| File | What an operator puts there |
|---|---|
| `audio_000000.wav` | One continuous stereo recording. The required format is 44,100 Hz, 16-bit uncompressed PCM, two channels. Keep the approved sensor order. |
| `metadata.json` | Recording identity and, for an excerpt, the parent recording. A complete original can use `{}` when no richer recording export is available. |
| `contexts.json` | Machine settings on the WAV timeline, such as material, tool, operation and the two adjustments. Older exports can instead include a `Context` object inside `metadata.json`. |
| `events.json` | Time-stamped machine states and quality scores for recorded-grade training. Scores for plant work must come from an agreed inspection or operator annotation. |
| `source_splits.csv` | One row per recording folder. It tells the builder which independent recordings belong to training, validation and test. |

### 2. See how a rating is attached to sound

Open `dataset_practice/raw/practice_train/events.json` in Text Editor. The practice timeline is equivalent to the abbreviated example below. `timestamp_seconds` is elapsed time from the start of this WAV. The example values are fictional so you can test both training targets.

```json
{
  "schema_version": 1,
  "time_reference": "wav_seconds",
  "annotations": [
    {"timestamp_seconds": 0, "machine_state": "machining", "quality": 2},
    {"timestamp_seconds": 5, "machine_state": "machining", "quality": 4}
  ]
}
```

This produces the following entries for the 12-second training recording:

| WAV time | What is saved | Recorded target |
|---|---|---|
| 0 to just before 5 s | First complete five-second window | `2` |
| 5 to just before 10 s | Second complete window | `4` |
| 10 to 12 s | A two-second tail, stored separately | Excluded from training |

A value remains in effect until a subsequent valid annotation changes it. Leaving a score blank in a later event does not clear an earlier score. If a grade applies only to a short interval, use a correctly timed and source-linked clip for that interval. An event at exactly 5.000 seconds belongs to the second window. If two different scores fall inside a window, `quality_status` becomes `mixed`. The recorded-grade loader selects original windows where `machine_state` is `machining` and both state and quality are `annotated_constant` throughout. For an inspection covering a whole part, have the process team identify the interval it applies to before assigning that score to the audio. Missing grades should stay missing.

### 3. Assign the original sources before cutting the audio

Open `dataset_practice/source_splits.csv`. `recording_id` must match the name of the recording folder. `source_recording_id` identifies the original capture. The exercise deliberately uses three different signals, one per split.

```csv
recording_id,source_recording_id,split
practice_train,practice_train,train
practice_val,practice_val,val
practice_test,practice_test,test
```

**Train** teaches the model. **Val** selects the checkpoint. **Test** evaluates that checkpoint on separate sources. For production, collect multiple independent sources with relevant grades in each split. All clips and synthetic variants from a given original must stay in the same active split. Use `exclude` to keep a recording outside those three sets. The split table must already contain a `train`, a `val` and a `test` assignment before the first build.

### 4. Preview, then build the files

Run this preview. It reads the recordings and source table and prints the expected counts.

```bash
python Dataset/Preprocessing/prepare_dataset.py \
  --data-dir dataset_practice/raw \
  --split-csv dataset_practice/source_splits.csv \
  --output-dir dataset_practice/prepared \
  --pointer dataset_practice/current_dataset.json --dry-run
```

**Success check.** Look for 3 recordings, 2 base windows in each of `train`, `val` and `test`, and 3 short tails. Now build them:

```bash
python Dataset/Preprocessing/prepare_dataset.py \
  --data-dir dataset_practice/raw \
  --split-csv dataset_practice/source_splits.csv \
  --output-dir dataset_practice/prepared \
  --pointer dataset_practice/current_dataset.json
```

The `CSV:` line gives the absolute path to the new `samples.csv`. `prepared` is the generated folder. `raw` holds the originals. The separate pointer keeps this exercise inside `dataset_practice`. Each full window contains 220,500 stereo frames, with no overlap. Each short tail stays with its own recording. A successful rebuild replaces `prepared`. Archive that whole folder and its matching source table before rebuilding if you need the exact version for an older checkpoint.

### 5. Choose the CSV that answers your question

| File under `prepared` | Rows in this exercise | When to use it |
|---|---|---|
| `samples.csv` | **30** | Five synthetic classes per base window. Use it for software demonstrations and the next training exercise. |
| `segments.csv` | **6** | One row per original complete window. Use its recorded `quality_score` and state for recorded-grade training. |
| `tails.csv` and `tails/` | **3** | Identify and listen to short leftovers. The three exercise tails are two seconds each. |
| `recording_splits.csv` and `recipe_used.json` | Build snapshots | Recover the source assignments and synthetic label recipe used for this build. |

For the first training window, the `segments.csv` row points to `train/Excellent/practice_train/segment_0000.wav`; its **recorded score is 2**. The `Excellent` folder holds the original, unmodified waveform. In `samples.csv`, that original carries the demonstration label `Excellent`. Four copies with increasing 1 kHz interference on the right channel carry `Good`, `Conforming`, `Deficient` and `Non-conforming`. The amplitude reference is calculated from training windows. These five generated labels and a shop's inspection scores have different meanings.

To inspect a row, open the CSV in LibreOffice Calc (UTF-8, comma separator). Find `recording_id`, `source_recording_id`, `split`, `start_seconds`, `end_seconds_exclusive` and `wav_file`. WAV paths start at the **prepared folder**. `samples.csv` also includes `label` and `label_index`; `segments.csv` includes `machine_state`, `quality_score` and their annotation statuses.

### 6. Check the dataset before training

```bash
python tools/check_dataset.py --data-dir dataset_practice/prepared --target demo
python tools/check_dataset.py --data-dir dataset_practice/prepared --target recorded
```

The checker uses the training readers, checks referenced WAV paths and verifies that the active source IDs are disjoint. Look for:

| Target | Train | Val | Test | Success line |
|---|---:|---:|---:|---|
| `demo` | 10 | 10 | 10 | `Ready for demo training: 30 indexed samples.` |
| `recorded` | 2 | 2 | 2 | `Ready for recorded training: 6 indexed samples.` |

Each recorded split has one practice example of grade 2 and one of grade 4. This verifies the format and the loader. Use independent inspections to establish real labels and assess production performance. You can now continue to [Train a model](#train-a-model).

### 7. Build a plant dataset using the same workflow

1. In Ubuntu Files, create `plant_training/raw` under the project. Give each recording its **own direct folder**, for example `cut_01`, `cut_02`, `cut_03`. Copy the recording files into those folders. For a live session saved by this module, take a **copy** of `audio.wav`, name the copy `audio_000000.wav`, add its metadata, and obtain aligned settings and inspection annotations from the site. Keep the source session available.
   To create the example folders from the terminal, run:

   ```bash
   mkdir -p plant_training/raw/cut_01 plant_training/raw/cut_02 plant_training/raw/cut_03
   ```

   Open the generated practice file `contexts.json` for a template. For facility data, enter the measured settings and their time on the recording clock. This excerpt shows one complete starting snapshot. `FeedRate` and `SpindleSpeed` hold the *current* programmed overrides as percentages. Missing observations can be left empty or null.

   ```json
   {
     "schema_version": 1,
     "time_reference": "wav_seconds",
     "contexts": [{
       "timestamp_seconds": 0,
       "context": {
         "PartMaterial": "Steel", "Operation": "Roughing", "Strategy": "Vortex",
         "Tool": {"Type": "End mill", "DiameterMm": 12, "Flutes": 5},
         "Parameters": {
           "FeedRate": {"AdjustmentPercent": 100},
           "SpindleSpeed": {"AdjustmentPercent": 100}
         }
       }
     }]
   }
   ```

2. For a clip cut from a longer job, keep the parent identity in the clip's `metadata.json`. For example, `{"SourceRecording":{"Folder":"job_A","StartSeconds":30}}` means that the clip begins 30 seconds into original `job_A`. The last folder name gives the source ID. The clip's `events.json` and `contexts.json` still use times relative to **the clip**. A recording with unresolved `playback.json` audio offset needs alignment before its events can be used.
3. Save `plant_training/source_splits.csv` as plain text with the header shown in step 3. For three independent recordings named `cut_01`, `cut_02`, `cut_03`, use those names in both ID columns and assign one each to `train`, `val`, `test`. If two folders are excerpts from `job_A`, both rows must use `job_A` as their source and share a split. The validation and test examples must then come from other originals.
   For the three independent originals above, the complete file is:

   ```csv
   recording_id,source_recording_id,split
   cut_01,cut_01,train
   cut_02,cut_02,val
   cut_03,cut_03,test
   ```

4. Check the WAV format and preview the assignments. For the sample folder above you can use the following block:

```bash
ffprobe -v error -select_streams a:0 \
  -show_entries stream=codec_name,sample_rate,channels:format=duration \
  -of default=noprint_wrappers=1 plant_training/raw/cut_01/audio_000000.wav

python Dataset/Preprocessing/prepare_dataset.py \
  --data-dir plant_training/raw --split-csv plant_training/source_splits.csv \
  --output-dir plant_training/prepared --pointer plant_training/current_dataset.json \
  --dry-run
```

5. Confirm the preview counts, then build and check the intended training target:

```bash
python Dataset/Preprocessing/prepare_dataset.py \
  --data-dir plant_training/raw --split-csv plant_training/source_splits.csv \
  --output-dir plant_training/prepared --pointer plant_training/current_dataset.json

python tools/check_dataset.py --data-dir plant_training/prepared --target recorded
```

For another delivery, finish copying the new recordings first and update the source table when a new source is intended for validation or test. An additional clip of a known source inherits its split. An entirely new, unlisted source defaults to training. A successful build writes the resolved assignments back to the source CSV. Keep inspection corrections in the raw `events.json`. For manual edits to **synthetic** targets, the rebuild reads the split-specific CSVs; edits made only to `samples.csv` can be replaced.

| If a check fails | What to do |
|---|---|
| Missing recording or source mismatch | Compare the folder name and `metadata.json` parent source to the two IDs in the split table. Preserve assignment rows for recordings present in the batch. |
| Empty split or source listed in two splits | Assign separate original sources to train, val and test, then repeat the preview. |
| Unsupported WAV layout | Put one `audio_000000.wav` and one `metadata.json` in each direct recording folder. Verify `pcm_s16le`, `44100`, two channels. |
| No eligible recorded grades | Check annotation times and `machining` states. Provide at least two training grades and eligible windows in validation and test whose grades also occur in training. |

## Train a model

First complete [Build a dataset](#build-a-dataset). The following commands use the `dataset_practice/prepared` folder created in that chapter. Use the same terminal in the project folder with `(.venv)` active.

### 1. Train the CNN once

An **epoch** is one pass through the training examples. Start with one epoch to check that the entire process works.

```bash
python main.py --mode train --task classification --model cnn \
  --csv dataset_practice/prepared/samples.csv \
  --epochs 1 --device auto --output-dir dataset_practice/runs
```

Watch for `Device: cpu` or `Device: cuda`, then `Train`, `Validation` and `Test` in the output. `auto` checks CUDA and uses CPU when needed. The last epoch always gets evaluated. On a longer run the default interval is 20 epochs. The program writes each run into a new timestamped folder.

Find the **`Output:` line at the start of this CNN run**. Copy just the path after `Output:`. It ends in `/classification/cnn`. Run the following line by itself. When prompted, paste the copied path without extra quotation marks and press Enter.

```bash
read -r -p 'Paste the CNN Output folder path: ' CNN_RUN
```

Check the saved files:

```bash
ls "$CNN_RUN/best.pt" "$CNN_RUN/last.pt" "$CNN_RUN/final.pt"
```

| File | Choose it when… |
|---|---|
| `best.pt` | You want to make predictions or run the held-out test. The trainer selected this epoch using validation macro F1. |
| `last.pt` | You want to continue from the last completed epoch, with the optimizer and training state. |
| `final.pt` | You need the weights at the final completed epoch. |

`CNN_RUN` lasts for this terminal session. In a new terminal, activate the environment and repeat the `read` line. To locate previous checkpoints, run `find dataset_practice/runs -name best.pt -print` and use the folder containing the desired file.

### 2. Test the checkpoint and use it on a WAV

Keep the same terminal open. Run the independent test:

```bash
python Validation/verify_classification.py --model cnn \
  --checkpoint "$CNN_RUN/best.pt" \
  --output-dir "$CNN_RUN/held_out_check"
```

Look for test **ACC** (fraction of correct labels), **P**, **R** and **F1** (precision, recall and F1 averaged across classes). `File/stream labels agree: True` confirms the two input methods agreed on the test set. In `held_out_check`, open `test_predictions.csv` for each example, or `verification.json` for the summary. Choose a new output folder if you repeat this test. The tiny exercise and its synthetic grades demonstrate the mechanics of training; assess plant accuracy with independent inspection grades from production sources.

To make a prediction with the CNN **you just trained**, run:

```bash
python main.py --mode infer --input-mode file --model cnn \
  --checkpoint "$CNN_RUN/best.pt" \
  --wav dataset_practice/raw/practice_test/audio_000000.wav \
  --output-dir dataset_practice/predictions
```

For the annotated practice batch, expect two results covering 0–5 and 5–10 seconds, plus a reported two-second tail. This one-epoch checkpoint can give a different label from the bundled demo CNN. The terminal prints the full paths to `responses.jsonl` and `report.json`.

### 3. Try the LSTM or continue training

To train the other model on the same examples, run:

```bash
python main.py --mode train --task classification --model lstm \
  --csv dataset_practice/prepared/samples.csv \
  --epochs 1 --device auto --output-dir dataset_practice/runs
```

Copy the LSTM run's own `Output:` folder path. Run the first command on its own and paste the path when prompted. Then run the evaluation and prediction commands.

```bash
read -r -p 'Paste the LSTM Output folder path: ' LSTM_RUN
```

```bash
python Validation/verify_classification.py --model lstm \
  --checkpoint "$LSTM_RUN/best.pt" --output-dir "$LSTM_RUN/held_out_check"

python main.py --mode infer --input-mode file --model lstm \
  --checkpoint "$LSTM_RUN/best.pt" \
  --wav dataset_practice/raw/practice_test/audio_000000.wav \
  --output-dir dataset_practice/predictions
```

To practice **resuming** the CNN from epoch 1 to epoch 2, run:

```bash
python main.py --mode train --task classification --model cnn \
  --resume "$CNN_RUN/last.pt" --epochs 2 \
  --output-dir dataset_practice/runs
```

`--epochs 2` sets a total of two completed epochs. Resume writes another timestamped run and prints its new `Output:` directory. Use that directory for subsequent tests. For longer jobs use `Ctrl+C` to interrupt, then resume from a `last.pt` saved after a completed epoch. Keep the matching prepared WAVs, assignments and labels available at their training paths.

### 4. Switch from practice signals to inspection grades

After the recorded target check succeeds, train with `segments.csv`. Set the context root to the original recording folders for a fused model. The appropriate quality-score mapping for a plant dataset is agreed with the process team.

```bash
python main.py --mode train --task classification --model cnn \
  --with-context --context-data-dir plant_training/raw \
  --quality-target recorded --csv plant_training/prepared/segments.csv \
  --epochs 1 --device auto --output-dir plant_training/runs
```

Use `--model lstm` for the LSTM. Once a one-epoch check succeeds, start a new run with the desired epoch count or resume a matching run from `last.pt`. The recorded-grade classifier reports the recorded grade values as class names.

## Stream audio

Start with the WAV replay below. It lets you practice watching windows arrive and finding the results. For live audio, you also need a **sender** (a machine monitor, network encoder or Mac) and a **receiver** (the Ubuntu workstation running `main.py`). The sender publishes an RTSP address. The receiver opens that address over the plant network.

### 1. Practice streaming a file on Ubuntu

Use the terminal and generated files from **Run the first recording**. Paste this block and press **Enter**.

```bash
python main.py --mode infer --input-mode stream \
  --model cnn --device auto \
  --checkpoint models/cnn-quality-demo.pt \
  --wav demo_input/audio_000000.wav \
  --context demo_input/contexts.json --chunk-ms 20
```

**What you should see.** The program feeds the recording into the model a little at a time. Every 20 milliseconds it receives another piece. After five seconds of audio it prints the first result. The practice file gives two results, `Excellent` at 0–5 seconds and `Deficient` at 5–10 seconds. Look for the report and responses under `runs/inference/` in the folder printed at the end. Adding `--no-realtime` to this command lets you repeat the same file check without waiting for the clock.

### 2. Get the live address from the sender

**Existing plant source.** Ask the site technician for the full RTSP address, any reader credentials, confirmation that RTSP over TCP is enabled, and which two physical signals the first audio track carries. A camera may have several tracks. The current receiver reads the **first audio track**. An address often looks like `rtsp://HOST:8554/audio`. The host, port and path for your equipment may differ. Use the complete address supplied by the technician, including the path.

**Optional Mac sender.** For a connection test using a microphone, the repository includes a sender for Apple Silicon Macs running macOS 13 or later. These steps run on the **Mac**, with its own copy of this repository.

1. In Mac Terminal, open the repository folder and run `bash AudioRTSP-Mac/Instalar.command`. If you need help finding the folder, type `cd ` (including the space), drag the folder from Finder into Terminal, then press **Return**. The installer uses Homebrew to install FFmpeg and MediaMTX, builds the app and opens it. If prompted to install Homebrew or Apple Command Line Tools, complete that installation and run the command again.
2. Allow microphone access when the app opens. In **Entrada de áudio**, select your input. **Atualizar entradas** refreshes the list. Choose **Estéreo** under **Canais** for a stereo source. A built-in microphone is useful for a connection test. For a machining run, check the physical wiring and channel assignments with the site technician.
3. Leave **Porta RTSP** at `8554` unless the site uses another port. If the site requires authentication, select **Exigir utilizador e palavra-passe** and enter the reader username and password. Click **Iniciar transmissão**. Wait for **A transmitir** (transmitting).
4. Copy the address shown under **Ligação RTSP**. The app shows the Mac's address and `/audio` path. When authentication is enabled, the reader URL must also include the reader credentials, in the form `rtsp://USER:PASSWORD@HOST:PORT/audio`. Ask for an already URL-encoded reader URL if credentials contain special characters such as `@`. Use the Mac's reachable network address on Ubuntu. `127.0.0.1` and `localhost` refer to the computer on which the receiver runs. If the Mac has several network interfaces, check its active address under **System Settings → Network**. Keep the sender open and the Mac awake.

### 3. Check that Ubuntu can read the audio

Return to **Ubuntu**. Open a Bash terminal in the repository folder and activate `.venv`. Run the following in that same terminal. Paste the actual address at the prompt and press **Enter**. Characters stay hidden as you type. Keep using this terminal for the next step so it remembers `MA_RTSP_URL`.

```bash
read -rsp 'Paste the full RTSP reader address, then press Enter: ' MA_RTSP_URL; echo
```

Once your Ubuntu prompt returns, paste this next block:

```bash
ffprobe -v error -rtsp_transport tcp -timeout 5000000 \
  -select_streams a:0 -show_entries stream=codec_name,sample_rate,channels \
  -of default=noprint_wrappers=1 "$MA_RTSP_URL"
```

A working stereo AAC sender might show `codec_name=aac`, `sample_rate=48000`, `channels=2`. The timeout here is five seconds for socket I/O. Empty output means the probe found no audio stream to describe. The receiver converts the audio track to 44,100 Hz stereo PCM. A track reporting `channels=2` confirms the digital layout. The technician can confirm which channel carries the ambient sound and which carries the spindle signal.

### 4. Receive a short live session

Once the probe shows the expected audio, run this on **Ubuntu**.

```bash
python main.py --mode infer --input-mode rtsp \
  --model cnn --device auto \
  --checkpoint models/cnn-quality-demo.pt \
  --rtsp-url "$MA_RTSP_URL" --duration 15 --timeout 10
```

The first window appears after the receiver has collected five seconds of decoded audio. After 15 seconds of received signal you should see **three complete windows**. Connecting and buffering can add time before the first window. The live receiver accepts audio from the RTSP source. Synchronized material, tool, feed and spindle metadata from a plant CNC are a separate integration; these fields can show `Unknown` or `Unavailable` during this test. Use the supplied audio-only CNN checkpoint here.

**For continuous monitoring**, run the same command with `--duration 15` removed. Press **Ctrl+C** in the Ubuntu terminal when finished, then wait for the output paths and shell prompt. On the Mac sender click **Parar** to stop publishing. After the last test you can run `unset MA_RTSP_URL` to clear the address from the current shell.

### 5. Find the live recording and results

Each live run has a new folder under `RTSP_Recordings/`. The command prints its exact location. Open **Files** on Ubuntu and navigate there. For one stream you will find a timestamped folder, then `classification/cnn/`.

| File | What to check |
|---|---|
| `audio.wav` | Play it to check the captured sound. It contains the decoded model input at 44,100 Hz. It is created when audio first arrives. |
| `responses.jsonl` | Each line describes one complete five-second window. A 15-second run normally has three lines. |
| `report.json` | Open with Text Editor. Check `stop_reason`, `emitted_windows` and `trailing_frames`. `duration` means the requested signal length was reached, `interrupted` means a controlled stop, and `error` includes a diagnostic message. |

### If the live test stalls

| What you see | Next check |
|---|---|
| `ffprobe: command not found` | On Ubuntu, install the `ffmpeg` package from the installation section, then repeat step 3. |
| `401 Unauthorized` | Ask for the full reader URL, verify the reader credentials, then repeat the hidden URL prompt. |
| `Connection refused`, `404` or a timeout | Verify the sender says it is publishing, check the IP, port and path, and have site IT confirm the receiver can reach that port over TCP on the plant network. |
| Probe shows no audio or a single channel | Ask the technician to enable/select the intended audio track and confirm how both physical inputs reach the encoder. |
| Report shows zero windows | Check `input_duration_s`. If below 5, run again with the sender active longer. If zero, inspect `error` and repeat the probe. |
| Audio arrives but the context-trained checkpoint fails | Use the bundled audio-only checkpoint for this RTSP input. For audio plus synchronized CNC context, use a WAV and its sidecar in file or replay mode. |

**Optional, after a single stream works.** For multiple machines, use the structure in `Integration/rtsp_streams.example.json`. To try two audio-only CNN streams, copy this example to a *local* config, give each entry a unique `name` and actual `url`, set each `model` to `cnn` and `checkpoint` to `../models/cnn-quality-demo.pt` if storing the config in `Integration/`. A config's checkpoint paths are relative to that config. For instance, with `Integration/rtsp_streams.local.json`, run `python main.py --mode infer --input-mode rtsp --rtsp-config Integration/rtsp_streams.local.json --duration 15`. Results are grouped by stream name beneath the printed `multi_stream` directory. Keep any config containing reader credentials on the workstation.

## Troubleshooting

Use the first symptom that matches what you see. After making the change, repeat just the step that failed.

| What you see | Check this first |
|---|---|
| `python: command not found` or `No module named torch` | Go to the project folder, run `source .venv/bin/activate`, then `which python`. On a new machine, finish [Install](#install). |
| `can't open file ... main.py` | Run `pwd` and `ls main.py`. Open a terminal in the folder containing `main.py`. |
| `Checkpoint file not found` | Run `ls models/cnn-quality-demo.pt` for the supplied CNN, or `ls "$CNN_RUN/best.pt"` for the CNN you trained. Check capital letters and wrap paths with spaces in double quotes. |
| Demo generator says the folder or files already exist | Use the files you generated earlier or choose a fresh practice folder. |
| No complete window in the report | Check the WAV duration or the live audio connection. The model needs five complete seconds of audio before its first result. |
| `Expected 44100 Hz, stereo, uncompressed PCM16 WAV` | Run the `ffprobe` command in [Use a plant recording](#use-a-plant-recording), then request an export in the specified format. |
| Saved model family differs | Pair a CNN checkpoint with `--model cnn` and an LSTM checkpoint with `--model lstm`. |
| `CUDA device check failed` | Run `nvidia-smi` and confirm the virtual environment is active. For a CPU run use `--device cpu`; `--device auto` will check and select a usable device. |
| Current CNC fields show `Unavailable` | For a WAV, check that `--context` points to the right source and uses the same clock. A live audio-only connection supplies no CNC context. |
| Training reports missing splits or grades | Inspect `source_splits.csv` and the annotations for the original sources. Prepare the dataset again once train, validation and test contain the required examples. |

When asking your technical team for help, send the command with any stream address or password removed, the last lines of the error, and the `report.json` if one was written. It is usually helpful to say which workstation, model and input mode you selected.

## Engineering handoff

The operator workflows above run locally on the receiving workstation. For integration with the company's C# Machining Monitor, the repository contains a [draft gRPC contract](../Integration/proto/machining_analysis_v1.proto). A live integration needs a Python service implementation, a matching C# client, and a common time reference for audio and CNC events. Machine Manager is responsible for decisions about adjustments, alerts or stops.
