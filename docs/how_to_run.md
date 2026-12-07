# How to run

The videos and the extracted frames are in a public Google Drive folder:
https://drive.google.com/drive/folders/1A-P4sWg1ABs0jpPfIjUCrFYkYkOoqdgH

The notebooks download what they need from it, so no manual download is needed.

## A. Check the results (laptop, CPU, ~5 min)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook evaluate.ipynb
```

Run all cells. The notebook downloads the 6 videos (306 MB) into `train/` and `test/`, then:
- chooses the confidence threshold on the validation frames,
- computes the metrics per distance band,
- writes the distance plot, example frames and demo videos to `results/`.

It reads the predictions in `data/predictions/` (made in Colab), so no GPU is needed.

## B. Rebuild the labels (laptop, CPU, ~2 min)

Same environment; run all cells of `label_tracking.ipynb`. Starting from the raw SAM 3 boxes in `data/labels/sam3_raw/`, it:
- runs the tracking and cleanup,
- applies the human corrections from CVAT (`data/cvat/*/reviewed.xml`),
- writes the final labels to `data/labels/final/`. They are identical to the ones in the repo.

It also writes the CVAT tasks and label videos, which are not in the repo.

## C. The full pipeline (Google Colab, T4 GPU)

1. Upload `colab_pipeline.ipynb` to Colab and choose a **T4 GPU** runtime.
2. **For SAM 3** (only needed to redo the labelling, sections 4–10):
   - accept the model licence at https://huggingface.co/facebook/sam3,
   - add a Hugging Face token to Colab Secrets (key icon) as `HF_TOKEN`.
3. Run **Setup** (it mounts your Google Drive), then **Download**. It copies the videos and frames into `MyDrive/4law`.
4. Then either:
   - **Only train:** upload `data/labels/final/` from this repo to `MyDrive/4law/labels/final/`, then run Config and sections 11–13 (~35 min). The frames are already there, so SAM 3 is not needed.
   - **Everything:** run all sections in order. The labelling in section 10 takes ~1 h. Between section 10 and section 11, the laptop steps are needed:
     1. download `MyDrive/4law/labels/sam3_raw/` into `data/labels/sam3_raw/`,
     2. run `label_tracking.ipynb` (with the check in CVAT, if wanted),
     3. upload `data/labels/final/` to `MyDrive/4law/labels/final/`.
5. Training writes `MyDrive/4law/runs/tiny_p2/weights/best.pt` and `results.csv`. Predictions go to `MyDrive/4law/results/predictions_<val|eval>.json`.
   Copy them to `weights/` and `data/predictions/` to evaluate them with `evaluate.ipynb`.

Sections 4–9 (comparing the labelling models) also need the reference frames and the CVAT reference file. They are
documented in the notebook, but are not needed to reproduce the final labels or the model.
