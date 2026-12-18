# From Pixels to Language: CUB-200-2011 classification, colourisation and captioning

CSE485/CSE488 Deep Learning final project on CUB-200-2011 (200 bird species, 5,994 training / 5,794 test
images, 10 descriptions per image).

- **Milestone 1:** EDA (Task 1.1) and image classification and encoder training (Task 1.2). We train a CNN
  encoder **from scratch** as a baseline, apply **transfer learning** with ImageNet-pretrained ResNet-18 and
  EfficientNet-B0, tune hyperparameters with **grid and random search**, track every run with **MLflow**,
  explain predictions with **Grad-CAM**, compare scratch vs pretrained, and **benchmark** against published
  results.
- **Milestone 2:** **image colourisation** (Task 2.1) with a U-Net built on our trained encoder, and
  **image captioning** (Task 2.2) with the encoder frozen and LSTM, GRU and attention decoders. Both are
  benchmarked against open-source models (Zhang et al. ECCV16, BLIP), and an **end-to-end demo** gives the
  species, a colourised copy and a caption for any photo.

All models use **224×224** inputs. Everything runs through one CLI.

---

## 1. Setup

Python 3.10–3.12. From the project root (the folder containing `src/`):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.cli check
```

On Linux/macOS use `.venv/bin/python`. For an NVIDIA GPU, first install the CUDA build of `torch` and
`torchvision` from <https://pytorch.org/get-started/locally/>. Training is meant for a GPU: use
[`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) on a free Colab T4. The CUB dataset (~1.1 GB)
downloads automatically from Hugging Face the first time a command needs it.

### Trained models

Checkpoints are **not** in git (spec: Google Drive link). Download them from the team Drive folder
**<https://drive.google.com/drive/folders/1sG0Mud5-jvYyAeDz3TKZ2MTvK3r4jWFj?usp=sharing>** into `checkpoints/`.
The same folder also holds the **video demo** (the `.mp4` file) and the two MLflow stores.

| File | Model | Input |
|---|---|---|
| `checkpoints/efficientnet_b0_best.pt` | EfficientNet-B0, transfer learning (**final model**) | 224px |
| `checkpoints/resnet18_best.pt` | ResNet-18, transfer learning | 224px |
| `checkpoints/scratch_cnn_best.pt` | Scratch CNN (baseline) | 224px |
| `checkpoints/scratch_cnn_legacy128.pth` | Scratch CNN, original Member 2 run (legacy, for reference) | 128px |
| `checkpoints/colorization_best.pt` | Colourisation U-Net, EfficientNet-B0 encoder, frozen then fine-tuned (**final colouriser**) | 224px |
| `checkpoints/colorization_efficientnet_b0_frozen_best.pt` | Colourisation U-Net, encoder kept frozen (experiment) | 224px |
| `checkpoints/colorization_scratch_cnn_best.pt` | Colourisation U-Net, scratch CNN encoder (experiment) | 224px |
| `checkpoints/caption_lstm_best.pt` | Caption decoder: LSTM on EfficientNet-B0 features (**final captioner**) | 224px |
| `checkpoints/caption_gru_best.pt` | Caption decoder: GRU (experiment) | 224px |
| `checkpoints/caption_attention_best.pt` | Caption decoder: LSTM with attention over the 7×7 grid (experiment, used in the demo) | 224px |
| `checkpoints/caption_attention_reg_best.pt` | Attention decoder + attention regulariser (experiment) | 224px |
| `checkpoints/caption_lstm_scratch_best.pt` | Caption decoder: LSTM on scratch CNN features (experiment) | 224px |

Caption decoders need their encoder checkpoint too (`efficientnet_b0_best.pt`, or `scratch_cnn_best.pt` for
the scratch experiment): the caption checkpoint stores which one it was trained on.

To browse the logged runs, copy an MLflow store from the Drive folder to `outputs/mlflow.db` and run
`mlflow ui` (see Commands): `mlflow_milestone1.db` has the Milestone 1 runs and `mlflow.db` has the
Milestone 2 runs.

Classification checkpoints load through `src/models/registry.py`, which reads the image size and class names.
Colourisation and captioning use their own loaders. The offline `check` command loads each installed
checkpoint with the appropriate loader. Use `--task` to select the task for prediction or evaluation.
Grad-CAM is available for classification models.

---

## 2. Commands

Every command: `python -m src.cli <command> [--task classification] [--config FILE] [--set key=value ...]`.
`--set` overrides any config value, e.g. `--set training.epochs=5 --set data.num_workers=2`.
Run `python -m src.cli <command> --help` for all options.

### Milestone 1: classification

| Step | Command | Output |
|---|---|---|
| Sanity check (offline) | `python -m src.cli check` | console |
| **EDA** (Task 1.1) | `python -m src.cli eda` | `outputs/eda/` |
| Augmentation preview | `python -m src.cli augment-preview` | `outputs/eda/06_augmentation_*.png` |
| **Tune** scratch CNN | `python -m src.cli tune --config configs/tuning_scratch_cnn.yaml` | `outputs/tuning/scratch_cnn/` |
| **Tune** ResNet-18 | `python -m src.cli tune --config configs/tuning_resnet18.yaml` | `outputs/tuning/resnet18/` |
| **Train** scratch CNN | `python -m src.cli train --config configs/scratch_cnn.yaml` | `checkpoints/scratch_cnn_best.pt`, `outputs/training/` |
| **Train** ResNet-18 | `python -m src.cli train --config configs/resnet18.yaml` | `checkpoints/resnet18_best.pt` |
| **Train** EfficientNet-B0 | `python -m src.cli train --config configs/efficientnet_b0.yaml` | `checkpoints/efficientnet_b0_best.pt` |
| **Evaluate** on the test set | `python -m src.cli evaluate --model all` | `outputs/evaluation/<model>/` |
| **Compare** scratch vs transfer | `python -m src.cli compare` | `outputs/comparison/` |
| **Benchmark** vs published | `python -m src.cli benchmark` | `outputs/benchmark/` |
| **Predict** one image | `python -m src.cli predict --checkpoint checkpoints/efficientnet_b0_best.pt --image bird.jpg --top-k 5` | console / `--output` JSON |
| **Grad-CAM** one image | `python -m src.cli gradcam --checkpoint checkpoints/efficientnet_b0_best.pt --image bird.jpg` | `outputs/gradcam/` |
| Experiment tracking | `mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db` | <http://127.0.0.1:5000> |
| Tests | `python -m pytest -q` | console |

The final models were trained **with the default settings in each config** (the `train` commands above). Add
`--use-tuned` to train with the best settings of the last `tune` run instead
(`outputs/tuning/<model>/best_params.yaml`); in our full-length runs those scored lower (see Results).
On Windows with an NVIDIA GPU, add `--set data.num_workers=4` to speed up data loading.

Quick CPU smoke test of training (a few minutes): `python -m src.cli train --config configs/resnet18.yaml
--set training.head_epochs=1 --set training.finetune_epochs=0 --set data.max_train_images=400
--set data.max_val_images=200 --set training.checkpoint_name=smoke.pt --no-mlflow`

### Milestone 2: colourisation (Task 2.1)

Needs `checkpoints/efficientnet_b0_best.pt` (the encoder). Config: `configs/colorization.yaml`
(5 epochs with the encoder frozen, then 5 fine-tuning it; the checkpoint is chosen on validation PSNR).

| Step | Command | Output |
|---|---|---|
| **Train** (final model) | `python -m src.cli train --task colorization` | `checkpoints/colorization_best.pt`, `outputs/colorization/<run>/` |
| **Evaluate** on the test set | `python -m src.cli evaluate --task colorization --checkpoint checkpoints/colorization_best.pt` | `outputs/colorization/evaluation/colorization_best/` |
| **Colourise** one image | `python -m src.cli predict --task colorization --checkpoint checkpoints/colorization_best.pt --image bird.jpg` | `--output` PNG |
| **Benchmark** Zhang ECCV16 | `python -m src.colorization.benchmark` (add `--max-images 16` for a quick run) | `outputs/colorization/benchmark/zhang_eccv16/` |

The two encoder experiments were trained with overrides of the same config:

```powershell
python -m src.cli train --task colorization --run-name colorize_efficientnet_b0_frozen_only_224px --set training.frozen_epochs=10 --set training.finetune_epochs=0 --set training.checkpoint_name=colorization_efficientnet_b0_frozen_best.pt
python -m src.cli train --task colorization --set model.encoder=scratch_cnn --set model.encoder_checkpoint=checkpoints/scratch_cnn_best.pt --set training.checkpoint_name=colorization_scratch_cnn_best.pt
```

The Zhang benchmark needs the upstream repository in `third_party/colorization` and the optional
`scikit-image` and `ipython` packages.

### Milestone 2: captioning (Task 2.2)

The encoder is frozen, so its features are computed once and cached (`outputs/features/<encoder>/`, not in
git); the decoders train on the cache in minutes. Configs: `configs/caption.yaml` (LSTM, final model),
`caption_gru.yaml`, `caption_attention.yaml`, `caption_attention_reg.yaml`, `caption_scratch.yaml`.

| Step | Command | Output |
|---|---|---|
| Vocabulary (already in git) | `python -m src.captioning.vocab --config configs/caption.yaml` | `configs/caption_vocab.json` |
| **Cache** encoder features | `python -m src.cli cache-features --task caption` | `outputs/features/efficientnet_b0/` |
| **Train** one decoder | `python -m src.cli train --task caption` (or `--config configs/caption_attention.yaml`, ...) | `checkpoints/caption_lstm_best.pt`, `outputs/caption/<run>/` |
| **All experiments** in one batch | `python -m src.captioning.experiments` | `outputs/caption/experiments/` (`comparison.csv`, `selection.json`) |
| **Evaluate** on the test set | `python -m src.cli evaluate --task caption --checkpoint checkpoints/caption_lstm_best.pt` | `outputs/caption/evaluation/caption_lstm_best_beam3/` |
| Greedy instead of beam | add `--set generation.method=greedy` | `..._greedy/` |
| **Caption** one image | `python -m src.cli predict --task caption --checkpoint checkpoints/caption_lstm_best.pt --image bird.jpg` | console / `--output` JSON |
| **Benchmark** BLIP (zero-shot) | `python -m src.captioning.benchmark` (add `--max-images 50` for a quick run) | `outputs/caption/benchmark/blip-image-captioning-base/` |
| **Attention maps** | `python -m src.cli attention-map --image outputs/demo/test_photos` | `outputs/caption/attention_maps/` |
| Redraw them on one scale | `python -m src.cli attention-map --redraw outputs/caption/attention_maps --vmax 0.3` | `<photo>_absolute.png` |

`experiments` caches any missing features, trains every decoder that has no checkpoint yet (`--force` to
retrain, `--only <name>` for some), scores each on the **validation** split with greedy, beam 3 and beam 5,
picks the model with the lowest validation loss and then its decoding with the best validation BLEU-4, and
evaluates only that pair on the test set. The BLIP benchmark needs the optional `transformers` package.

### End-to-end demo

One figure per photo: top-5 species (Milestone 1 classifier), the grayscale copy colourised, and a caption.

```powershell
python -m src.cli demo --image bird.jpg
python -m src.cli demo --image outputs/demo/test_photos --captioner checkpoints/caption_attention_best.pt --method greedy --output-dir outputs/demo/attention_greedy
```

The second command made the committed demo in `outputs/demo/attention_greedy/` (greedy captions from the
attention decoder vary more than beam search from the LSTM). `--classifier ""`, `--colorizer ""` or
`--captioner ""` leaves a model out.

---

## 3. Results

### Milestone 1: classification

Official CUB-200-2011 test set, 5,794 images, all models at 224×224, trained on an NVIDIA RTX 5060
(`evaluate` / `compare` / `benchmark`). Checkpoints were chosen on validation accuracy only.

| Model | Input | Test acc | Top-5 | Macro F1 | Val acc | Training |
|---|---|---|---|---|---|---|
| Scratch CNN | 224px | 62.06% | 86.12% | 61.63% | 58.72% | 80 epochs, 31 min |
| ResNet-18, transfer | 224px | 67.50% | 91.35% | 67.24% | 64.72% | 3 + 3 epochs, 1.3 min |
| **EfficientNet-B0, transfer** (final) | 224px | **75.99%** | **94.65%** | **75.76%** | **73.56%** | 3 + 3 epochs, 1.8 min |
| *Scratch CNN, legacy checkpoint* | *128px* | *62.34%* | *86.00%* | *61.93%* | *60.05%* | *reference only* |

- **Pretraining helps:** EfficientNet-B0 beats the scratch CNN by 14 points of accuracy while training for
  6 epochs instead of 80. Going from 128px to 224px did not improve the scratch CNN, which still underfits.
- **Tuning:** random search found a better setting than grid search for both the scratch CNN (9.59% vs 8.09%
  after 15-epoch trials) and ResNet-18 (42.87% vs 42.04% after 2-epoch trials), with the same budget. In
  full-length training the **default settings won** (scratch 58.72% vs 55.21%, ResNet-18 64.72% vs 61.22%
  validation accuracy): short trials favour higher or lower learning rates than the full run needs, and
  2-epoch head-only trials cannot show the benefit of weight decay. The final models therefore use the
  default configs (`outputs/tuning/<model>/` keeps every trial and the grid-vs-random comparison).
- **Confusions** sit between near-identical species of the same family (gulls, sparrows, terns, flycatchers,
  warblers). EfficientNet-B0's most frequent: Chipping → Tree Sparrow (13 of 30), Elegant → Caspian Tern (11),
  California → Western Gull (10), Chuck-will's-widow → Whip-poor-will (10), Common → Arctic Tern (10)
  (`outputs/evaluation/<model>/confusion_matrix.png` and `most_confused_pairs.csv`).
- **Grad-CAM** (`outputs/evaluation/<model>/gradcam_correct_vs_wrong.png`): correct predictions focus on the
  bird's head, bill and plumage pattern, never the background. Several confident "errors" are **label
  errors in the test set**: images labelled Chipping Sparrow, Green Kingfisher and Red-headed Woodpecker
  show a Lazuli Bunting, a Pied Kingfisher and a Red-bellied Woodpecker, exactly what the models predict.
- **Benchmark** (`outputs/benchmark/`): published methods reach 84.1–91.7% using 448px inputs and larger or
  specialised backbones; `benchmark_notes.md` explains the gap.

The full write-up (EDA, experiments, tuning, MLflow screenshots, Grad-CAM analysis) is in the Milestone 1 report.

### Milestone 2: colourisation

Test set, 5,794 images at 224px. PSNR is computed from the mean squared error pooled over the whole split
(`docs/milestone2_data_and_metrics.md`); higher PSNR and SSIM and lower MAE are better.

| Model | PSNR (dB) | MAE | SSIM |
|---|---|---|---|
| **Our U-Net, EfficientNet-B0 encoder, frozen then fine-tuned** (final) | **22.13** | **0.0465** | **0.935** |
| Zhang et al. ECCV16, pretrained, not retrained on CUB | 20.84 | 0.0585 | 0.921 |

- Image by image, our U-Net beats Zhang on 70.8% of the test photos (median +1.95 dB).
- **Encoder experiments** (validation PSNR, same pooled metric): fine-tuned EfficientNet-B0 **22.22**,
  EfficientNet-B0 kept frozen 22.13, scratch CNN 21.67. The pretrained encoder helps by about 0.5 dB;
  fine-tuning it adds about 0.1 dB. (The training log of the final model shows 24.50, a per-image mean from
  before PSNR was pooled; it is not comparable with these numbers.)
- **Weakness:** colours are often washed out (e.g. a woodpecker's red crest stays grey). An L1 loss on the
  colour channels rewards a safe, greyish average when the colour is uncertain.

Figures: `outputs/colorization/evaluation/colorization_best/best_worst_examples.png`, learning curves in
`outputs/colorization/<run>/`.

### Milestone 2: captioning

Final model: LSTM decoder on frozen EfficientNet-B0 features, beam search (3 beams), chosen on the
validation split only. Test set, 5,794 images, scored against all reference captions of each image.

| BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L |
|---|---|---|---|---|
| 0.921 | 0.836 | 0.751 | **0.671** | **0.750** |

**Experiments** (validation split; `outputs/caption/experiments/comparison.csv`):

| Decoder (features) | Val loss | BLEU-4 greedy | BLEU-4 beam 3 | BLEU-4 beam 5 | Distinct captions, greedy |
|---|---|---|---|---|---|
| **LSTM (EfficientNet-B0)** (final) | **1.802** | 0.487 | **0.674** | 0.672 | 26% |
| LSTM (scratch CNN) | 1.815 | 0.465 | 0.655 | 0.653 | 19% |
| Attention + regulariser | 1.826 | 0.521 | 0.650 | 0.657 | 34% |
| Attention (7×7 grid) | 1.828 | 0.514 | 0.654 | 0.664 | 40% |
| GRU | 1.833 | 0.497 | 0.612 | 0.635 | 33% |

- **Model selection on validation loss, not BLEU-4:** CUB captions follow one template and each image has
  about ten references, so a generic caption already scores well on BLEU-4. Selecting on BLEU-4 picked an
  epoch-1 model that gave the same few captions to every bird.
- **Beam search** adds about 0.18 BLEU-4 over greedy decoding but makes captions much less varied.
- **Benchmark, BLIP base zero-shot** (`outputs/caption/benchmark/`): BLEU-4 0.075, ROUGE-L 0.330, 8.1 words
  per caption, 24.9% distinct captions. BLIP was never trained on CUB, so it writes short, general captions
  ("a small bird perched on a branch of a tree") instead of CUB's template. The gap is mostly style; BLIP's
  captions are about 12 times more varied than ours.
- **Attention study:** the attention maps (`outputs/caption/attention_maps/`) show the decoder looking at one
  fixed spot for every word (on one photo, empty background). The "doubly stochastic" regulariser of Show,
  Attend and Tell spread the attention almost evenly instead (strongest weight 0.036 vs 0.137; an even split
  is 0.020) and did not change the validation loss. Compare the `*_absolute.png` figures of the two folders.

Figures: `outputs/caption/evaluation/caption_lstm_best_beam3/` (best and worst examples, caption lengths),
`outputs/caption/experiments/comparison.png`, learning curves in `outputs/caption/<run>/`.

### End-to-end demo

`outputs/demo/attention_greedy/`: 8 test photos; the classifier's top-1 species is right for 7 (the miss is a
Western Meadowlark predicted as Le Conte's Sparrow at 25%).

---

## 4. Requirements → where they are

### Milestone 1

| Requirement (project PDF) | Where |
|---|---|
| Load CUB-200-2011 | `src/data/hf.py` |
| EDA: class distribution, image sizes/quality, caption length/vocabulary/typos, missing data, duplicates, corrupted files | `src/data/eda.py`, `audit.py`, `captions.py` → `outputs/eda/` |
| Clean captions (split the 10 descriptions) | `src/data/captions.py` → `outputs/eda/captions/captions_clean_*.jsonl` |
| Train/validation split | `src/data/split.py`, `data/splits/train_validation_split.csv` (80/20 stratified, fixed) |
| Preprocessing + augmentation, with justification | `src/data/transforms.py`, [`docs/preprocessing_decisions.md`](docs/preprocessing_decisions.md) |
| Augmentation visualisations | `outputs/eda/06_augmentation_*.png` |
| Reusable PyTorch DataLoaders | `src/data/dataset.py`, `src/data/loaders.py` (verified batch by batch in `eda`) |
| CNN encoder from scratch + 200-class head | `src/models/bird_cnn.py` |
| Training and validation loops (reusable) | `src/training/engine.py`, `trainer.py`, `strategies.py` |
| Experiment tracking | MLflow, `src/utils/tracking.py` → `outputs/mlflow.db` |
| Grid Search + Random Search, compared | `src/training/tuning.py` → `outputs/tuning/<model>/grid_vs_random.{csv,png}` |
| Training/validation loss and accuracy curves | `outputs/training/<run>/learning_curves.png` |
| Pretrained CNN with new 200-class head, fine-tuned | `src/models/transfer.py` (ResNet-18, EfficientNet-B0; head stage then fine-tune) |
| Accuracy, precision, recall, F1, confusion matrix | `src/evaluation/classification.py` → `outputs/evaluation/<model>/` |
| Grad-CAM on correct and wrong predictions | `src/visualization/gradcam.py` → `outputs/evaluation/<model>/gradcam_correct_vs_wrong.png` |
| Scratch vs pretrained comparison | `python -m src.cli compare` → `outputs/comparison/` |
| Benchmark vs published results | `configs/benchmark.yaml`, `src/evaluation/benchmark.py` → `outputs/benchmark/` |
| CLI for training and inference | `src/cli.py` |
| Notebooks only for experiments | `notebooks/` (the final code never depends on them) |

### Milestone 2

| Requirement (project PDF) | Where |
|---|---|
| Grayscale/colour pairs (Lab: L input, ab target) | `src/colorization/data.py` (`ColorizationDataset`, `to_rgb`) |
| Colourisation model with our trained encoder as backbone | `src/colorization/model.py` (U-Net on the Milestone 1 EfficientNet-B0 or scratch CNN) |
| Colourisation training, validation-only selection | `src/colorization/train.py` (frozen stage, then fine-tune; best validation PSNR) |
| Frozen encoder, features mapped into a decoder | `src/captioning/features.py` (cache), `src/captioning/decoder.py` (LSTM, GRU, attention) |
| Autoregressive caption generation | `src/captioning/generate.py` (greedy and beam search, n-gram repeat blocking) |
| Caption vocabulary and data | `src/captioning/vocab.py`, `src/captioning/dataset.py`, `configs/caption_vocab.json` |
| Experiments (decoders, encoders, decoding, attention) | `src/captioning/experiments.py` → `outputs/caption/experiments/` |
| More than one metric per model | `src/evaluation/generation_metrics.py`: PSNR, MAE, SSIM; BLEU-1..4, ROUGE-L ([definitions](docs/milestone2_data_and_metrics.md)) |
| Colourised images next to grayscale and ground truth | `outputs/colorization/evaluation/colorization_best/`, demo figures |
| Generated captions next to references | `outputs/caption/evaluation/caption_lstm_best_beam3/` (`best_examples.png`, `worst_examples.png`, `test_captions.csv`) |
| Explainability for captioning | `src/captioning/attention_maps.py` → `outputs/caption/attention_maps*/` |
| Benchmark against open-source models | `src/colorization/benchmark.py` (Zhang ECCV16), `src/captioning/benchmark.py` (BLIP) |
| Experiment tracking | MLflow, same as Milestone 1 (`outputs/mlflow.db` on the Drive) |
| Inference interface and end-to-end system | `src/cli.py` (`predict`, `demo`), `src/demo.py` |

---

## 5. Project structure

```
configs/        data.yaml (shared settings) + one YAML per model, tuning search and Milestone 2 experiment
data/splits/    the fixed team train/validation manifest (used by every task)
src/
  cli.py        single entry point (classification, colorization, caption; demo; attention-map)
  demo.py       end-to-end demo: species + colourised copy + caption
  data/         hf loading, split, dataset, transforms, loaders, audit, captions, eda
  models/       bird_cnn (scratch), transfer (ResNet-18 / EfficientNet-B0), registry (build/load any model)
  training/     engine (one loop), strategies (scratch / transfer), trainer, tuning
  colorization/ data (Lab pairs), model (U-Net), train, evaluate, benchmark (Zhang), reporting
  captioning/   vocab, dataset, features (cache), decoder, generate, train, evaluate, inference,
                experiments, benchmark (BLIP), attention_maps
  evaluation/   classification metrics, evaluate + compare, benchmark, generation_metrics (PSNR, BLEU, ...)
  visualization/ plots, EDA figures, augmentation previews, Grad-CAM, colourisation/caption figures
  utils/        config (YAML inheritance + overrides), seeding, MLflow tracking
tests/          pytest suite (offline, uses a tiny fake dataset)
notebooks/      experiment records + Colab training notebook
outputs/        generated figures/metrics (legacy/ keeps the original 128px Member 2 results)
checkpoints/    trained models (gitignored; Google Drive)
```

Design: every model goes through the same dataset, loaders, training engine and evaluation code. A model is
chosen by name in its config (`model.architecture`), and its training recipe by `training.strategy`, so a
new encoder can be swapped in without changing the training loop (spec 5.2).

---

## 6. Known limitations

- **Single runs:** every configuration was trained once (seed 42), so differences of 1–2 points are within
  run-to-run noise. The validation split has only about 6 images per species.
- **Tuning trials** were shorter than the final training and did not include the fine-tune stage of the
  transfer models; the fine-tune learning rate was not tuned.
- **Test labels** contain some errors (see Grad-CAM above); the official labels are kept so the benchmark
  stays comparable.
- **299 flagged images** (train + test: small, dark, low-contrast or grey-scale) are listed for manual review
  in `outputs/eda/review/`; none were removed automatically.
- Training on a CPU is impractical: one scratch-CNN epoch on just 400 images took about 3 minutes on a laptop CPU.
- **Published benchmark numbers** in `configs/benchmark.yaml` were collected from the papers' arXiv versions
  and must be double-checked by the team; they use 448px inputs and larger backbones (see
  `outputs/benchmark/benchmark_notes.md`).
- **Washed-out colourisation:** the L1 loss favours greyish colours when unsure, so PSNR is decent but colours
  are dull. A perceptual or adversarial loss, or Zhang-style colour classes, would be the next step.
- **Template captions:** beam search gives only 117 distinct captions for 5,794 test images (the most common
  for 1,438 of them). BLEU and ROUGE reward this, which is why selection uses validation loss. Diverse
  decoding and the CIDEr metric would be the next steps.
- **Attention is not grounded:** with a 7×7 grid and ~15-word template captions the attention either stays on
  one spot or, with the regulariser, spreads evenly; it never isolates body parts. A finer grid (14×14 from
  an earlier layer) or fine-tuning the encoder would be needed.
- **Benchmarks are zero-shot:** Zhang ECCV16 and BLIP were run as released, not retrained on CUB.

## 7. Team

| Member | Milestone 1 | Milestone 2 |
|---|---|---|
| **Member 1, Youssef Mohamed Abboud (23P0062)** | Dataset & EDA (Task 1.1): data loading, EDA, caption cleaning, split, preprocessing, DataLoaders | Colourisation and caption data, vocabulary, generation metrics (PSNR, MAE, SSIM, BLEU, ROUGE-L), README, report assembly |
| **Member 2, Mohamed Ahmed Eissa (23P0143)** | CNN from scratch (Task 1.2): encoder architecture, training/validation loops, tracking, tuning, curves | Colourisation (Task 2.1): U-Net, training, evaluation, Zhang benchmark; ran all GPU training and evaluation |
| **Member 3, Youssef Mohamed ElSayed (23P0215)** | Transfer learning & evaluation (Task 1.2): ResNet-18/EfficientNet-B0, metrics, Grad-CAM, comparison, benchmark | Captioning (Task 2.2): feature cache, decoders, generation, training, evaluation, experiments, BLIP benchmark, attention maps, CLI, end-to-end demo |

[CONTRIBUTING.md](CONTRIBUTING.md) explains how we branch, test and merge, and who owns each file in
`src/colorization/` and `src/captioning/`.

## 8. Milestone 2 data and metric details

The caption vocabulary is built from the training rows of the fixed Milestone 1 manifest
(`python -m src.captioning.vocab --config configs/caption.yaml`, which saves `configs/caption_vocab.json`
and prints the vocabulary size and unknown-word share). The checked-in vocabulary has 1,133 entries, including the four reserved tokens. In 47,436
cleaned captions from 4,795 training images, 3,708 of 721,315 retained word tokens map to
`<unk>` (0.514%). Validation and test captions are excluded from the count used to build it.

- **Colorization data** uses `ColorizationDataset` with row IDs from `src.data.split.load_split`
  for training and validation and the official CUB test rows for final evaluation. It emits
  ImageNet-normalized L inputs and scaled ab targets. Use `to_rgb(L, ab)` to reconstruct RGB
  from the original unscaled L channel and predicted or reference chroma.
- **Caption data** uses `Vocabulary.load` with the path in `data.vocab_file`.
  `CaptionDataset` pairs each cleaned caption with its cached feature or image tensor.
  `collate_captions` pads a batch and returns its sequence lengths.
  `references(image_index)` gives all cleaned reference captions as word tokens.
- **Evaluation** uses `src.evaluation.generation_metrics` for RGB and caption scores.
  `src.visualization.generation` saves colorization grids, caption cards, and caption-length
  comparisons. See [data and metric definitions](docs/milestone2_data_and_metrics.md).

All Milestone 2 commands are in [Commands](#2-commands) and all checkpoints in [Trained models](#trained-models).
