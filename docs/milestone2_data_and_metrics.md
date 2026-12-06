# Milestone 2 data and evaluation

## Data and preprocessing

We reuse the Milestone 1 manifest to keep the same 4,795 training and 1,199 validation
images. The 5,794 images in the official CUB test split are reserved for final testing.
The data pipelines receive row indices from this split and do not resample it.

For colorization, we apply the image transform once to the source RGB image before
converting it to CIE Lab with a D65 white point. Training uses the existing transfer
augmentation recipe and evaluation uses deterministic resize and center crop. Input and
target therefore share the same crop and geometry. The model receives L / 100 repeated
over three channels and normalized with ImageNet channel statistics. It predicts a
and b divided by 128. Combining unscaled L with restored a and b gives RGB in [0, 1]
for evaluation and visualization.

For captioning, we reuse Milestone 1 cleaning to lowercase descriptions, remove exact
duplicates per image, and discard captions shorter than three words. From the
training EDA candidates we selected 39 clear misspellings, such as
`speckeled` → `speckled`. Valid words and bird terms such as `coppery` and
`winglet` are left intact in the tokenized text. Words need five occurrences after
correction to enter the vocabulary. Counts use cleaned captions from manifest training
rows only.

The 4,795 training images provide 47,436 cleaned captions and 1,133 vocabulary
entries, including `<pad>`, `<start>`, `<end>`, and `<unk>`. The 30-token
sequence cap reserves two positions for start and end. Of the 721,315 word tokens
retained within that cap, 3,708 (0.514%) map to `<unk>`. Batches pad to their longest
sequence. Caption evaluation uses every cleaned reference for each image, with typo
correction and without the training sequence cap or vocabulary mapping.

## Evaluation protocol

| Metric | Definition | Interpretation |
|---|---|---|
| MAE | Mean absolute error across RGB pixels and channels on [0, 1] | Lower means closer pixel values. |
| PSNR | 10 × log10(1 / MSE) using RGB pixel error and a peak value of 1 | Higher means less squared error. A perfect reconstruction gives infinity. |
| SSIM | Mean local similarity of brightness, contrast and structure, evaluated per RGB channel with a Gaussian window | Higher means better preservation of local structure. Identical images score 1. |
| BLEU-1 through BLEU-4 | Corpus-level geometric means of clipped n-gram precisions with a brevity penalty and no smoothing. Each order clips against the maximum count across references for that image. | Higher means more agreement with reference wording. Orders with no matched n-grams score zero. |
| ROUGE-L | Best reference F1 per image based on longest common subsequence, averaged across images | Higher means more reference words appear in the same order. |

Use the same image split and preprocessing for model and benchmark comparisons. For
dataset-wide PSNR, aggregate squared error over all evaluated RGB pixels before the
logarithm. Compute BLEU over the full set of hypotheses and reference groups. Use
colorization triplets to inspect plausible colors and failure cases. Caption cards
show example outputs against their references, and the length plot compares
percentages because each image can have several references.
