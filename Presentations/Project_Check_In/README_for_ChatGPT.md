# Project Check-In: content brief

CS 590, SIUE, Fall 2026. Obinna Ndubuisi and Luke Laurenzana. "Jute Pest Classification Without Deep Learning."

This is the **project check-in** (not the final presentation). Time limit is about 2 to 3 minutes, 1 to 3 slides, and the slides can be image-heavy. Everything below is facts; the slide layout and wording are up to you.

## What the audience already saw
Two earlier decks (the midpoint presentation) covered: the task (17 jute pest species), related work (prior papers use deep learning, about 99% accuracy), the dataset (UCI Jute Pest, 7,236 images), class imbalance and why we use macro-F1, preprocessing to 256x256 (padding), the duplicate audit, the features (HOG shape, HSV color, LBP texture), and the first experiments (best preliminary model: Random Forest, 0.569 validation macro-F1). The check-in should only cover what changed **since then**, not repeat that.

## One-sentence summary
Since the midpoint we found that our high scores were mostly inflated by copies of the same photo, rebuilt the evaluation to be fair, and tested whether cropping to the insect helps. The honest score is about 0.49 macro-F1 (not 0.91), and insect-only images do best.

## What we did since the midpoint

1. **Ran the planned experiments:** feature mixes on all 6 classifiers (Logistic Regression, KNN, Linear SVM, RBF SVM, Decision Tree, Random Forest), PCA on HOG, class weights, tuning, clustering. Random Forest was best everywhere. Color and texture (HSV + LBP) carry most of the signal; HOG alone is weak.
2. **Original-split scores looked great:** 0.91 macro-F1 on 17 classes, and 1.000 on 12 classes that have enough native 256x256 images.
3. **Asked why they were so good, and found copies.** The dataset is about 54% augmented files (flipped, rotated, zoomed, color-shifted copies of the same photo). There are only about 1,500 distinct photos in the 7,236 images. 324 of the 379 test images had another version of their photo in training. The model got 97.8% of those right but only 50.9% of the others.
   - Our earlier duplicate check had found only 78 of those test images with copies.
4. **Used neural networks in preprocessing only** (this changes the proposal, which said no neural networks anywhere, so it should be stated openly):
   - Grounding DINO + SAM 2 find and outline the insect in each image.
   - DINOv2 + LightGlue group images that are versions of the same photo.
   - The classifier inputs are still only HOG, HSV and LBP, and the classifiers are still classical ML. No neural network output is ever fed to a classifier.
5. **Built a fair split:** every copy of a photo sits on one side only (training or testing), scored one image per photo, 5-fold.
6. **Tested three versions of the images** (the "crop to the insect" idea came from a classmate during our midpoint):
   - **Full image:** as before.
   - **Crop:** square crop around the insect, resized to 256x256. Crops are cut from the original files, resized with standard Lanczos resampling, and no detail is added. 62% of crops needed no enlargement.
   - **Insect only:** the crop, with color and texture counted only on the insect pixels (background excluded). HOG still runs on the whole crop.
7. **Studied each version separately:** feature settings, PCA, all feature mixes x all classifiers, class weights, tuning. Random Forest won on all three. PCA with 50 components on HOG was chosen for all three. Tuning each version separately did not beat one fixed model (tuned scores were 0.00 to 0.02 lower).
8. **Clustering (do similar pests form natural groups?):** compared with the same features on all three versions, one image per photo.

## Results (macro-F1; the range is a 95% interval from resampling photos)

| | Original split | Fair split, full image | Fair, crop | Fair, insect only |
|---|---|---|---|---|
| 17 classes | 0.910 | 0.490 (0.453 to 0.522) | 0.481 (0.446 to 0.514) | **0.515** (0.478 to 0.548) |
| 12 native classes | 1.000 | 0.577 (0.519 to 0.621) | 0.558 (0.505 to 0.605) | **0.635** (0.577 to 0.685) |

Random guessing would score about 0.06 (17 classes) and 0.08 (12 classes), so the model has real skill, just far less than 0.91.

Key points:
- **Biggest effect:** removing copies (0.910 down to 0.490). Cropping alone changed nothing measurable (0.481 vs 0.490).
- **Insect-only is the highest in every comparison and clearly beats crop,** but its lead over the full image is within noise (+0.026, range -0.007 to +0.059 on 17 classes).
- **Background helped the old scores:** on the original split, the background alone (insect removed) scored 0.961 on the 12 native classes. On the fair split that drops to 0.448, while the insect alone scores 0.631.
- **Image source matters:** native 256x256 and resized images look so different that a model trained on one barely works on the other (about 0.16 to 0.18).

Clustering (nearest other photo is the same species, chance is 0.116): full 0.357, crop 0.359, **insect only 0.518**. Groups form mainly on insect-only images, especially mites and beetles (same insect group as nearest photo: mites 0.83 vs 0.47 on full, beetles 0.70 vs 0.37). The groups are mostly single species, not wider insect groups. The three beetle species never join each other first, in any version. K-means barely finds the groups, so this evidence comes from nearest neighbors and the maps.

## Caveats to state (short)
- Copy detection finds only about half of heavily edited copies, so the fair score is probably still slightly high.
- The smallest classes have only 21 to 23 distinct photos.
- 137 of 7,236 images had no insect detected and keep the full image.

## Images in this folder (each with what it shows)

| File | Shows |
|---|---|
| `06_headline_fair_scores.png` | **Main result chart.** Left: same model, original split 0.910 vs fair split 0.490. Right: fair score for full, crop and insect-only on 17 and 12 classes, with 95% ranges. |
| `02_insect_crop_examples.png` | Six examples: original with crop box, the 256x256 crop, and the insect-only version (background dimmed). Three native, three resized. |
| `07_clusters_tsne_by_version.png` | t-SNE maps by insect group, full vs crop vs insect-only (one image per photo). Mites and aphids/mealybugs pull together only on insect-only. |
| `08_clusters_dendrograms_by_version.png` | "Which pests look alike" trees for the three versions side by side. |
| `04_duplicate_copies_examples.png` | Examples of the same photo appearing as flipped/rotated/cropped copies. |
| `05_same_photo_pairs_found.png` | Pairs our copy detector linked as the same photo. |
| `01_preprocessing_padding_examples.png` | Preprocessing to 256x256 (midpoint material, background only). |
| `09_confusion_matrix_insect_only_fair.png` | Confusion matrix for the insect-only model on the fair test set. Some classes have only a handful of photos, so treat individual cells with care. |
| `10_sample_one_per_class.png` | One example image per class (for context, optional). |

## Source documents
Full details, tables and caveats are in `final_results.md` (section 10) and `README.md` in the project root. Repo: https://github.com/ObinnaNdbs/Jute-Pest-Classification
