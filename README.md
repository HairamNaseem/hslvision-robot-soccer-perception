# Robot Soccer Perception: Classification and Bounding-Box Regression on HSLVision

Homework 1 of **Machine Learning 2026/27** (Sapienza University of Rome).

Two problems are solved on the objects of the [HSLVision](https://huggingface.co/datasets/whirlwind-ams/hslvision) RoboCup humanoid-soccer dataset by fine-tuning ImageNet-pretrained CNNs. The models are then reused to pre-annotate new images of the T2 robots through LabelStudio.

| Problem | Input | Output |
|---|---|---|
| **Classification** | square crop around a bounding box | object class (7 classes) |
| **Regression** | image patch of random size containing the object (not tightly cropped) + object class | bounding box `(x, y, w, h)` |

Classes: Ball, Goalpost, Robot, L-Intersection, Penalty Mark, T-Intersection, X-Intersection.

---

## Results

### Classification (test set, 4,042 objects)

| Model | Accuracy | Macro-F1 | Training time |
|---|---|---|---|
| ResNet-18, fine-tuned, lr 3e-4, no class weights | **0.9901** | **0.9903** | 75 s |

The weakest classes are the L- and T-intersections (F1 0.978 and 0.983). Every other class has F1 of at least 0.993.

### Bounding-box regression (test set, 4,042 patches)

| Model | Mean IoU | IoU > 0.5 | IoU > 0.75 | MSE | MAE | Training time |
|---|---|---|---|---|---|---|
| Class-mean-box baseline | 0.165 | 0.052 | n/a | 0.0266 | 0.1306 | n/a |
| ResNet-50 + class-conditioned head, L1+IoU loss, lr 5e-4 | **0.732** | **0.874** | **0.650** | 0.00616 | 0.0369 | 465 s |

MSE and MAE are in normalised patch coordinates. Per class, the ball (0.875), penalty mark (0.814) and X-intersection (0.813) are localised best. The robot (0.592) and goalpost (0.662) are the hardest.

### Hyper-parameter search (validation set, one factor at a time)

* **Classification (8 runs):** all fine-tuned backbones reach validation macro-F1 between 0.988 and 0.993. A frozen backbone drops to 0.886. Class weights and larger architectures give no gain. ResNet-50 takes 2.6x longer than ResNet-18.
* **Regression (9 runs):** the L1+IoU loss beats L1 and MSE on IoU (0.721 vs 0.698 vs 0.666 for ResNet-18). Learning rate 5e-4 is best. A frozen backbone fails (0.295 mean IoU). ResNet-50 is the most accurate (0.732 on validation), while ResNet-18 reaches about 98.5 % of its IoU in 40 % of the time.

---

## Method in short

**Data and pre-processing**
* Boxes are clipped to the image. Boxes smaller than 4 px after clipping are removed.
* Training uses at most 2,500 objects per class (600 for validation and test), giving 17,333 / 4,108 / 4,042 objects.
* *Classification input:* square crop centred on the box, side = 1.2 x max(w, h), resized to 128x128.
* *Regression input:* square patch with a random side of 1.3 to 3.0 x max(w, h) at a random position that always contains the box, resized to 128x128. The target is the box normalised to the patch. The class is given as a one-hot vector. Training uses two random patches per object.
* ImageNet normalisation. Training augmentation is horizontal flip (the box is mirrored for regression) plus brightness and contrast jitter.

**Models**
* Classifier: ResNet-18 backbone, then Dropout(0.2), then Linear(512 -> 7).
* Regressor: ResNet-50 features (2048) concatenated with the one-hot class (7), then Linear(2055 -> 256), ReLU, Dropout(0.1), Linear(256 -> 4), Sigmoid.
* Optimiser: AdamW (weight decay 1e-4), cosine learning-rate schedule, batch size 128, mixed precision (FP16), seed 42. Classification uses 8 epochs and regression uses 10. The model is selected on the validation set (macro-F1 for classification, mean IoU for regression), and the test set is used once.

**Part 2: auto-labelling the T2 images (no extra training)**

The Part 1 models are not detectors, so they are combined:
1. Slide square windows of several sizes over the image. The regressor proposes a box for each of the 7 classes in each window.
2. The classifier verifies each proposed box.
3. The regressor is run again on a patch centred on the proposal. The score is P(class) x consistency, where consistency is the IoU between the two boxes.
4. Keep boxes with score >= 0.5 and enough support from overlapping windows, then apply non-maximum suppression.

Batch **300** (2308199 mod 300 + 1), tasks 14951 to 15000, produced 645 boxes (12.9 per image). Results are qualitative, because the T2 images have no ground truth yet. The pipeline produces false positives on the background (boards, crowd) and misses goalposts and X-intersections. The predictions need manual review.

## Datasets and links

* **HSLVision**, a multimodal vision dataset for RoboCup humanoid soccer (6,068 images, 65,309 annotations, 7 classes, CC BY 4.0)
  * Dataset: https://huggingface.co/datasets/whirlwind-ams/hslvision
  * Project page: https://intelligentroboticslab.github.io/hslvision/
  * Paper: https://whirlwind.team/publications/2026/HSLVision_Catarrinho_2026.pdf
* **T2 images (Part 2):** hosted on the course LabelStudio server (https://remotelabs.uniroma1.it/labelstudio, project "ML HW1 - RCAP annotation"). Access requires a university account, so these images are **not included** in this repository.

### Citation of the dataset

```bibtex
@inproceedings{catarrinho2026hslvision,
  author    = {Xavier Catarrinho, D. M. and de Jong, G. and Meijer, M. J. and Ruiter, H. and Honkoop, M.},
  title     = {HSLVision: A Multimodal Vision Dataset for RoboCup Humanoid Soccer},
  booktitle = {RoboCup 2026: Robot World Cup XXIX},
  year      = {2026},
  location  = {Incheon, South Korea},
}
```

---

## Limitations and future work

* Single run per configuration (no confidence intervals), one-factor-at-a-time search, short training (the regressor was still improving after 10 epochs).
* No background class, so the Part 2 pipeline gives false positives on non-object regions. There is no quantitative evaluation on T2.
* Ideas: longer training with more patches per object, several seeds, a background class with hard negatives or a real detector (YOLO or DETR style), and fine-tuning on corrected T2 labels.

---

## Acknowledgements

* HSLVision dataset by the University of Amsterdam / whIRLwind Amsterdam team (CC BY 4.0).
* Course: Machine Learning 2026/27, Sapienza University of Rome.

## License

The code in this repository is for educational use as part of a university course. Add your preferred license (for example MIT) before publishing. The HSLVision data is licensed separately under CC BY 4.0.
