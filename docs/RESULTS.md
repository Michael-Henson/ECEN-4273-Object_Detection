# Results

## Final results (test split)

Final model: `results/yolo11n-freeze10/weights/best.pt`. Test split: 451 labeled images, 1,107 objects. F1 = 2PR / (P + R).

| Class | Precision | Recall | F1 | AP@0.5 | AP@0.5:0.95 |
| --- | --- | --- | --- | --- | --- |
| person | 0.799 | 0.640 | 0.711 | 0.717 | 0.410 |
| cat | 0.862 | 0.795 | 0.827 | 0.861 | 0.653 |
| dog | 0.781 | 0.661 | 0.716 | 0.729 | 0.525 |
| dalek | 0.846 | 0.870 | 0.858 | 0.907 | 0.731 |
| lightsaber | 0.759 | 0.766 | 0.762 | 0.767 | 0.389 |
| **all** | **0.810** | **0.746** | **0.777** | **0.796 (mAP@0.5)** | **0.542** |

The test split has only 19 Dalek objects in 15 images, so the Dalek numbers are noisy.

To reproduce:

```bash
python scripts/evaluate.py --model results/yolo11n-freeze10/weights/best.pt --split test
```

## Comparing two approaches

### Approaches

1. **Full fine-tuning** (`yolo11n-11`). Start from COCO-pretrained YOLO11n and update every weight on our dataset.
2. **Transfer learning with a frozen backbone** (`yolo11n-freeze10`). Start from the same COCO weights, but freeze layers 0–9 (the whole backbone). Only the neck and detection head train.

### Important differences

- **What trains:** full fine-tuning changes the feature extractor. The frozen backbone keeps the COCO features and only learns to combine them for our 5 classes.
- **Overfitting:** our dataset is small (1,995 training images). Full fine-tuning can overwrite general COCO features with features specific to our images. Freezing prevents that.
- **New classes:** Dalek and lightsaber are not COCO classes. A frozen backbone has to detect them using features learned for other objects, so it can be weaker on unusual shapes like a thin glowing blade.
- **Cost:** the frozen model has fewer trainable weights, so each epoch is faster. It also reached better results in 50 epochs than full fine-tuning did in 100.

### Experimental setup

Both models use the same dataset and splits (1,995 train / 306 val / 466 test images; 451 test images have labels), image size 640, the automatic optimizer, and initial learning rate 0.01. The checkpoint with the best validation score was kept. The test split was not used for training or model selection. Both were evaluated with `scripts/evaluate.py --split test`.

| Run | Approach | Model | Epochs | Batch |
| --- | --- | --- | --- | --- |
| `yolo11n-11` | Full fine-tuning | YOLO11n | 100 | 8 |
| `yolo11n-freeze10` | Frozen backbone | YOLO11n | 50 | 16 |

### Performance (same test split)

| Class | Full fine-tune P / R / F1 / AP@0.5 | Frozen backbone P / R / F1 / AP@0.5 |
| --- | --- | --- | --- |
| person | 0.751 / 0.544 / 0.631 / 0.638 | 0.799 / 0.640 / 0.711 / 0.717 |
| cat | 0.865 / 0.814 / 0.839 / 0.874 | 0.862 / 0.795 / 0.827 / 0.861 |
| dog | 0.765 / 0.647 / 0.701 / 0.710 | 0.781 / 0.661 / 0.716 / 0.729 |
| dalek | 0.813 / 0.842 / 0.828 / 0.959 | 0.846 / 0.870 / 0.858 / 0.907 |
| lightsaber | 0.806 / 0.703 / 0.751 / 0.772 | 0.759 / 0.766 / 0.762 / 0.767 |
| **all** | **0.800 / 0.710 / 0.752 / 0.791** | **0.810 / 0.746 / 0.777 / 0.796** |

The frozen backbone has higher overall precision, recall, F1, and mAP@0.5, with the biggest gain on person. Full fine-tuning is slightly better on cat AP and Dalek AP. With only 19 Dalek objects, that Dalek difference is within noise.

We also tried a larger model with the same frozen-backbone approach (`yolo11s-7`, YOLO11s, 50 epochs, batch 8). It scored 0.803 / 0.765 / 0.784 / 0.800 (P / R / F1 / mAP@0.5) on the test split, only slightly above YOLO11n. Inference was 2–3 times slower (59 ms vs. 22 ms per image on CPU), so we kept YOLO11n for live detection. Training YOLO11s for 150 epochs (`yolo11s-8`) did not help: validation mAP@0.5 peaked at epoch 80 and ended lower than the 50-epoch run.

## Improvement: layer freezing for person detection

### Problem

Person was our weakest class. On the test split (451 images, 535 people) the baseline model `yolo11n-11` found only 54% of people (person mAP50 0.638). The pretrained COCO weights are already good at people, but fine-tuning every layer on our small dataset overwrites those features.

### Technique

`--freeze N` keeps the first N layers at their pretrained COCO weights and only trains the rest. YOLO11's backbone is layers 0–9, so `--freeze 10` freezes the whole backbone.

```bash
python scripts/train.py --model yolo11n.pt --epochs 50 --batch 16 --device 0 --freeze 10 --name yolo11n-freeze10
python scripts/evaluate.py --model results/yolo11n-freeze10/weights/best.pt --split test
```

### Before and after (test split)

| Model | Person P | Person R | Person mAP50 | Person mAP50-95 | All mAP50 | All mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline `yolo11n-11` (100 epochs) | 0.751 | 0.544 | 0.638 | 0.377 | 0.791 | 0.529 |
| `yolo11n-freeze10` (50 epochs) | 0.799 | 0.640 | 0.717 | 0.410 | 0.796 | 0.542 |
| `yolo11n-freeze5` (50 epochs) | 0.772 | 0.559 | 0.645 | 0.373 | 0.786 | 0.528 |
| `yolo11s-freeze10` (50 epochs) | 0.779 | 0.609 | 0.694 | 0.423 | 0.795 | 0.547 |

mAP50-95 per class:

| Model | person | cat | dog | dalek | lightsaber |
| --- | --- | --- | --- | --- | --- |
| Baseline `yolo11n-11` | 0.377 | 0.644 | 0.489 | 0.720 | 0.412 |
| `yolo11n-freeze10` | 0.410 | 0.653 | 0.525 | 0.731 | 0.389 |
| `yolo11n-freeze5` | 0.373 | 0.648 | 0.504 | 0.687 | 0.430 |
| `yolo11s-freeze10` | 0.423 | 0.697 | 0.547 | 0.689 | 0.379 |

### Conclusion

Freezing the whole backbone improved person detection: recall went from 0.544 to 0.640 and mAP50 from 0.638 to 0.717, with half the epochs. Cat, dog, and Dalek stayed the same or improved. Lightsaber dropped slightly (0.412 to 0.389 mAP50-95), likely because it is not a COCO class.

Freezing only 5 layers did not help person, so the deeper backbone layers are the ones that matter.

`yolo11s-freeze10` scores slightly higher on mAP50-95 but has lower person recall and is 2–3 times slower for live detection.

We use `results/yolo11n-freeze10/weights/best.pt` as the project model.

One training label mixed a lightsaber polygon with boxes, which made Ultralytics misread the person boxes in that file. It was converted to a box before these runs.
