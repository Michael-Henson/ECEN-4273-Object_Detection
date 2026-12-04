# Improving person detection with layer freezing

## Problem

Person was our weakest class. On the test split (451 images, 535 people) the baseline model `yolo11n-11` found only 54% of people (person mAP50 0.638). The pretrained COCO weights are already good at people, but fine-tuning every layer on our small dataset overwrites those features.

## Technique

`--freeze N` keeps the first N layers at their pretrained COCO weights and only trains the rest. YOLO11's backbone is layers 0–9, so `--freeze 10` freezes the whole backbone.

```bash
python scripts/train.py --model yolo11n.pt --epochs 50 --batch 16 --device 0 --freeze 10 --name yolo11n-freeze10
python scripts/evaluate.py --model results/yolo11n-freeze10/weights/best.pt --split test
```

## Results (test split)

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

## Conclusion

Freezing the whole backbone improved person detection: recall went from 0.544 to 0.640 and mAP50 from 0.638 to 0.717, with half the epochs. Cat, dog, and Dalek stayed the same or improved. Lightsaber dropped slightly (0.412 to 0.389 mAP50-95), likely because it is not a COCO class.

Freezing only 5 layers did not help person, so the deeper backbone layers are the ones that matter.

`yolo11s-freeze10` scores slightly higher on mAP50-95 but has lower person recall and is 2–3 times slower for live detection.

We use `results/yolo11n-freeze10/weights/best.pt` as the project model.

One training label mixed a lightsaber polygon with boxes, which made Ultralytics misread the person boxes in that file. It was converted to a box before these runs.
