# Figure captions

- `fig01_class_distribution.png`: Labelled boxes per class in each split (leak-free grouped split).
- `fig02_small_objects.png`: Share of 'small' boxes (COCO definition, area < 32x32 px) when images are resized to 640 vs 960 px.
- `fig03_labelled_samples.png`: Ground-truth labels on sample images (top: val day video IMG_1854, test night video IMG_2030; bottom: train photos). Boxes cover the whole rider body.
- `fig04_val_map_curves.png`: Validation mAP50-95 per epoch for each run; training stopped 20 epochs after the best epoch (early stopping).
- `fig05_loss_curves_yolo11n_960.png`: Training vs validation losses of yolo11n_960. The gap widens after the best epoch (grey line) while validation loss flattens: mild over-fitting, stopped by early stopping.
- `fig06_test_per_class.png`: Per-class mAP50 and recall on the test split for each run (recall at the max-F1 confidence).
- `fig07_confusion_yolo11n_640_test_conf025.png`: Same confusion matrix for yolo11n_640.
- `fig07_confusion_yolo11n_960_test_conf025.png`: Confusion matrix of yolo11n_960 on test at conf 0.25 (rows = true class). 'missed' = labelled object not detected; '(no object)' row = false alarms.
- `fig08_pr_curve_yolo11n_960_test.png`: Precision-recall curve per class, yolo11n_960 on test (area = AP50).
- `fig09_f1_curve_yolo11n_960_test.png`: F1 vs confidence threshold, yolo11n_960 on test.
- `fig10a_test_labels.jpg`: 16 test images with ground-truth labels.
- `fig10b_test_predictions.jpg`: The same 16 test images with yolo11n_960 predictions (conf shown).
- `fig11_label_statistics.jpg`: Ultralytics label statistics of the training set: instances per class, box centres and box sizes.
- `fig12_train_batch_mosaic.jpg`: One training batch after YOLO augmentation (mosaic of 4 images, flips, scaling, HSV).
- `fig13_tracking_demo_frames.png`: Annotated demo frames (yolo11n_960 + ByteTrack): motorcycle IDs, estimated riders, flagged IDs in red with the reason.
