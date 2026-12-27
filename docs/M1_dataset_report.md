
# Module 1 — Dataset Engineering

## 1. Dataset Selection

A custom object detection dataset was prepared using the COCO 2017 validation dataset. A total of 2,500 images were selected containing six object classes: Person, Car, Truck, Bus, Motorcycle, and Bicycle.

The dataset included different scene conditions, object sizes, lighting conditions, and partially occluded objects.

## 2. Dataset Preparation

A Python script (`prepare_dataset.py`) was developed to convert COCO annotations from JSON format to YOLO format.

The preparation process included:

- Filtering the six required classes.
- Remapping class IDs from 0 to 5.
- Converting and normalizing bounding box coordinates.
- Clipping bounding boxes to image boundaries.
- Excluding crowd annotations.
- Creating the dataset configuration file (`data.yaml`).

## 3. Dataset Splitting

The dataset was divided using a random seed of 42:

| Split | Images | Percentage | Annotated objects |
|---|---:|---:|---:|
| Training | 1,750 | 70% | 8,190 |
| Validation | 375 | 15% | 1,737 |
| Testing | 375 | 15% | 1,714 |
| Total | 2,500 | 100% | 11,641 |

The total number of annotated objects was 11,641.

A split manifest was generated to record the dataset distribution. Duplicate-image checks were performed to reduce data leakage. Since COCO consists of individual images without available recording sequence identifiers for this selection, sequence-level separation was not verified.

## 4. Class Distribution

The number of annotated objects for each class was:

| Class | Annotated objects |
|---|---:|
| Person | 8,882 |
| Car | 1,624 |
| Truck | 345 |
| Bus | 232 |
| Motorcycle | 286 |
| Bicycle | 272 |

A significant class imbalance was observed. The Person class represented approximately 76.3% of all annotations. This imbalance may negatively affect detection performance for minority classes.

## 5. Bounding Box Size Distribution

Bounding boxes were categorized according to their area relative to the image area:

| Object size | Relative area | Objects | Percentage |
|---|---|---:|---:|
| Small | Below 1% | 5,469 | 46.98% |
| Medium | 1% to below 10% | 3,863 | 33.18% |
| Large | 10% or above | 2,309 | 19.84% |

Almost half of the annotated objects were small, which increases detection difficulty.

## 6. Dataset Validation

An automated validation script (`validate_dataset.py`) was implemented to check:

- Missing image or label files.
- Unreadable images.
- Invalid bounding box coordinates.
- Bounding boxes exceeding image boundaries.
- Invalid class IDs.
- Duplicate annotations.
- Duplicate images using SHA-256 hashing.

The automated validation reported zero errors across the training, validation, and test sets.

## 7. Annotation Quality Review

A visualization script (`visualize_annotations.py`) was developed to draw ground-truth bounding boxes on selected images.

A sample of 50 images was prepared for visual review:

| Split | Reviewed images |
|---|---:|
| Training | 25 |
| Validation | 15 |
| Testing | 10 |
| Total | 50 |

During the visual review, the following issues were observed:

- Missing annotations for some visible persons.
- Potential missing annotations for small or partially occluded objects.
- Possible incorrect class annotations.

The original annotations were not manually corrected. Therefore, passing automated validation does not guarantee that every annotation is accurate.

An annotation guideline (`annotation_guidelines.md`) was also prepared to define consistent labeling rules and quality requirements.

## 8. Limitations

The main dataset limitations were:

- Significant class imbalance.
- A high percentage of small objects.
- Missing and potentially incorrect annotations.
- Occluded objects and crowded scenes.
- Lack of recording sequence information for sequence-based splitting.

These limitations may affect model accuracy, especially for minority classes and small objects.

## 9. Conclusion

A dataset of 2,500 images and 11,641 annotated objects was successfully prepared, converted to YOLO format, and automatically validated.

The dataset preparation scripts, validation tools, annotation guidelines, statistical analysis, and dataset configuration were completed.

The processed dataset was used in Module 2 for model training, validation, and final testing.
