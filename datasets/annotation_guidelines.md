# Annotation Guidelines

## 1. Objective

The objective is to ensure consistent and accurate bounding box annotations for the object detection dataset used in the AI Engineering Project.

## 2. Target Classes

| Class ID | Class Name | Description |
|---|---|---|
| 0 | Person | Human beings |
| 1 | Car | Passenger cars and similar vehicles |
| 2 | Truck | Cargo and transportation trucks |
| 3 | Bus | Public and private passenger buses |
| 4 | Motorcycle | Motorcycles and motorized scooters |
| 5 | Bicycle | Pedal-powered bicycles |

## 3. Bounding Box Rules

- Draw a tight bounding box around each visible object.
- Avoid unnecessary background inside the bounding box.
- Annotate each object individually.
- Ensure that the bounding box does not extend outside the image boundaries.
- Do not create duplicate annotations for the same object.
- Assign the correct class ID to every object.

## 4. Occlusion

- Annotate partially occluded objects if their class can be identified confidently.
- Draw the bounding box around the visible extent of the object.
- Ignore completely hidden or unidentifiable objects.

## 5. Small and Distant Objects

- Annotate small and distant objects when they can be identified confidently.
- Do not annotate unclear objects whose class cannot be determined reliably.

## 6. Truncated Objects

- Annotate objects that are partially outside the image.
- Keep bounding box coordinates within the image boundaries.

## 7. Overlapping Objects

- Annotate each identifiable object separately.
- Overlapping bounding boxes are allowed when they represent different objects.

## 8. Annotation Format

Annotations are stored in YOLO format:

`class_id x_center y_center width height`

All bounding box coordinates must be normalized between 0 and 1. Width and height must be greater than zero.

Each image must have a corresponding label file.

## 9. Exclusion Rules

- Ignore objects outside the six target classes.
- Ignore objects that cannot be classified reliably.
- Exclude COCO crowd annotations marked with `iscrowd = 1`, consistent with the current dataset conversion policy.

## 10. Quality Assurance

The annotation validation process includes:

- Missing and orphan label detection.
- Class ID validation.
- Bounding box coordinate validation.
- Bounding box boundary verification.
- Duplicate annotation detection.
- Duplicate image detection.
- Corrupted image detection.
- Visual inspection of representative annotated images.

## 11. Dataset Source

The dataset uses existing COCO annotations converted into YOLO format. These guidelines define the quality requirements for reviewing existing annotations and creating future annotations.