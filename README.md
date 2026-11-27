# Automated Warehouse Box Damage Inspection

A personal deep learning project comparing **VGG19** and **ResNet50** for binary image classification (**Damaged** vs. **Intact** shipping boxes) in an automated warehouse inspection scenario.

## Motivation & Background
While studying the fundamentals of Convolutional Neural Networks—including layer-wise parameter calculations, vanishing gradients, network degradation, and transfer learning—I built this project to test architectural trade-offs on a practical computer vision problem:
- **The Cost of Dense Layers:** Exploring how VGG19's heavy fully connected layers (`fc6`, `fc7`) drive up parameter counts and memory usage.
- **Why Residual Learning Works:** Seeing how ResNet50's skip connections and Global Average Pooling improve training stability and efficiency without massive dense layers.

## Experiment Progression & Key Takeaways
1. **The Initial Challenge:** In my baseline runs, VGG19 and ResNet50 performed nearly identically. With limited training epochs and a small raw dataset, architecture alone did not create a performance gap.
2. **Overcoming the Bottleneck:** Increasing the number of training epochs gave deeper layers room to converge, while adding **data augmentation** (rotations, flips, and spatial variations) prevented overfitting and helped the models generalize across different box angles and conditions.
3. **Reaching 75% Validation Accuracy:** Combining longer training, data augmentation, and transfer learning (freezing early edge and texture detectors) lifted validation accuracy to **75%**, with ResNet50 achieving it at a fraction of VGG19's parameter overhead.

## Repository Contents
- `Warehouse_package_detection_cnn.ipynb` — End-to-end preprocessing, data augmentation, transfer learning, and evaluation comparing VGG19 and ResNet50.
