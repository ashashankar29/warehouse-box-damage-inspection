# Automated Warehouse Box Damage Inspection

A comparative computer vision benchmark evaluating **VGG19**, **ResNet50**, and **MobileNetV3** for real-time binary classification (Damaged vs. Intact shipping boxes) under simulated conveyor-belt latency and memory constraints.

## Motivation & Background
While studying CNN architectures—including layer-wise parameter calculations, vanishing gradients, Global Average Pooling, and transfer learning—this project was built to bridge theory and production constraints:
- **Why not always use the largest model?** Exploring how VGG19's dense fully connected layers create severe memory bottlenecks.
- **How do modern architectures scale?** Contrasting ResNet50's residual blocks with MobileNetV3's inverted residuals and depthwise separable convolutions.

## Key Takeaways
1. **Latency & Memory Trade-offs:** MobileNetV3 achieves competitive classification accuracy with drastically lower inference latency and model size, making it ideal for edge hardware on high-speed conveyor lines.
2. **Transfer Learning Efficiency:** Freezing pre-trained convolutional backbones preserves low-level edge and texture detectors (crucial for spotting dents, tears, and crushed corners) while minimizing training time on limited defect datasets.

## Repository Contents
- `box_damage_inspection.ipynb` — End-to-end training, evaluation, and parameter/latency comparison across VGG19, ResNet50,
