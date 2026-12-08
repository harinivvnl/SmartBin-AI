# Simple viva answers
1. SmartBin AI classifies waste images and gives general segregation guidance.
2. It helps people recognize waste material categories.
3. We chose it to apply computer vision to a practical environmental problem.
4. Segregation helps materials enter appropriate recycling or disposal streams.
5. Deep learning learns visual patterns from example images.
6. VGG-16 provides pretrained visual features and a simple transfer learning baseline.
7. YOLOv8n-cls provides a small classification model to compare with VGG-16.
8. Transfer learning adapts a model previously trained on another dataset.
9. Preprocessing prepares images in the format each model expects.
10. Resizing gives the model a consistent input shape.
11. An 80:20 split reserves 20% for testing; we take validation from the remaining 80%.
12. Accuracy is the fraction of all predictions that are correct.
13. Precision asks how many items predicted as a class really belong to it.
14. Recall asks how many actual items of a class were identified.
15. F1 balances precision and recall.
16. A confusion matrix counts correct predictions and class mix-ups.
17. VGG-16 and YOLOv8 classification use different feature extractors and preprocessing; both return image labels here.
18. The better model is determined after evaluation; compare the actual saved macro F1 and accuracy.
19. Mixed waste, unfamiliar items and dataset bias are limitations.
20. Future improvements include better data, detection of multiple objects and hardware integration.
