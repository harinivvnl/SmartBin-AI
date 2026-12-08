# Updated package — your Google Drive dataset
Source: https://drive.google.com/drive/folders/1lhG8Zg1uElzJHeq7NqIdUkC_PjpgnLfF
This link has NOT been inspected or downloaded in the delivery environment. Dataset images and trained weights are not bundled.
The notebook supports actual class names and multiple source image dimensions. Choose only one resized set. Streamlit deprecated width arguments are updated.
For Windows, run setup_windows.bat once, then start_windows.bat.

# SmartBin AI
AI-Driven Smart Waste Segregation System — college mini project.

## What is included
A complete local Streamlit website, real VGG-16/YOLOv8 inference code, Colab training notebook, evaluation/export code, and Windows launchers. Upload JPG/JPEG/PNG, select a model, see category and confidence, and view measured model performance.

**Trained weights and RealWaste images are not included.** The website starts without them, but classification is unavailable until you train the models. There are no dummy predictions or fabricated metrics. Python apps run rather than compile.

## Windows quick start
1. Install Python 3.11 (64-bit) from python.org. Enable the Python launcher during installation.
2. Extract this ZIP. Open the SmartBin-AI folder.
3. Double-click setup_windows.bat (internet needed). This installs both inference frameworks; allow time and disk space.
4. Double-click start_windows.bat. Open http://localhost:8501 if your browser does not open automatically.
5. Train using the notebook below, merge exported models/results into this folder, and restart the app.

## macOS/Linux or manual setup
Use Python 3.11. GPU is optional for local inference.
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-models.txt
python -m streamlit run app.py
```
For only the UI without heavy model dependencies, install requirements.txt instead. Prediction still requires requirements-models.txt.

## Train in Google Colab
1. Download and extract RealWaste: https://archive.ics.uci.edu/dataset/908/realwaste
2. Upload the extracted dataset to Google Drive. It must have material class folders; preserve their original names.
3. Upload notebooks/training.ipynb to https://colab.research.google.com/ . Select a GPU runtime if available.
4. Cell 4 lists candidate folders. Set DATASET to ONE candidate directly containing the material classes, then rerun Cell 4. Do not select the folder containing all resolution variants.
5. Run cells 1–15 in order. If Colab requests a restart after package installation, restart and resume at cell 2.
6. Download trained_assets.zip. Extract its models and results folders into this project.
7. Confirm models contains vgg16_waste_model.keras, vgg16_class_names.json and yolov8_best.pt.
8. Start the website and classify your image. Your dataset stays in Drive; it is not needed for website inference.

If GPU memory is exhausted, restart the runtime and lower BATCH to 8. Training speed, runtime availability and resulting accuracy depend on your data and environment. TensorFlow and PyTorch share a runtime; a restart may be necessary between training frameworks on constrained GPUs. Use saved VGG files to avoid losing progress.

## Dataset and evaluation
The notebook reads actual folder labels, checks images, removes exact decoded-pixel duplicates and stops on conflicting duplicate labels. Near duplicates and related scenes need manual review. Shared stratified splits are about 64% train, 16% validation and 20% test: validation is taken from the original 80% training portion. Only training is augmented. Test results are never used for checkpoint selection.

VGG-16: ImageNet base frozen; global average pooling, dense 128, dropout and softmax; Adam/categorical crossentropy. Keras VGG preprocessing is used at training and inference. Final evaluation uses the website's Pillow resize. YOLOv8n-cls: ImageNet classification checkpoint with Ultralytics transforms; no detection boxes. Class mapping comes from the checkpoint.

Precision, recall and F1 are macro averages. Metrics, reports, curves and confusion matrices are exported from actual test predictions. YOLO training accuracy is not invented when it is not logged. Confidence is a model score, not calibrated certainty.

## Files
app.py: interface. utils/: preprocessing and prediction. notebooks/training.ipynb: executable 15-cell training workflow. models/: exported trained models. results/: evaluated data and graphs. Model paths are relative to app.py, so you can launch from another directory.

## Troubleshooting
- Missing model: complete Colab training and merge the exported folders.
- Missing dependency: install requirements-models.txt in the same environment that runs Streamlit.
- Mapping mismatch: export the class JSON together with its VGG model.
- Invalid image: use a readable JPG/JPEG/PNG under 10 MB.
- Failed installation: confirm Python 3.11 64-bit, internet connectivity and available disk space.
- The included dependency ranges are declared, not a verified frozen environment; see VALIDATION.md for checks completed in the delivery environment.

## Limitations and future work
Single-image material classification; mixed waste, poor lighting and unfamiliar objects may fail. General local-disposal guidance only. No collection routes, IoT sensors or physical sorting in this version. Future work: improved data, confidence calibration, mixed-object detection and smart-bin hardware.

## References
RealWaste: https://archive.ics.uci.edu/dataset/908/realwaste
VGG: https://keras.io/api/applications/vgg/
YOLOv8: https://docs.ultralytics.com/models/yolov8/
Ultralytics classification: https://docs.ultralytics.com/tasks/classify/
Streamlit: https://docs.streamlit.io/
Review dataset and dependency licenses before redistribution or commercial use.
