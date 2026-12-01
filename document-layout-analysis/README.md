# Document Layout Analysis

## Project Overview
A model-based PDF document layout analysis system using **LayoutLMv3**, **Detectron2**, and **Gradio**.

The application accepts PDF documents, detects different layout elements, displays annotated page images, and generates downloadable annotated PDF files.

## Technologies Used
- Python
- PyTorch
- LayoutLMv3
- Detectron2
- OpenCV
- PyMuPDF
- Gradio

## Detection Classes
1. Text
2. Title
3. List
4. Table
5. Figure

## Features
- Upload multiple PDF files.
- Detect document layout elements.
- Visualize detections using color-coded bounding boxes.
- Confidence threshold: 0.50.
- Preview annotated pages.
- Download separate annotated PDFs.

## Project Files
- `app.py` – Gradio web application for multiple PDF processing.
- `process_pdf.py` – PDF processing script.
- `.gitignore` – Excludes model checkpoints and generated files.

## Model
Uses a fine-tuned LayoutLMv3 model trained on PubLayNet.

The model checkpoint is not included in this repository because of its large size.

Model source: [HYPJUDY LayoutLMv3 PubLayNet](https://huggingface.co/HYPJUDY/layoutlmv3-base-finetuned-publaynet)

## Original Model Repository
[Microsoft LayoutLMv3](https://github.com/microsoft/unilm/tree/master/layoutlmv3)

## Output
The system generates:
- Annotated page images.
- Annotated PDF files with detected layout regions.

## Note
The application requires the LayoutLMv3 source code, fine-tuned model checkpoint, and its Python dependencies to run.
