import os
import sys
import uuid
import cv2
import torch
import pymupdf
import numpy as np
import gradio as gr

sys.path.insert(0, "examples/object_detection")

from detectron2.config import get_cfg
from detectron2.data import transforms as T
from detectron2.utils.visualizer import Visualizer, ColorMode
from detectron2.data import MetadataCatalog

from ditod import (
    add_vit_config,
    MyTrainer,
    MyDetectionCheckpointer
)

# ---------------- SETTINGS ----------------

CONFIDENCE_THRESHOLD = 0.50
CLASS_NAMES = ["Text", "Title", "List", "Table", "Figure"]

OUTPUT_DIR = "gradio_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.set_num_threads(2)

# ---------------- LOAD MODEL ----------------

print("Loading LayoutLMv3 model...")

cfg = get_cfg()
add_vit_config(cfg)

cfg.merge_from_file(
    "examples/object_detection/cascade_layoutlmv3.yaml"
)

cfg.MODEL.CONFIG_PATH = "microsoft/layoutlmv3-base"
cfg.MODEL.DEVICE = "cpu"

model = MyTrainer.build_model(cfg)

checkpoint_path = os.path.abspath("../../model_final.pth")

MyDetectionCheckpointer(model).load(checkpoint_path)

model.eval()

resize = T.ResizeShortestEdge(
    [cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MIN_SIZE_TEST],
    cfg.INPUT.MAX_SIZE_TEST
)

metadata = MetadataCatalog.get("publaynet_gradio")
metadata.set(thing_classes=CLASS_NAMES)

print("Model loaded successfully!")

# ---------------- PDF PROCESSING ----------------

def analyze_pdfs(pdf_paths):

    if not pdf_paths:
        raise gr.Error("Please upload at least one PDF file.")

    all_gallery_images = []
    output_pdf_paths = []

    for pdf_path in pdf_paths:

        if not pdf_path.lower().endswith(".pdf"):
            continue

        job_dir = os.path.join(OUTPUT_DIR, uuid.uuid4().hex)
        os.makedirs(job_dir, exist_ok=True)

        pdf = pymupdf.open(pdf_path)
        annotated_pdf = pymupdf.open()

        try:
            total_pages = len(pdf)

            for page_number, page in enumerate(pdf, start=1):

                print(f"Processing {os.path.basename(pdf_path)} - Page {page_number}/{total_pages}")

                pix = page.get_pixmap(
                    matrix=pymupdf.Matrix(2, 2),
                    alpha=False
                )

                original = np.frombuffer(
                    pix.samples, dtype=np.uint8
                ).reshape(pix.height, pix.width, 3)

                height, width = original.shape[:2]

                if max(height, width) > 1024:
                    scale = 1024 / max(height, width)
                    original = cv2.resize(
                        original,
                        (int(width * scale), int(height * scale))
                    )
                    height, width = original.shape[:2]

                image = resize.get_transform(original).apply_image(original)

                image_tensor = torch.as_tensor(
                    np.ascontiguousarray(image.transpose(2, 0, 1))
                ).float()

                with torch.no_grad():
                    predictions = model([{
                        "image": image_tensor,
                        "height": height,
                        "width": width
                    }])[0]["instances"].to("cpu")

                predictions = predictions[
                    predictions.scores >= CONFIDENCE_THRESHOLD
                ]

                visualizer = Visualizer(
                    original,
                    metadata=metadata,
                    scale=1.0,
                    instance_mode=ColorMode.IMAGE
                )

                result = visualizer.draw_instance_predictions(predictions)
                annotated_image = result.get_image()

                image_path = os.path.join(
                    job_dir, f"page_{page_number}.png"
                )

                cv2.imwrite(
                    image_path,
                    cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)
                )

                all_gallery_images.append(
                    (image_path, f"{os.path.basename(pdf_path)} - Page {page_number}")
                )

                output_page = annotated_pdf.new_page(
                    width=page.rect.width,
                    height=page.rect.height
                )

                output_page.insert_image(
                    output_page.rect,
                    filename=image_path
                )

            output_pdf_path = os.path.join(
                job_dir,
                os.path.splitext(os.path.basename(pdf_path))[0] + "_annotated.pdf"
            )

            annotated_pdf.save(output_pdf_path)
            output_pdf_paths.append(output_pdf_path)

        finally:
            pdf.close()
            annotated_pdf.close()

    return all_gallery_images, output_pdf_paths


# ---------------- GRADIO INTERFACE ----------------

with gr.Blocks(title="Document Layout Analysis") as demo:

    gr.Markdown(
        """
        # Document Layout Analysis

        Upload a PDF to detect and visualize its document layout.

        **Detection classes:** Text, Title, List, Table and Figure.

        **Confidence threshold:** 0.50
        """
    )

    pdf_input = gr.File(
        label="Upload PDF",
        file_types=[".pdf"],
        file_count="multiple",
        type="filepath"
    )

    analyze_button = gr.Button(
        "Analyze Document",
        variant="primary"
    )

    gr.Markdown("## Annotated Pages")

    gallery = gr.Gallery(
        label="Detection Results",
        columns=2,
        height="auto"
    )

    pdf_output = gr.File(
        label="Download Annotated PDFs",
        file_count="multiple"
    )

    analyze_button.click(
        fn=analyze_pdfs,
        inputs=pdf_input,
        outputs=[gallery, pdf_output]
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860
    )
