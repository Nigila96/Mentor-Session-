import os
import sys
import cv2
import torch
import pymupdf
import numpy as np

sys.path.insert(0, "examples/object_detection")

from detectron2.config import get_cfg
from detectron2.data import transforms as T
from detectron2.utils.visualizer import Visualizer, ColorMode
from detectron2.data import MetadataCatalog
from ditod import add_vit_config, MyTrainer, MyDetectionCheckpointer

torch.set_num_threads(2)

INPUT_PDF = "test_files/HeadPilot_IEEE_Sensors_Letters_revised.pdf"
OUTPUT_DIR = "output"
CONFIDENCE_THRESHOLD = 0.50

os.makedirs(OUTPUT_DIR, exist_ok=True)

class_names = ["Text", "Title", "List", "Table", "Figure"]
metadata = MetadataCatalog.get("publaynet_test")
metadata.set(thing_classes=class_names)

print("Building model...")

cfg = get_cfg()
add_vit_config(cfg)
cfg.merge_from_file("examples/object_detection/cascade_layoutlmv3.yaml")
cfg.MODEL.CONFIG_PATH = "microsoft/layoutlmv3-base"
cfg.MODEL.DEVICE = "cpu"

model = MyTrainer.build_model(cfg)

print("Loading checkpoint...")
MyDetectionCheckpointer(model).load(
    "../../model_final.pth"
)
model.eval()

resize = T.ResizeShortestEdge(
    [cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MIN_SIZE_TEST],
    cfg.INPUT.MAX_SIZE_TEST
)

pdf = pymupdf.open(INPUT_PDF)
annotated_pdf = pymupdf.open()

print("Total pages:", len(pdf))

for page_number, page in enumerate(pdf, start=1):

    print(f"\nProcessing page {page_number}/{len(pdf)}...")

    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(2, 2),
        alpha=False
    )

    original = np.frombuffer(
        pix.samples, dtype=np.uint8
    ).reshape(pix.height, pix.width, 3)

    height, width = original.shape[:2]

    # Resize very large pages to reduce memory usage
    if max(height, width) > 1024:
        scale = 1024 / max(height, width)
        new_width = int(width * scale)
        new_height = int(height * scale)
        original = cv2.resize(
            original, (new_width, new_height)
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

    print("Accepted detections:", len(predictions))

    visualizer = Visualizer(
        original,
        metadata=metadata,
        scale=1.0,
        instance_mode=ColorMode.IMAGE
    )

    result = visualizer.draw_instance_predictions(predictions)
    annotated_image = result.get_image()

    image_path = os.path.join(
        OUTPUT_DIR, f"page_{page_number}.png"
    )

    cv2.imwrite(
        image_path,
        cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)
    )

    # Add annotated page to the output PDF
    output_page = annotated_pdf.new_page(
        width=page.rect.width,
        height=page.rect.height
    )

    output_page.insert_image(
        output_page.rect,
        filename=image_path
    )

    print("Saved:", image_path)

output_pdf_path = os.path.join(
    OUTPUT_DIR,
    "HeadPilot_IEEE_Sensors_Letters_revised_annotated.pdf"
)

annotated_pdf.save(output_pdf_path)

pdf.close()
annotated_pdf.close()

print("\nPDF PROCESSING COMPLETED")
print("Annotated PDF:", output_pdf_path)
