# ======================================================================
# E-WASTE VISION — COMPLETE PIPELINE MODULE (Local macOS)
# ======================================================================

import os
import io
import re
import math
import base64
import inspect
import textwrap
from collections import Counter
import requests

import numpy as np
import pandas as pd

from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.units import mm, inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
    PageBreak,
)


class_mapping = {

    # Computers
    "laptop": "Laptop",
    "notebook": "Laptop",
    "desktop": "Desktop Computer",
    "computer": "Desktop Computer",
    "monitor": "Monitor",

    # Input devices
    "keyboard": "Keyboard",
    "computer keyboard": "Keyboard",
    "mouse": "Mouse",
    "computer mouse": "Mouse",

    # Phones / tablets
    "cell phone": "Mobile Phone",
    "mobile phone": "Mobile Phone",
    "smartphone": "Smartphone",
    "phone": "Mobile Phone",
    "tablet": "Tablet",

    # Display devices
    "tv": "Television",
    "television": "Television",
    "crt tv": "CRT TV",

    # Storage
    "hard disk": "HDD",
    "hard drive": "HDD",
    "hdd": "HDD",
    "ssd": "SSD",
    "usb": "USB Flash Drive",
    "usb drive": "USB Flash Drive",
    "usb flash drive": "USB Flash Drive",
    "memory card": "Memory Card",

    # Power / charging
    "battery": "Battery",
    "charger": "Charger",
    "power adapter": "Power Adapter",
    "adapter": "Power Adapter",
    "power supply": "Power Supply",

    # Electronics
    "pcb": "PCB",
    "circuit board": "Circuit Board",
    "electronic component": "Electronic Component",

    # Networking
    "router": "Router",
    "modem": "Modem",

    # Office equipment
    "printer": "Printer",
    "scanner": "Scanner",
    "calculator": "Calculator",

    # Cables
    "cable": "Cable",
    "usb cable": "USB Cable"
}

EWASTE_DATABASE = {

    "Laptop": {
        "category": "Computing Device",
        "materials": "Aluminium, plastics, copper, glass, lithium-ion battery",
        "handling_concern": "Battery and electronic components require controlled recycling.",
        "recommended_action": "Data wipe, refurbish if functional, otherwise send to authorized e-waste recycler.",
        "reuse_guidance": "Check battery, storage and display before refurbishment.",
        "disposal_guidance": "Do not dispose with household waste."
    },

    "Desktop Computer": {
        "category": "Computing Device",
        "materials": "Steel, aluminium, plastics, copper, PCBs",
        "handling_concern": "Contains electronic components and potentially recoverable metals.",
        "recommended_action": "Reuse, refurbish or send to an authorized recycler.",
        "reuse_guidance": "Upgrade RAM/storage where practical.",
        "disposal_guidance": "Use an authorized e-waste collection channel."
    },

    "Keyboard": {
        "category": "Computer Peripheral",
        "materials": "ABS plastic, copper, electronic components",
        "handling_concern": "Plastic housing and electronic circuit components.",
        "recommended_action": "Reuse if functional; otherwise recycle.",
        "reuse_guidance": "Clean and test keys before disposal.",
        "disposal_guidance": "Send to an e-waste recycler."
    },

    "Mouse": {
        "category": "Computer Peripheral",
        "materials": "Plastic, copper, electronic components",
        "handling_concern": "Electronic components and plastic housing.",
        "recommended_action": "Reuse if functional or recycle.",
        "reuse_guidance": "Test buttons and sensor.",
        "disposal_guidance": "Do not burn or landfill."
    },

    "Mobile Phone": {
        "category": "Communication Device",
        "materials": "Glass, aluminium, plastics, copper, lithium-ion battery, PCBs",
        "handling_concern": "Lithium-ion battery and valuable electronic components.",
        "recommended_action": "Back up and erase data, then refurbish or recycle.",
        "reuse_guidance": "Factory reset and verify battery condition.",
        "disposal_guidance": "Use an authorized electronics collection point."
    },

    "Smartphone": {
        "category": "Communication Device",
        "materials": "Glass, aluminium, plastics, copper, lithium-ion battery, PCBs",
        "handling_concern": "Battery and electronic components require responsible recycling.",
        "recommended_action": "Erase personal data and recycle or refurbish.",
        "reuse_guidance": "Check display, battery and charging port.",
        "disposal_guidance": "Use authorized e-waste collection."
    },

    "Tablet": {
        "category": "Communication Device",
        "materials": "Glass, aluminium, plastics, lithium-ion battery, PCBs",
        "handling_concern": "Battery and display components.",
        "recommended_action": "Factory reset and refurbish or recycle.",
        "reuse_guidance": "Check battery and touchscreen.",
        "disposal_guidance": "Send to authorized e-waste recycling."
    },

    "Television": {
        "category": "Display Device",
        "materials": "Glass, plastics, metals, PCBs",
        "handling_concern": "Large electronic assembly and display components.",
        "recommended_action": "Repair/reuse if possible, otherwise recycle.",
        "reuse_guidance": "Test display and power system.",
        "disposal_guidance": "Use authorized e-waste collection."
    },

    "CRT TV": {
        "category": "Display Device",
        "materials": "Lead-containing glass, metals, plastics, PCBs",
        "handling_concern": "CRT glass requires specialized handling.",
        "recommended_action": "Send directly to an authorized e-waste recycler.",
        "reuse_guidance": "Reuse only if professionally assessed.",
        "disposal_guidance": "Never break or dismantle casually."
    },

    "Monitor": {
        "category": "Display Device",
        "materials": "Glass, plastics, metals, PCBs",
        "handling_concern": "Display and electronic components.",
        "recommended_action": "Repair/reuse where possible, otherwise recycle.",
        "reuse_guidance": "Test panel and ports.",
        "disposal_guidance": "Use an authorized e-waste recycler."
    },

    "HDD": {
        "category": "Storage Device",
        "materials": "Aluminium, steel, magnets, PCBs",
        "handling_concern": "Potentially contains personal data.",
        "recommended_action": "Securely erase or destroy data before recycling.",
        "reuse_guidance": "Test drive health before reuse.",
        "disposal_guidance": "Recycle through an authorized channel."
    },

    "SSD": {
        "category": "Storage Device",
        "materials": "Silicon, copper, plastics, PCBs",
        "handling_concern": "Stored personal data.",
        "recommended_action": "Securely erase data before reuse or recycling.",
        "reuse_guidance": "Check drive health.",
        "disposal_guidance": "Use an authorized e-waste recycler."
    },

    "Battery": {
        "category": "Power Component",
        "materials": "Lithium compounds, nickel, cobalt, copper, plastics",
        "handling_concern": "Fire and chemical hazards if damaged.",
        "recommended_action": "Keep away from heat and send to battery/e-waste collection.",
        "reuse_guidance": "Only reuse batteries that pass appropriate safety checks.",
        "disposal_guidance": "Never place in general household waste."
    },

    "Charger": {
        "category": "Power Accessory",
        "materials": "Copper, plastics, electronic components",
        "handling_concern": "Electronic components and insulation.",
        "recommended_action": "Reuse if safe; otherwise recycle.",
        "reuse_guidance": "Check cable and casing for damage.",
        "disposal_guidance": "Send to an e-waste collection point."
    },

    "Power Adapter": {
        "category": "Power Accessory",
        "materials": "Copper, plastics, ferrite, PCBs",
        "handling_concern": "Electrical components.",
        "recommended_action": "Reuse if safe and compatible; otherwise recycle.",
        "reuse_guidance": "Inspect insulation and connector.",
        "disposal_guidance": "Recycle as electronic waste."
    },

    "Power Supply": {
        "category": "Power Component",
        "materials": "Steel, copper, aluminium, PCBs",
        "handling_concern": "Electrical components and capacitors.",
        "recommended_action": "Reuse or recycle through authorized channels.",
        "reuse_guidance": "Only test by qualified personnel.",
        "disposal_guidance": "Do not dismantle casually."
    },

    "PCB": {
        "category": "Electronic Component",
        "materials": "Fiberglass, copper, solder, electronic components",
        "handling_concern": "Contains recoverable metals and electronic materials.",
        "recommended_action": "Send to specialized e-waste recycling.",
        "reuse_guidance": "Reuse only after technical testing.",
        "disposal_guidance": "Do not burn or landfill."
    },

    "Circuit Board": {
        "category": "Electronic Component",
        "materials": "Fiberglass, copper, solder, electronic components",
        "handling_concern": "Electronic components and recoverable metals.",
        "recommended_action": "Recycle through an authorized facility.",
        "reuse_guidance": "Test before reuse.",
        "disposal_guidance": "Avoid informal dismantling."
    },

    "Electronic Component": {
        "category": "Electronic Component",
        "materials": "Metals, plastics, semiconductor materials",
        "handling_concern": "Electronic components require controlled recycling.",
        "recommended_action": "Reuse where possible or recycle.",
        "reuse_guidance": "Test component before reuse.",
        "disposal_guidance": "Use an authorized e-waste recycler."
    },

    "Router": {
        "category": "Networking Device",
        "materials": "Plastics, copper, PCBs",
        "handling_concern": "Electronic components.",
        "recommended_action": "Reset and reuse if functional; otherwise recycle.",
        "reuse_guidance": "Factory reset before transfer.",
        "disposal_guidance": "Recycle through an e-waste collection point."
    },

    "Modem": {
        "category": "Networking Device",
        "materials": "Plastics, copper, PCBs",
        "handling_concern": "Electronic components.",
        "recommended_action": "Reset and reuse or recycle.",
        "reuse_guidance": "Remove account/network configuration.",
        "disposal_guidance": "Use authorized e-waste collection."
    },

    "Printer": {
        "category": "Office Electronics",
        "materials": "Plastics, metals, PCBs, motors",
        "handling_concern": "Electronic and mechanical components.",
        "recommended_action": "Repair/reuse where possible, otherwise recycle.",
        "reuse_guidance": "Check print mechanism and connectivity.",
        "disposal_guidance": "Use authorized e-waste recycling."
    },

    "Scanner": {
        "category": "Office Electronics",
        "materials": "Plastics, glass, metals, PCBs",
        "handling_concern": "Electronic and mechanical components.",
        "recommended_action": "Reuse or recycle.",
        "reuse_guidance": "Test scanning mechanism.",
        "disposal_guidance": "Send to authorized e-waste recycling."
    },

    "USB Flash Drive": {
        "category": "Storage Device",
        "materials": "Plastic/metal casing, NAND flash, PCB",
        "handling_concern": "May contain personal data.",
        "recommended_action": "Securely erase data before reuse or recycling.",
        "reuse_guidance": "Format and test storage.",
        "disposal_guidance": "Recycle as electronic waste."
    },

    "Memory Card": {
        "category": "Storage Device",
        "materials": "Plastic, silicon, copper, PCB",
        "handling_concern": "May contain personal data.",
        "recommended_action": "Erase data before disposal.",
        "reuse_guidance": "Format and test card.",
        "disposal_guidance": "Recycle through e-waste collection."
    },

    "Cable": {
        "category": "Electronic Accessory",
        "materials": "Copper, aluminium, PVC/plastic",
        "handling_concern": "Plastic insulation and recoverable metals.",
        "recommended_action": "Reuse or recycle.",
        "reuse_guidance": "Test continuity and connectors.",
        "disposal_guidance": "Recycle through an e-waste facility."
    },

    "USB Cable": {
        "category": "Electronic Accessory",
        "materials": "Copper, plastics, insulation",
        "handling_concern": "Recoverable copper and plastic insulation.",
        "recommended_action": "Reuse or recycle.",
        "reuse_guidance": "Test charging/data transfer.",
        "disposal_guidance": "Recycle as e-waste."
    },

    "Calculator": {
        "category": "Electronic Device",
        "materials": "Plastic, LCD, PCB, battery, copper",
        "handling_concern": "Small electronic components and battery.",
        "recommended_action": "Reuse if functional; otherwise recycle.",
        "reuse_guidance": "Check display, keys and battery.",
        "disposal_guidance": "Send to an e-waste collection point."
    }
}

MODEL_ID = "e-waste-dataset-r0ojc/43"

def normalize_class_name(name):
    if name is None:
        return ""

    name = str(name).strip().lower()

    name = re.sub(
        r"[_\-]+",
        " ",
        name
    )

    name = re.sub(
        r"\s+",
        " ",
        name
    )

    return name

def map_to_ewaste_name(raw_name):

    normalized = normalize_class_name(
        raw_name
    )

    # Exact mapping
    if normalized in class_mapping:
        return class_mapping[normalized]

    # Already standardized database name
    for ewaste_name in EWASTE_DATABASE:

        if normalized == normalize_class_name(
            ewaste_name
        ):
            return ewaste_name

    # Partial matching
    for key, value in class_mapping.items():

        if (
            key in normalized
            or normalized in key
        ):
            return value

    return None

def get_ewaste_info(ewaste_name):

    return EWASTE_DATABASE.get(
        ewaste_name,
        {
            "category": "Unknown",
            "materials": "Unknown",
            "handling_concern": "Manual verification required.",
            "recommended_action": "Verify object before disposal.",
            "reuse_guidance": "Check condition before reuse.",
            "disposal_guidance": "Use an authorized e-waste collection channel."
        }
    )

def run_yolo_full_inference(
    image,
    model,
    confidence=0.15
):
    """
    Run YOLO11n on the complete image.
    Only recognized e-waste classes are retained.
    """

    if image is None:
        return []

    if not isinstance(image, Image.Image):
        image = Image.fromarray(
            np.array(image)
        )

    image = image.convert("RGB")

    detections = []

    try:

        results = model.predict(
            image,
            conf=confidence,
            verbose=False
        )

        if not results:
            return []

        result = results[0]

        if result.boxes is None:
            return []

        names = result.names

        for box in result.boxes:

            try:

                cls_id = int(
                    box.cls[0].item()
                )

                conf = float(
                    box.conf[0].item()
                )

                xyxy = (
                    box.xyxy[0]
                    .cpu()
                    .numpy()
                    .tolist()
                )

                raw_class = str(
                    names.get(
                        cls_id,
                        cls_id
                    )
                )

                ewaste_name = map_to_ewaste_name(
                    raw_class
                )

                # Ignore classes that are not
                # recognized as e-waste.
                if ewaste_name is None:
                    continue

                detections.append({
                    "raw_class": raw_class,
                    "ewaste_name": ewaste_name,
                    "confidence": conf,
                    "bbox": xyxy,
                    "source": "YOLO11n",
                    "sources": ["YOLO11n"],
                    "detection_count": 1,
                    "model_agreement": False,
                    "supporting_sources": ["YOLO11n"]
                })

            except Exception:
                continue

    except Exception as e:

        print(
            f"⚠️ YOLO full inference error: {e}"
        )

    return detections

def run_yolo_tiled_inference(
    image,
    model,
    tile_size=640,
    overlap=0.35,
    confidence=0.15
):

    # --------------------------------------------------------
    # Convert image to RGB numpy array
    # --------------------------------------------------------

    if not isinstance(image, Image.Image):

        image = Image.fromarray(image)

    image = image.convert("RGB")

    image_np = np.array(image)

    image_height, image_width = image_np.shape[:2]

    # --------------------------------------------------------
    # Calculate tile stride
    # --------------------------------------------------------

    stride = max(
        1,
        int(
            tile_size * (1 - overlap)
        )
    )

    print(
        f"Image size: "
        f"{image_width} × {image_height}"
    )

    print(
        f"Tile size: {tile_size}"
    )

    print(
        f"Overlap: {overlap:.0%}"
    )

    print(
        f"Stride: {stride}px"
    )

    detections = []

    tile_count = 0

    # --------------------------------------------------------
    # Generate tiles
    # --------------------------------------------------------

    y_positions = list(
        range(
            0,
            max(
                1,
                image_height - tile_size + 1
            ),
            stride
        )
    )

    x_positions = list(
        range(
            0,
            max(
                1,
                image_width - tile_size + 1
            ),
            stride
        )
    )

    # Make sure the final edge is covered
    if image_height > tile_size:

        final_y = image_height - tile_size

        if final_y not in y_positions:

            y_positions.append(
                final_y
            )

    else:

        y_positions = [0]

    if image_width > tile_size:

        final_x = image_width - tile_size

        if final_x not in x_positions:

            x_positions.append(
                final_x
            )

    else:

        x_positions = [0]

    # --------------------------------------------------------
    # Run YOLO on each tile
    # --------------------------------------------------------

    for y1 in y_positions:

        for x1 in x_positions:

            y2 = min(
                y1 + tile_size,
                image_height
            )

            x2 = min(
                x1 + tile_size,
                image_width
            )

            tile = image_np[
                y1:y2,
                x1:x2
            ]

            tile_count += 1

            try:

                results = model(
                    tile,
                    imgsz=tile_size,
                    conf=confidence,
                    verbose=False
                )

            except Exception as e:

                print(
                    f"⚠️ Tile {tile_count} failed: "
                    f"{e}"
                )

                continue

            # ------------------------------------------------
            # Extract detections
            # ------------------------------------------------

            for result in results:

                if result.boxes is None:

                    continue

                for box in result.boxes:

                    class_id = int(
                        box.cls[0]
                    )

                    conf = float(
                        box.conf[0]
                    )

                    raw_name = result.names[
                        class_id
                    ]

                    ewaste_name = (
                        map_to_ewaste_name(
                            raw_name
                        )
                    )

                    # Keep only e-waste classes
                    if ewaste_name is None:

                        continue

                    coords = box.xyxy[
                        0
                    ].cpu().numpy()

                    tx1, ty1, tx2, ty2 = (
                        coords.tolist()
                    )

                    # ------------------------------------------------
                    # Map tile coordinates → original image
                    # ------------------------------------------------

                    ox1 = float(tx1 + x1)
                    oy1 = float(ty1 + y1)
                    ox2 = float(tx2 + x1)
                    oy2 = float(ty2 + y1)

                    info = get_ewaste_info(
                        ewaste_name
                    )

                    detections.append({

                        "raw_class":
                            raw_name,

                        "ewaste_name":
                            ewaste_name,

                        "confidence":
                            conf,

                        "bbox": [
                            ox1,
                            oy1,
                            ox2,
                            oy2
                        ],

                        "source":
                            "YOLO11n-Tiled",

                        "sources": [
                            "YOLO11n-Tiled"
                        ],

                        "category":
                            info["category"],

                        "materials":
                            info["materials"],

                        "handling_concern":
                            info["handling_concern"],

                        "recommended_action":
                            info["recommended_action"],

                        "reuse_guidance":
                            info["reuse_guidance"],

                        "disposal_guidance":
                            info["disposal_guidance"]
                    })

    print(
        f"Tiles processed: {tile_count}"
    )

    print(
        f"Raw tiled detections: "
        f"{len(detections)}"
    )

    return detections

def roboflow_infer(
    image,
    api_key,
    model_id=MODEL_ID,
    confidence=0.20
):

    if image is None:

        return []

    # PIL conversion
    if not isinstance(image, Image.Image):

        image = Image.fromarray(image)

    image = image.convert("RGB")

    # --------------------------------------------------------
    # Convert image to JPEG
    # --------------------------------------------------------

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="JPEG",
        quality=90
    )

    encoded_image = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    # --------------------------------------------------------
    # API endpoint
    # --------------------------------------------------------

    url = (
        f"https://serverless.roboflow.com/"
        f"{model_id}"
    )

    # --------------------------------------------------------
    # Request
    # --------------------------------------------------------

    response = requests.post(
        url,
        params={
            "api_key": api_key,
            "confidence": int(
                confidence * 100
            )
        },
        data=encoded_image,
        headers={
            "Content-Type":
                "application/x-www-form-urlencoded"
        },
        timeout=45
    )

    # --------------------------------------------------------
    # Error handling
    # --------------------------------------------------------

    if response.status_code != 200:

        raise RuntimeError(
            "Roboflow API error "
            f"{response.status_code}: "
            f"{response.text[:500]}"
        )

    data = response.json()

    predictions = data.get(
        "predictions",
        []
    )

    detections = []

    # --------------------------------------------------------
    # Convert predictions to standard format
    # --------------------------------------------------------

    for prediction in predictions:

        raw_name = prediction.get(
            "class",
            "Unknown"
        )

        confidence_value = float(
            prediction.get(
                "confidence",
                0.0
            )
        )

        ewaste_name = map_to_ewaste_name(
            raw_name
        )

        # Keep only recognized e-waste classes
        if ewaste_name is None:

            continue

        # ----------------------------------------------------
        # Bounding box
        # ----------------------------------------------------

        x = prediction.get("x")
        y = prediction.get("y")
        width = prediction.get("width")
        height = prediction.get("height")

        bbox = None

        if all(
            value is not None
            for value in [
                x,
                y,
                width,
                height
            ]
        ):

            x1 = float(x) - float(width) / 2
            y1 = float(y) - float(height) / 2
            x2 = float(x) + float(width) / 2
            y2 = float(y) + float(height) / 2

            bbox = [
                x1,
                y1,
                x2,
                y2
            ]

        # ----------------------------------------------------
        # Database information
        # ----------------------------------------------------

        info = get_ewaste_info(
            ewaste_name
        )

        detections.append({

            "raw_class": raw_name,

            "ewaste_name":
                ewaste_name,

            "confidence":
                confidence_value,

            "bbox":
                bbox,

            "source":
                "Roboflow",

            "sources":
                ["Roboflow"],

            "category":
                info["category"],

            "materials":
                info["materials"],

            "handling_concern":
                info["handling_concern"],

            "recommended_action":
                info["recommended_action"],

            "reuse_guidance":
                info["reuse_guidance"],

            "disposal_guidance":
                info["disposal_guidance"]
        })

    return detections

def _run_roboflow_tile(
    image,
    x1,
    y1,
    x2,
    y2,
    api_key,
    confidence=0.15
):

    tile = image.crop(
        (
            int(x1),
            int(y1),
            int(x2),
            int(y2)
        )
    )

    tile_detections = roboflow_infer(
        image=tile,
        api_key=api_key,
        model_id=MODEL_ID,
        confidence=confidence
    )

    detections = []

    for detection in tile_detections:

        bbox = detection.get(
            "bbox"
        )

        if not bbox:
            continue

        bx1, by1, bx2, by2 = bbox

        # ----------------------------------------------------
        # Convert tile coordinates
        # to original image coordinates
        # ----------------------------------------------------

        detection["bbox"] = [

            float(bx1 + x1),

            float(by1 + y1),

            float(bx2 + x1),

            float(by2 + y1)
        ]

        detection["source"] = (
            "Roboflow-Adaptive"
        )

        detection["sources"] = [
            "Roboflow-Adaptive"
        ]

        detections.append(
            detection
        )

    return detections

def calculate_iou(box_a, box_b):
    """
    Calculate Intersection over Union.
    Boxes must be:
        [x1, y1, x2, y2]
    """

    box_a = normalize_bbox(box_a)
    box_b = normalize_bbox(box_b)

    if box_a is None or box_b is None:
        return 0.0

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    # Intersection
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection_width = max(0.0, ix2 - ix1)
    intersection_height = max(0.0, iy2 - iy1)

    intersection_area = (
        intersection_width * intersection_height
    )

    # Areas
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union_area = area_a + area_b - intersection_area

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area

def find_dense_regions(
    detections,
    image_width,
    image_height,
    grid_size=768,
    min_nearby=2
):

    if not detections:
        return []

    regions = []

    # --------------------------------------------------------
    # Check each detection
    # --------------------------------------------------------

    for detection in detections:

        bbox = detection.get(
            "bbox"
        )

        if not bbox:
            continue

        x1, y1, x2, y2 = bbox

        center_x = (
            x1 + x2
        ) / 2

        center_y = (
            y1 + y2
        ) / 2

        nearby_count = 0

        # ----------------------------------------------------
        # Count nearby detections
        # ----------------------------------------------------

        for other in detections:

            if other is detection:
                continue

            other_bbox = other.get(
                "bbox"
            )

            if not other_bbox:
                continue

            ox1, oy1, ox2, oy2 = (
                other_bbox
            )

            other_cx = (
                ox1 + ox2
            ) / 2

            other_cy = (
                oy1 + oy2
            ) / 2

            distance = math.sqrt(
                (
                    center_x
                    - other_cx
                ) ** 2
                +
                (
                    center_y
                    - other_cy
                ) ** 2
            )

            if distance <= grid_size:

                nearby_count += 1

        # ----------------------------------------------------
        # Dense region
        # ----------------------------------------------------

        if nearby_count >= min_nearby:

            region_x1 = max(
                0,
                int(
                    center_x
                    - grid_size / 2
                )
            )

            region_y1 = max(
                0,
                int(
                    center_y
                    - grid_size / 2
                )
            )

            region_x2 = min(
                image_width,
                int(
                    center_x
                    + grid_size / 2
                )
            )

            region_y2 = min(
                image_height,
                int(
                    center_y
                    + grid_size / 2
                )
            )

            regions.append([
                region_x1,
                region_y1,
                region_x2,
                region_y2
            ])

    # --------------------------------------------------------
    # Remove duplicate / overlapping regions
    # --------------------------------------------------------

    unique_regions = []

    for region in regions:

        duplicate = False

        for existing in unique_regions:

            if calculate_iou(
                region,
                existing
            ) > 0.30:

                duplicate = True
                break

        if not duplicate:

            unique_regions.append(
                region
            )

    return unique_regions

def run_adaptive_dense_inference(
    image,
    api_key,
    coarse_tile_size=768,
    coarse_overlap=0.30,
    fine_tile_size=448,
    fine_overlap=0.45,
    confidence=0.15
):

    if not isinstance(
        image,
        Image.Image
    ):

        image = Image.fromarray(
            image
        )

    image = image.convert(
        "RGB"
    )

    image_width, image_height = (
        image.size
    )

    print(
        f"Image: "
        f"{image_width} × {image_height}"
    )

    # ========================================================
    # STAGE 1 — COARSE SCAN
    # ========================================================

    print(
        "\nStage 1 — coarse scan"
    )

    print(
        f"Tile: {coarse_tile_size}px"
    )

    print(
        f"Overlap: {coarse_overlap:.0%}"
    )

    coarse_stride = max(
        1,
        int(
            coarse_tile_size
            * (
                1
                - coarse_overlap
            )
        )
    )

    coarse_detections = []

    coarse_x_positions = list(
        range(
            0,
            max(
                1,
                image_width
                - coarse_tile_size
                + 1
            ),
            coarse_stride
        )
    )

    coarse_y_positions = list(
        range(
            0,
            max(
                1,
                image_height
                - coarse_tile_size
                + 1
            ),
            coarse_stride
        )
    )

    if image_width <= coarse_tile_size:

        coarse_x_positions = [0]

    elif (
        image_width - coarse_tile_size
        not in coarse_x_positions
    ):

        coarse_x_positions.append(
            image_width
            - coarse_tile_size
        )

    if image_height <= coarse_tile_size:

        coarse_y_positions = [0]

    elif (
        image_height - coarse_tile_size
        not in coarse_y_positions
    ):

        coarse_y_positions.append(
            image_height
            - coarse_tile_size
        )

    coarse_tile_count = 0

    for y1 in coarse_y_positions:

        for x1 in coarse_x_positions:

            x2 = min(
                x1 + coarse_tile_size,
                image_width
            )

            y2 = min(
                y1 + coarse_tile_size,
                image_height
            )

            coarse_tile_count += 1

            try:

                detections = (
                    _run_roboflow_tile(
                        image,
                        x1,
                        y1,
                        x2,
                        y2,
                        api_key,
                        confidence
                    )
                )

                coarse_detections.extend(
                    detections
                )

            except Exception as e:

                print(
                    f"⚠️ Coarse tile "
                    f"{coarse_tile_count} failed: "
                    f"{e}"
                )

    print(
        f"Coarse tiles: "
        f"{coarse_tile_count}"
    )

    print(
        f"Coarse detections: "
        f"{len(coarse_detections)}"
    )

    # ========================================================
    # FIND DENSE REGIONS
    # ========================================================

    dense_regions = find_dense_regions(
        coarse_detections,
        image_width,
        image_height,
        grid_size=coarse_tile_size,
        min_nearby=2
    )

    print(
        f"Dense regions identified: "
        f"{len(dense_regions)}"
    )

    # ========================================================
    # STAGE 2 — FINE SCAN
    # ========================================================

    print(
        "\nStage 2 — fine scan"
    )

    fine_detections = []

    if dense_regions:

        fine_stride = max(
            1,
            int(
                fine_tile_size
                * (
                    1
                    - fine_overlap
                )
            )
        )

        for region in dense_regions:

            rx1, ry1, rx2, ry2 = (
                region
            )

            region_width = (
                rx2 - rx1
            )

            region_height = (
                ry2 - ry1
            )

            x_positions = list(
                range(
                    int(rx1),
                    max(
                        int(rx1) + 1,
                        int(
                            rx2
                            - fine_tile_size
                            + 1
                        )
                    ),
                    fine_stride
                )
            )

            y_positions = list(
                range(
                    int(ry1),
                    max(
                        int(ry1) + 1,
                        int(
                            ry2
                            - fine_tile_size
                            + 1
                        )
                    ),
                    fine_stride
                )
            )

            if region_width <= fine_tile_size:

                x_positions = [
                    int(rx1)
                ]

            elif (
                int(rx2 - fine_tile_size)
                not in x_positions
            ):

                x_positions.append(
                    int(
                        rx2
                        - fine_tile_size
                    )
                )

            if region_height <= fine_tile_size:

                y_positions = [
                    int(ry1)
                ]

            elif (
                int(ry2 - fine_tile_size)
                not in y_positions
            ):

                y_positions.append(
                    int(
                        ry2
                        - fine_tile_size
                    )
                )

            for y1 in y_positions:

                for x1 in x_positions:

                    x2 = min(
                        x1 + fine_tile_size,
                        image_width
                    )

                    y2 = min(
                        y1 + fine_tile_size,
                        image_height
                    )

                    try:

                        detections = (
                            _run_roboflow_tile(
                                image,
                                x1,
                                y1,
                                x2,
                                y2,
                                api_key,
                                confidence
                            )
                        )

                        fine_detections.extend(
                            detections
                        )

                    except Exception as e:

                        print(
                            f"⚠️ Fine tile failed: "
                            f"{e}"
                        )

    # --------------------------------------------------------
    # Combine
    # --------------------------------------------------------

    all_detections = (
        coarse_detections
        + fine_detections
    )

    print(
        f"Fine detections: "
        f"{len(fine_detections)}"
    )

    print(
        f"Adaptive raw detections: "
        f"{len(all_detections)}"
    )

    return all_detections

def run_adaptive_roboflow_safe(
    image,
    api_key,
    model_id=MODEL_ID,
    confidence=0.20
):
    """
    Safe wrapper around the adaptive Roboflow function.

    Handles both versions:
      - function with model_id
      - function without model_id
    """

    try:

        signature = inspect.signature(
            run_adaptive_dense_inference
        )

        parameters = signature.parameters

        kwargs = {
            "image": image,
            "api_key": api_key,
            "confidence": confidence
        }

        if "model_id" in parameters:

            kwargs["model_id"] = model_id

        result = run_adaptive_dense_inference(
            **kwargs
        )

        return result or []

    except Exception as e:

        print(
            f"⚠️ Adaptive Roboflow wrapper error: {e}"
        )

        return []

def get_detection_class(detection):
    """
    Get standardized e-waste class name.
    """
    return detection.get(
        "ewaste_name",
        detection.get(
            "raw_class",
            detection.get("class_name", "Unknown")
        )
    )

def get_detection_confidence(detection):
    """
    Safely get confidence as float.
    """
    try:
        return float(detection.get("confidence", 0.0))
    except Exception:
        return 0.0

def normalize_bbox(bbox):
    """
    Convert bbox to:
        [x1, y1, x2, y2]
    """
    if bbox is None:
        return None

    try:
        if len(bbox) != 4:
            return None

        x1, y1, x2, y2 = map(float, bbox)

        return [x1, y1, x2, y2]

    except Exception:
        return None

def merge_two_detections(primary, secondary):
    """
    Merge two detections of the SAME standardized class.

    The higher-confidence detection becomes the primary
    detection. Bounding boxes are expanded to cover both
    detections.
    """

    p = dict(primary)
    s = dict(secondary)

    p_conf = get_detection_confidence(p)
    s_conf = get_detection_confidence(s)

    p_box = normalize_bbox(p.get("bbox"))
    s_box = normalize_bbox(s.get("bbox"))

    # --------------------------------------------------------
    # Bounding box
    # --------------------------------------------------------

    if p_box is not None and s_box is not None:

        x1 = min(p_box[0], s_box[0])
        y1 = min(p_box[1], s_box[1])
        x2 = max(p_box[2], s_box[2])
        y2 = max(p_box[3], s_box[3])

        p["bbox"] = [x1, y1, x2, y2]

    elif p_box is None and s_box is not None:
        p["bbox"] = s_box

    # --------------------------------------------------------
    # Confidence
    # --------------------------------------------------------

    p["confidence"] = max(p_conf, s_conf)

    # --------------------------------------------------------
    # Sources
    # --------------------------------------------------------

    sources = []

    for detection in [p, s]:

        # Existing source
        source = detection.get("source")

        if source:
            if isinstance(source, (list, tuple, set)):
                sources.extend(list(source))
            else:
                sources.append(str(source))

        # Existing source list
        existing_sources = detection.get("sources", [])

        if isinstance(existing_sources, str):
            existing_sources = [existing_sources]

        if existing_sources:
            sources.extend(existing_sources)

    # Remove duplicates while preserving order
    unique_sources = []

    for source in sources:
        if source and source not in unique_sources:
            unique_sources.append(source)

    p["sources"] = unique_sources

    if len(unique_sources) > 1:
        p["source"] = " + ".join(unique_sources)
    elif len(unique_sources) == 1:
        p["source"] = unique_sources[0]

    # --------------------------------------------------------
    # Detection count
    # --------------------------------------------------------

    count_a = int(p.get("detection_count", 1))
    count_b = int(s.get("detection_count", 1))

    p["detection_count"] = count_a + count_b

    # --------------------------------------------------------
    # Raw classes
    # --------------------------------------------------------

    raw_classes = []

    for detection in [p, s]:

        raw_class = detection.get("raw_class")

        if raw_class:
            raw_classes.append(str(raw_class))

    unique_raw_classes = []

    for cls in raw_classes:
        if cls not in unique_raw_classes:
            unique_raw_classes.append(cls)

    if unique_raw_classes:
        p["raw_classes"] = unique_raw_classes

    # --------------------------------------------------------
    # Model agreement
    # --------------------------------------------------------

    p["model_agreement"] = len(unique_sources) > 1

    # --------------------------------------------------------
    # Supporting sources
    # --------------------------------------------------------

    p["supporting_sources"] = unique_sources

    return p

def merge_class_aware_detections(
    detections,
    iou_threshold=0.40
):
    """
    Merge overlapping detections ONLY when they belong to
    the same standardized e-waste class.

    This prevents different objects such as:

        Mobile Phone
        Calculator

    from being incorrectly merged just because their
    bounding boxes overlap.

    Parameters
    ----------
    detections : list
        Detection dictionaries.

    iou_threshold : float
        IoU required for merging same-class detections.

    Returns
    -------
    list
        Merged detections.
    """

    if not detections:
        return []

    # --------------------------------------------------------
    # Clean detections
    # --------------------------------------------------------

    cleaned = []

    for detection in detections:

        if not isinstance(detection, dict):
            continue

        bbox = normalize_bbox(
            detection.get("bbox")
        )

        if bbox is None:
            continue

        item = dict(detection)
        item["bbox"] = bbox

        if "sources" not in item:

            source = item.get("source")

            if source:
                if isinstance(source, list):
                    item["sources"] = source
                else:
                    item["sources"] = [str(source)]
            else:
                item["sources"] = []

        if "detection_count" not in item:
            item["detection_count"] = 1

        item["model_agreement"] = (
            len(item.get("sources", [])) > 1
        )

        cleaned.append(item)

    if not cleaned:
        return []

    # --------------------------------------------------------
    # Sort by confidence
    # --------------------------------------------------------

    cleaned.sort(
        key=get_detection_confidence,
        reverse=True
    )

    merged = []

    # --------------------------------------------------------
    # Merge loop
    # --------------------------------------------------------

    for detection in cleaned:

        current = dict(detection)

        current_class = get_detection_class(
            current
        )

        merged_into_existing = False

        for index, existing in enumerate(merged):

            existing_class = get_detection_class(
                existing
            )

            # IMPORTANT:
            # Never merge different classes.
            if current_class != existing_class:
                continue

            current_box = current.get("bbox")
            existing_box = existing.get("bbox")

            iou = calculate_iou(
                current_box,
                existing_box
            )

            if iou >= iou_threshold:

                merged[index] = merge_two_detections(
                    existing,
                    current
                )

                merged_into_existing = True
                break

        if not merged_into_existing:

            current["sources"] = list(
                current.get("sources", [])
            )

            current["model_agreement"] = (
                len(current["sources"]) > 1
            )

            current["supporting_sources"] = list(
                current["sources"]
            )

            merged.append(current)

    # --------------------------------------------------------
    # Final confidence sorting
    # --------------------------------------------------------

    merged.sort(
        key=get_detection_confidence,
        reverse=True
    )

    # --------------------------------------------------------
    # Add object IDs
    # --------------------------------------------------------

    for object_id, detection in enumerate(
        merged,
        start=1
    ):
        detection["object_id"] = object_id

    return merged

def get_smart_yolo_tile_settings(image):
    """
    Select YOLO tile size and overlap based on image size.
    """

    if not isinstance(image, Image.Image):
        image = Image.fromarray(
            np.array(image)
        )

    width, height = image.size
    area = width * height

    if area < 1280 * 720:

        return {
            "tile_size": 768,
            "overlap": 0.25
        }

    elif area < 1920 * 1080:

        return {
            "tile_size": 768,
            "overlap": 0.30
        }

    else:

        return {
            "tile_size": 640,
            "overlap": 0.35
        }

def flatten_sources(value):

    output = []

    if value is None:
        return output

    if isinstance(value, str):

        # Handle strings such as:
        # "YOLO11n + Roboflow + YOLO11n-Tiled"
        parts = value.split("+")

        for part in parts:
            part = part.strip()

            if part:
                output.append(part)

        return output

    if isinstance(value, (list, tuple, set)):

        for item in value:
            output.extend(flatten_sources(item))

        return output

    return output

def canonical_source_name(source):

    source = str(source).strip()

    source_lower = source.lower()

    if "yolo11n-tiled" in source_lower:
        return "YOLO11n-Tiled"

    if "roboflow-adaptive" in source_lower:
        return "Roboflow-Adaptive"

    if "roboflow" in source_lower:
        return "Roboflow"

    if "yolo11n" in source_lower:
        return "YOLO11n"

    return source

def clean_detection_source_history(detection):

    if not isinstance(detection, dict):
        return detection

    # Collect every possible source field
    raw_sources = []

    for key in [
        "source",
        "sources",
        "supporting_sources",
        "detection_source"
    ]:

        if key in detection:
            raw_sources.extend(
                flatten_sources(detection[key])
            )

    # Canonicalize + deduplicate while preserving order
    cleaned = []

    for source in raw_sources:

        source = canonical_source_name(source)

        if source not in cleaned:
            cleaned.append(source)

    # Store clean source list
    detection["sources"] = cleaned

    # Human-readable source string
    detection["source"] = " + ".join(cleaned)

    detection["detection_source"] = detection["source"]

    detection["supporting_sources"] = cleaned.copy()

    # Agreement should be based on DIFFERENT MODEL FAMILIES,
    # not simply the number of source labels.
    model_families = set()

    for source in cleaned:

        if source.startswith("YOLO11n"):
            model_families.add("YOLO11n")

        elif source.startswith("Roboflow"):
            model_families.add("Roboflow")

    detection["model_agreement"] = (
        len(model_families) >= 2
    )

    return detection

def clean_sources(detection):
    """
    Remove duplicate model/source names.

    Example:

        YOLO11n + Roboflow + YOLO11n
        ↓
        YOLO11n + Roboflow
    """

    sources = []

    # Existing sources
    existing = detection.get(
        "sources",
        []
    )

    if isinstance(existing, str):

        existing = [
            x.strip()
            for x in existing.split("+")
        ]

    for source in existing:

        source = str(source).strip()

        if source and source not in sources:
            sources.append(source)

    # Source field
    source_field = detection.get(
        "source"
    )

    if source_field:

        if isinstance(source_field, str):

            source_parts = [
                x.strip()
                for x in source_field.split("+")
            ]

        elif isinstance(
            source_field,
            (list, tuple, set)
        ):

            source_parts = list(
                source_field
            )

        else:

            source_parts = [
                str(source_field)
            ]

        for source in source_parts:

            source = str(source).strip()

            if source and source not in sources:
                sources.append(source)

    return sources

def clean_detection_sources(detection):

    item = dict(detection)

    sources = clean_sources(
        item
    )

    item["sources"] = sources

    if len(sources) == 0:

        item["source"] = "Unknown"

    elif len(sources) == 1:

        item["source"] = sources[0]

    else:

        item["source"] = " + ".join(
            sources
        )

    item["supporting_sources"] = sources

    item["model_agreement"] = (
        len(sources) >= 2
    )

    return item

def clean_all_detection_sources(
    detections
):

    cleaned = []

    for detection in detections or []:

        cleaned.append(
            clean_detection_sources(
                detection
            )
        )

    return cleaned

def clean_detection_list(detections):

    cleaned = []

    for detection in detections:

        if not isinstance(detection, dict):
            continue

        detection = clean_detection_source_history(
            detection
        )

        cleaned.append(detection)

    return cleaned

def apply_safe_verification(
    detections,
    low_confidence_threshold=0.50
):
    """
    Assign verification status based on:
    - multiple model sources
    - confidence
    - known ambiguous classes
    """

    if not detections:
        return []

    # Classes where a single generic model detection
    # should be treated cautiously.
    ambiguous_classes = {
        "Mobile Phone",
        "Smartphone",
        "Tablet",
        "Laptop",
        "Computer",
        "Monitor",
        "Television",
        "Calculator"
    }

    verified = []

    for detection in detections:

        item = dict(detection)

        confidence = get_detection_confidence(
            item
        )

        sources = item.get(
            "sources",
            []
        )

        if isinstance(sources, str):
            sources = [sources]

        sources = list(dict.fromkeys(
            sources
        ))

        item["sources"] = sources
        item["supporting_sources"] = sources

        # ----------------------------------------------------
        # Multiple independent sources
        # ----------------------------------------------------

        if len(sources) >= 2:

            item["verification_status"] = (
                "Verified by multiple models"
            )

            item["model_agreement"] = True

        # ----------------------------------------------------
        # Low confidence
        # ----------------------------------------------------

        elif confidence < low_confidence_threshold:

            item["verification_status"] = (
                "Low Confidence"
            )

            item["model_agreement"] = False

        # ----------------------------------------------------
        # Ambiguous single-model detection
        # ----------------------------------------------------

        elif get_detection_class(item) in ambiguous_classes:

            item["verification_status"] = (
                "Needs verification"
            )

            item["model_agreement"] = False

        # ----------------------------------------------------
        # Normal single-model detection
        # ----------------------------------------------------

        else:

            item["verification_status"] = (
                "Detected — Single Model"
            )

            item["model_agreement"] = False

        verified.append(item)

    return verified

def apply_safe_verification_v2(detections):

    detections = clean_detection_list(detections)

    for detection in detections:

        confidence = float(
            detection.get(
                "confidence",
                detection.get("conf", 0)
            )
        )

        sources = detection.get(
            "sources",
            []
        )

        model_agreement = bool(
            detection.get(
                "model_agreement",
                False
            )
        )

        if confidence < 0.50:

            status = "Low Confidence"

        elif model_agreement:

            status = "Verified by multiple models"

        else:

            status = "Detected — Single Model"

        detection["verification_status"] = status

        detection["model_agreement"] = model_agreement

        detection["supporting_sources"] = sources.copy()

    return detections

def run_complete_detection(
    image,
    model,
    api_key,
    model_id=MODEL_ID,
    yolo_confidence=0.15,
    roboflow_confidence=0.20,
    merge_iou=0.40
):
    """
    Complete E-Waste Vision detection pipeline.

    Pipeline:

        YOLO Full
             ↓
        YOLO Tiled
             ↓
        Roboflow Full
             ↓
        Roboflow Adaptive
             ↓
        Class-Aware IoU Merge
             ↓
        Verification
             ↓
        Object IDs
             ↓
        Final Detections
    """

    if image is None:
        return {
            "yolo_full": [],
            "yolo_tiled": [],
            "roboflow_full": [],
            "roboflow_adaptive": [],
            "all_raw": [],
            "final_detections": [],
            "counts": {},
            "total_objects": 0
        }

    if not isinstance(image, Image.Image):

        image = Image.fromarray(
            np.array(image)
        )

    image = image.convert("RGB")

    # --------------------------------------------------------
    # 1. YOLO FULL
    # --------------------------------------------------------

    print("1/6 Running YOLO11n full-image detection...")

    yolo_full = run_yolo_full_inference(
        image,
        model,
        confidence=yolo_confidence
    )

    print(
        f"   YOLO full: {len(yolo_full)} detections"
    )

    # --------------------------------------------------------
    # 2. YOLO TILED
    # --------------------------------------------------------

    print("2/6 Running YOLO11n tiled detection...")

    tile_settings = get_smart_yolo_tile_settings(
        image
    )

    yolo_tiled = run_yolo_tiled_inference(
        image=image,
        model=model,
        tile_size=tile_settings["tile_size"],
        overlap=tile_settings["overlap"],
        confidence=yolo_confidence
    )

    print(
        f"   YOLO tiled: {len(yolo_tiled)} detections"
    )

    # --------------------------------------------------------
    # 3. ROBOFLOW FULL
    # --------------------------------------------------------

    print("3/6 Running Roboflow full-image detection...")

    roboflow_full = []

    try:

        roboflow_full = roboflow_infer(
            image=image,
            api_key=api_key,
            model_id=model_id,
            confidence=roboflow_confidence
        )

    except Exception as e:

        print(
            f"   ⚠️ Roboflow full error: {e}"
        )

    print(
        f"   Roboflow full: {len(roboflow_full)} detections"
    )

    # --------------------------------------------------------
    # 4. ADAPTIVE ROBOFLOW
    # --------------------------------------------------------

    print(
        "4/6 Running adaptive Roboflow detection..."
    )

    roboflow_adaptive = []

    try:

        roboflow_adaptive = (
            run_adaptive_dense_inference(
                image=image,
                api_key=api_key,
                model_id=model_id,
                confidence=roboflow_confidence
            )
        )

    except Exception as e:

        print(
            f"   ⚠️ Adaptive Roboflow error: {e}"
        )

    print(
        f"   Roboflow adaptive: "
        f"{len(roboflow_adaptive)} detections"
    )

    # --------------------------------------------------------
    # 5. COMBINE ALL SOURCES
    # --------------------------------------------------------

    print("5/6 Merging detections...")

    all_raw = (
        yolo_full
        + yolo_tiled
        + roboflow_full
        + roboflow_adaptive
    )

    print(
        f"   Raw detections: {len(all_raw)}"
    )

    # --------------------------------------------------------
    # CLASS-AWARE MERGE
    # --------------------------------------------------------

    merged = merge_class_aware_detections(
        all_raw,
        iou_threshold=merge_iou
    )

    print(
        f"   After IoU merge: {len(merged)}"
    )

    # --------------------------------------------------------
    # VERIFICATION
    # --------------------------------------------------------

    final_detections = apply_safe_verification(
        merged
    )

    # --------------------------------------------------------
    # OBJECT IDS
    # --------------------------------------------------------

    for index, detection in enumerate(
        final_detections,
        start=1
    ):

        detection["object_id"] = index

    # --------------------------------------------------------
    # COUNTS
    # --------------------------------------------------------

    counts = Counter()

    for detection in final_detections:

        ewaste_name = get_detection_class(
            detection
        )

        counts[ewaste_name] += 1

    counts = dict(counts)

    print("6/6 Pipeline complete.")

    print()
    print(
        f"   FINAL OBJECTS: "
        f"{len(final_detections)}"
    )

    if counts:

        print("   CATEGORY COUNTS:")

        for category, count in counts.items():

            print(
                f"      • {category}: {count}"
            )

    print()

    return {
        "yolo_full": yolo_full,
        "yolo_tiled": yolo_tiled,
        "roboflow_full": roboflow_full,
        "roboflow_adaptive": roboflow_adaptive,
        "all_raw": all_raw,
        "merged": merged,
        "final_detections": final_detections,
        "counts": counts,
        "total_objects": len(final_detections),
        "tile_settings": tile_settings
    }

def run_complete_detection_fixed(
    image,
    model,
    api_key,
    model_id=MODEL_ID,
    yolo_confidence=0.15,
    roboflow_confidence=0.20,
    merge_iou=0.40
):
    """
    Corrected complete pipeline.

    Includes:
        YOLO Full
        YOLO Tiled
        Roboflow Full
        Roboflow Adaptive
        Class-aware merge
        Source cleanup
        Verification
    """

    if image is None:

        return {
            "yolo_full": [],
            "yolo_tiled": [],
            "roboflow_full": [],
            "roboflow_adaptive": [],
            "all_raw": [],
            "merged": [],
            "final_detections": [],
            "counts": {},
            "total_objects": 0
        }

    if not isinstance(
        image,
        Image.Image
    ):

        image = Image.fromarray(
            np.array(image)
        )

    image = image.convert("RGB")

    # --------------------------------------------------------
    # 1. YOLO FULL
    # --------------------------------------------------------

    print(
        "1/6 Running YOLO11n full-image detection..."
    )

    yolo_full = run_yolo_full_inference(
        image,
        model,
        confidence=yolo_confidence
    )

    yolo_full = clean_all_detection_sources(
        yolo_full
    )

    print(
        f"   YOLO full: {len(yolo_full)} detections"
    )

    # --------------------------------------------------------
    # 2. YOLO TILED
    # --------------------------------------------------------

    print(
        "2/6 Running YOLO11n tiled detection..."
    )

    tile_settings = (
        get_smart_yolo_tile_settings(
            image
        )
    )

    yolo_tiled = run_yolo_tiled_inference(
        image=image,
        model=model,
        tile_size=tile_settings["tile_size"],
        overlap=tile_settings["overlap"],
        confidence=yolo_confidence
    )

    yolo_tiled = clean_all_detection_sources(
        yolo_tiled
    )

    print(
        f"   YOLO tiled: {len(yolo_tiled)} detections"
    )

    # --------------------------------------------------------
    # 3. ROBOFLOW FULL
    # --------------------------------------------------------

    print(
        "3/6 Running Roboflow full-image detection..."
    )

    roboflow_full = []

    try:

        roboflow_full = roboflow_infer(
            image=image,
            api_key=api_key,
            model_id=model_id,
            confidence=roboflow_confidence
        )

        roboflow_full = (
            clean_all_detection_sources(
                roboflow_full
            )
        )

    except Exception as e:

        print(
            f"   ⚠️ Roboflow full error: {e}"
        )

    print(
        f"   Roboflow full: "
        f"{len(roboflow_full)} detections"
    )

    # --------------------------------------------------------
    # 4. ADAPTIVE ROBOFLOW
    # --------------------------------------------------------

    print(
        "4/6 Running adaptive Roboflow detection..."
    )

    roboflow_adaptive = (
        run_adaptive_roboflow_safe(
            image=image,
            api_key=api_key,
            model_id=model_id,
            confidence=roboflow_confidence
        )
    )

    roboflow_adaptive = (
        clean_all_detection_sources(
            roboflow_adaptive
        )
    )

    print(
        f"   Roboflow adaptive: "
        f"{len(roboflow_adaptive)} detections"
    )

    # --------------------------------------------------------
    # 5. COMBINE
    # --------------------------------------------------------

    print(
        "5/6 Merging detections..."
    )

    all_raw = (
        yolo_full
        + yolo_tiled
        + roboflow_full
        + roboflow_adaptive
    )

    print(
        f"   Raw detections: "
        f"{len(all_raw)}"
    )

    merged = merge_class_aware_detections(
        all_raw,
        iou_threshold=merge_iou
    )

    # --------------------------------------------------------
    # CLEAN SOURCES AFTER MERGE
    # --------------------------------------------------------

    merged = clean_all_detection_sources(
        merged
    )

    print(
        f"   After IoU merge: "
        f"{len(merged)}"
    )

    # --------------------------------------------------------
    # 6. VERIFICATION
    # --------------------------------------------------------

    final_detections = apply_safe_verification(
        merged
    )

    final_detections = (
        clean_all_detection_sources(
            final_detections
        )
    )

    # --------------------------------------------------------
    # OBJECT IDS
    # --------------------------------------------------------

    for index, detection in enumerate(
        final_detections,
        start=1
    ):

        detection["object_id"] = index

    # --------------------------------------------------------
    # COUNTS
    # --------------------------------------------------------

    counts = Counter()

    for detection in final_detections:

        category = get_detection_class(
            detection
        )

        counts[category] += 1

    counts = dict(counts)

    print(
        "6/6 Pipeline complete."
    )

    print()
    print(
        f"   FINAL OBJECTS: "
        f"{len(final_detections)}"
    )

    if counts:

        print(
            "   CATEGORY COUNTS:"
        )

        for category, count in counts.items():

            print(
                f"      • {category}: {count}"
            )

    return {
        "yolo_full": yolo_full,
        "yolo_tiled": yolo_tiled,
        "roboflow_full": roboflow_full,
        "roboflow_adaptive": roboflow_adaptive,
        "all_raw": all_raw,
        "merged": merged,
        "final_detections": final_detections,
        "counts": counts,
        "total_objects": len(
            final_detections
        ),
        "tile_settings": tile_settings
    }

def draw_detections(
    image,
    detections,
    show_confidence=True,
    show_source=True
):
    """
    Draw bounding boxes and detection information
    on the image.
    """

    if image is None:
        return None

    if not isinstance(image, Image.Image):
        image = Image.fromarray(
            np.array(image)
        )

    annotated = image.convert("RGB").copy()

    draw = ImageDraw.Draw(annotated)

    # --------------------------------------------------------
    # Font
    # --------------------------------------------------------

    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            16
        )

        small_font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            13
        )

    except Exception:

        font = ImageFont.load_default()
        small_font = ImageFont.load_default()

    # --------------------------------------------------------
    # Draw each detection
    # --------------------------------------------------------

    for detection in detections or []:

        bbox = detection.get("bbox")

        if bbox is None or len(bbox) != 4:
            continue

        try:

            x1, y1, x2, y2 = map(
                int,
                map(float, bbox)
            )

        except Exception:

            continue

        name = get_detection_class(
            detection
        )

        confidence = get_detection_confidence(
            detection
        )

        object_id = detection.get(
            "object_id",
            "?"
        )

        status = detection.get(
            "verification_status",
            "Detected"
        )

        source = detection.get(
            "source",
            "Unknown"
        )

        # ----------------------------------------------------
        # Bounding box
        # ----------------------------------------------------

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="red",
            width=3
        )

        # ----------------------------------------------------
        # Main label
        # ----------------------------------------------------

        label = f"#{object_id} {name}"

        if show_confidence:
            label += f" | {confidence:.0%}"

        # ----------------------------------------------------
        # Background for label
        # ----------------------------------------------------

        try:

            label_bbox = draw.textbbox(
                (x1, y1),
                label,
                font=font
            )

            label_width = (
                label_bbox[2] - label_bbox[0]
            )

            label_height = (
                label_bbox[3] - label_bbox[1]
            )

        except Exception:

            label_width = len(label) * 9
            label_height = 20

        label_y = max(
            0,
            y1 - label_height - 8
        )

        draw.rectangle(
            [
                x1,
                label_y,
                x1 + label_width + 10,
                label_y + label_height + 6
            ],
            fill="red"
        )

        draw.text(
            (x1 + 5, label_y + 3),
            label,
            fill="white",
            font=font
        )

        # ----------------------------------------------------
        # Source / verification text
        # ----------------------------------------------------

        if show_source:

            info_text = (
                f"{source} | {status}"
            )

            info_y = y2 + 4

            # Keep text inside image
            if info_y > annotated.height - 25:
                info_y = max(
                    0,
                    y1 + 4
                )

            try:

                info_bbox = draw.textbbox(
                    (x1, info_y),
                    info_text,
                    font=small_font
                )

                info_width = (
                    info_bbox[2] - info_bbox[0]
                )

            except Exception:

                info_width = len(info_text) * 7

            draw.rectangle(
                [
                    x1,
                    info_y,
                    min(
                        annotated.width,
                        x1 + info_width + 8
                    ),
                    info_y + 20
                ],
                fill="black"
            )

            draw.text(
                (x1 + 4, info_y + 2),
                info_text,
                fill="white",
                font=small_font
            )

    return annotated

def build_report_dataframe(
    detections
):
    """
    Convert final detections into a management-report
    DataFrame.
    """

    rows = []

    for detection in detections or []:

        ewaste_name = get_detection_class(
            detection
        )

        confidence = get_detection_confidence(
            detection
        )

        info = get_ewaste_info(
            ewaste_name
        )

        sources = detection.get(
            "sources",
            []
        )

        if isinstance(sources, str):
            sources = [sources]

        sources_text = ", ".join(
            str(s)
            for s in sources
        )

        row = {
            "Object ID": detection.get(
                "object_id",
                ""
            ),

            "Detected Object": ewaste_name,

            "Confidence": round(
                confidence * 100,
                2
            ),

            "Detection Source": detection.get(
                "source",
                "Unknown"
            ),

            "Category": info.get(
                "category",
                "Electronic Waste"
            ),

            "Materials": info.get(
                "materials",
                "Not specified"
            ),

            "Handling Concern": info.get(
                "risk",
                info.get(
                    "handling_concern",
                    "Handle carefully"
                )
            ),

            "Recommended Action": info.get(
                "recommended_action",
                "Send to authorized e-waste recycler"
            ),

            "Reuse Guidance": info.get(
                "reuse",
                info.get(
                    "reuse_guidance",
                    "Assess condition before reuse"
                )
            ),

            "Disposal Guidance": info.get(
                "disposal",
                info.get(
                    "disposal_guidance",
                    "Use an authorized e-waste collection facility"
                )
            ),

            "Verification Status": detection.get(
                "verification_status",
                "Detected"
            ),

            "Model Agreement": (
                "Yes"
                if detection.get(
                    "model_agreement",
                    False
                )
                else "No"
            ),

            "Supporting Sources": sources_text
        }

        rows.append(row)

    columns = [
        "Object ID",
        "Detected Object",
        "Confidence",
        "Detection Source",
        "Category",
        "Materials",
        "Handling Concern",
        "Recommended Action",
        "Reuse Guidance",
        "Disposal Guidance",
        "Verification Status",
        "Model Agreement",
        "Supporting Sources"
    ]

    return pd.DataFrame(
        rows,
        columns=columns
    )

def save_csv_report(
    detections,
    output_path="./outputs/e_waste_report.csv"
):
    """
    Save detection results as CSV.
    """

    df = build_report_dataframe(
        detections
    )

    df.to_csv(
        output_path,
        index=False
    )

    return output_path, df

def create_pdf_report(
    detections,
    output_path="./outputs/e_waste_management_report.pdf",
    image=None,
    title="E-Waste Management Report"
):
    """
    Create a professional PDF management report.
    """

    detections = detections or []

    df = build_report_dataframe(
        detections
    )

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=12 * mm,
        leftMargin=12 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        fontSize=20,
        leading=24,
        spaceAfter=10
    )

    heading_style = ParagraphStyle(
        "ReportHeading",
        parent=styles["Heading2"],
        fontSize=13,
        leading=16,
        spaceBefore=8,
        spaceAfter=6
    )

    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["BodyText"],
        fontSize=8.5,
        leading=11
    )

    small_style = ParagraphStyle(
        "ReportSmall",
        parent=styles["BodyText"],
        fontSize=7,
        leading=9
    )

    story = []

    # --------------------------------------------------------
    # Title
    # --------------------------------------------------------

    story.append(
        Paragraph(
            "♻️ E-Waste Management Report",
            title_style
        )
    )

    story.append(
        Paragraph(
            "E-Waste Vision — AI-Based Detection and "
            "Management Analysis",
            body_style
        )
    )

    story.append(
        Spacer(1, 8)
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    story.append(
        Paragraph(
            "Detection Summary",
            heading_style
        )
    )

    total_objects = len(
        detections
    )

    verified_count = sum(
        1
        for d in detections
        if d.get(
            "verification_status"
        ) == "Verified by multiple models"
    )

    low_conf_count = sum(
        1
        for d in detections
        if d.get(
            "verification_status"
        ) == "Low Confidence"
    )

    category_counts = Counter(
        get_detection_class(d)
        for d in detections
    )

    summary_data = [
        ["Metric", "Value"],
        [
            "Total Objects Detected",
            str(total_objects)
        ],
        [
            "Verified by Multiple Models",
            str(verified_count)
        ],
        [
            "Low Confidence",
            str(low_conf_count)
        ],
        [
            "Unique E-Waste Categories",
            str(len(category_counts))
        ]
    ]

    summary_table = Table(
        summary_data,
        colWidths=[
            80 * mm,
            45 * mm
        ]
    )

    summary_table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#333333")
            ),
            (
                "TEXTCOLOR",
                (0, 0),
                (-1, 0),
                colors.white
            ),
            (
                "FONTNAME",
                (0, 0),
                (-1, 0),
                "Helvetica-Bold"
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.grey
            ),
            (
                "FONTNAME",
                (0, 1),
                (-1, -1),
                "Helvetica"
            ),
            (
                "FONTSIZE",
                (0, 0),
                (-1, -1),
                8
            ),
            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "TOP"
            ),
            (
                "ROWBACKGROUNDS",
                (0, 1),
                (-1, -1),
                [
                    colors.white,
                    colors.HexColor("#f2f2f2")
                ]
            )
        ])
    )

    story.append(
        summary_table
    )

    story.append(
        Spacer(1, 10)
    )

    # --------------------------------------------------------
    # Category summary
    # --------------------------------------------------------

    if category_counts:

        story.append(
            Paragraph(
                "Detected Categories",
                heading_style
            )
        )

        category_data = [
            ["E-Waste Category", "Objects"]
        ]

        for category, count in sorted(
            category_counts.items()
        ):
            category_data.append([
                str(category),
                str(count)
            ])

        category_table = Table(
            category_data,
            colWidths=[
                100 * mm,
                25 * mm
            ]
        )

        category_table.setStyle(
            TableStyle([
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#333333")
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white
                ),
                (
                    "FONTNAME",
                    (0, 0),
                    (-1, 0),
                    "Helvetica-Bold"
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.grey
                ),
                (
                    "FONTSIZE",
                    (0, 0),
                    (-1, -1),
                    8
                ),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [
                        colors.white,
                        colors.HexColor("#f2f2f2")
                    ]
                )
            ])
        )

        story.append(
            category_table
        )

        story.append(
            Spacer(1, 10)
        )

    # --------------------------------------------------------
    # Detection details
    # --------------------------------------------------------

    story.append(
        Paragraph(
            "Detection Details",
            heading_style
        )
    )

    if df.empty:

        story.append(
            Paragraph(
                "No e-waste objects were detected.",
                body_style
            )
        )

    else:

        table_data = [[
            "ID",
            "Object",
            "Confidence",
            "Source",
            "Verification"
        ]]

        for _, row in df.iterrows():

            table_data.append([
                str(row["Object ID"]),
                str(row["Detected Object"]),
                f'{row["Confidence"]:.2f}%',
                str(row["Detection Source"]),
                str(row["Verification Status"])
            ])

        details_table = Table(
            table_data,
            colWidths=[
                10 * mm,
                35 * mm,
                22 * mm,
                35 * mm,
                65 * mm
            ],
            repeatRows=1
        )

        details_table.setStyle(
            TableStyle([
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#333333")
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white
                ),
                (
                    "FONTNAME",
                    (0, 0),
                    (-1, 0),
                    "Helvetica-Bold"
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.35,
                    colors.grey
                ),
                (
                    "FONTSIZE",
                    (0, 0),
                    (-1, -1),
                    6.5
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "TOP"
                ),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [
                        colors.white,
                        colors.HexColor("#f2f2f2")
                    ]
                )
            ])
        )

        story.append(
            details_table
        )

    # --------------------------------------------------------
    # Detailed management information
    # --------------------------------------------------------

    if not df.empty:

        story.append(
            PageBreak()
        )

        story.append(
            Paragraph(
                "E-Waste Management Recommendations",
                heading_style
            )
        )

        for _, row in df.iterrows():

            story.append(
                Paragraph(
                    f"<b>Object #{row['Object ID']} — "
                    f"{row['Detected Object']}</b>",
                    body_style
                )
            )

            detail_data = [
                [
                    "Confidence",
                    f"{row['Confidence']:.2f}%"
                ],
                [
                    "Materials",
                    str(row["Materials"])
                ],
                [
                    "Handling Concern",
                    str(row["Handling Concern"])
                ],
                [
                    "Recommended Action",
                    str(row["Recommended Action"])
                ],
                [
                    "Reuse Guidance",
                    str(row["Reuse Guidance"])
                ],
                [
                    "Disposal Guidance",
                    str(row["Disposal Guidance"])
                ],
                [
                    "Verification",
                    str(row["Verification Status"])
                ],
                [
                    "Model Agreement",
                    str(row["Model Agreement"])
                ],
                [
                    "Supporting Sources",
                    str(row["Supporting Sources"])
                ]
            ]

            formatted_detail_data = []

            for label, value in detail_data:

                formatted_detail_data.append([
                    Paragraph(
                        f"<b>{label}</b>",
                        small_style
                    ),
                    Paragraph(
                        str(value),
                        small_style
                    )
                ])

            detail_table = Table(
                formatted_detail_data,
                colWidths=[
                    42 * mm,
                    130 * mm
                ]
            )

            detail_table.setStyle(
                TableStyle([
                    (
                        "GRID",
                        (0, 0),
                        (-1, -1),
                        0.35,
                        colors.grey
                    ),
                    (
                        "BACKGROUND",
                        (0, 0),
                        (0, -1),
                        colors.HexColor("#eeeeee")
                    ),
                    (
                        "VALIGN",
                        (0, 0),
                        (-1, -1),
                        "TOP"
                    ),
                    (
                        "LEFTPADDING",
                        (0, 0),
                        (-1, -1),
                        5
                    ),
                    (
                        "RIGHTPADDING",
                        (0, 0),
                        (-1, -1),
                        5
                    ),
                    (
                        "TOPPADDING",
                        (0, 0),
                        (-1, -1),
                        4
                    ),
                    (
                        "BOTTOMPADDING",
                        (0, 0),
                        (-1, -1),
                        4
                    )
                ])
            )

            story.append(
                detail_table
            )

            story.append(
                Spacer(1, 8)
            )

    # --------------------------------------------------------
    # Final note
    # --------------------------------------------------------

    story.append(
        Spacer(1, 10)
    )

    story.append(
        Paragraph(
            "<b>Important:</b> AI detection results should be "
            "treated as an assessment aid. Items with low "
            "confidence or requiring verification should be "
            "manually checked before disposal or recycling.",
            body_style
        )
    )

    # --------------------------------------------------------
    # Build PDF
    # --------------------------------------------------------

    doc.build(
        story
    )

    return output_path
