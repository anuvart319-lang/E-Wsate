"""Class name normalization and mapping to canonical e-waste categories."""

from __future__ import annotations

import re

CLASS_MAPPING: dict[str, str] = {
    "laptop": "Laptop",
    "notebook": "Laptop",
    "desktop": "Desktop Computer",
    "computer": "Desktop Computer",
    "monitor": "Monitor",
    "keyboard": "Keyboard",
    "computer keyboard": "Keyboard",
    "mouse": "Mouse",
    "computer mouse": "Mouse",
    "cell phone": "Mobile Phone",
    "mobile phone": "Mobile Phone",
    "smartphone": "Smartphone",
    "phone": "Mobile Phone",
    "tablet": "Tablet",
    "tv": "Television",
    "television": "Television",
    "crt tv": "CRT TV",
    "hard disk": "HDD",
    "hard drive": "HDD",
    "hdd": "HDD",
    "ssd": "SSD",
    "usb": "USB Flash Drive",
    "usb drive": "USB Flash Drive",
    "usb flash drive": "USB Flash Drive",
    "memory card": "Memory Card",
    "battery": "Battery",
    "charger": "Charger",
    "power adapter": "Power Adapter",
    "adapter": "Power Adapter",
    "power supply": "Power Supply",
    "pcb": "PCB",
    "circuit board": "Circuit Board",
    "electronic component": "Electronic Component",
    "router": "Router",
    "modem": "Modem",
    "printer": "Printer",
    "scanner": "Scanner",
    "calculator": "Calculator",
    "cable": "Cable",
    "usb cable": "USB Cable",
}


def normalize_class_name(raw_name: str | None) -> str:
    """Normalize a raw detector class label into lowercase space-separated form."""
    if not raw_name:
        return ""
    cleaned = re.sub(r"[_-]+", " ", str(raw_name).strip().lower())
    return re.sub(r"\s+", " ", cleaned)
