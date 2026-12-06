"""E-waste device knowledge database."""

from __future__ import annotations

EWASTE_DATABASE: dict[str, dict[str, str]] = {
    "Laptop": {
        "category": "Computing Device",
        "materials": "Aluminium, plastics, copper, glass, lithium-ion battery",
        "handling_concern": "Battery and electronic components require controlled recycling.",
        "recommended_action": "Data wipe, refurbish if functional, otherwise send to authorized e-waste recycler.",
        "reuse_guidance": "Check battery, storage and display before refurbishment.",
        "disposal_guidance": "Do not dispose with household waste.",
    },
    "Desktop Computer": {
        "category": "Computing Device",
        "materials": "Steel, aluminium, plastics, copper, PCBs",
        "handling_concern": "Contains electronic components and potentially recoverable metals.",
        "recommended_action": "Reuse, refurbish or send to an authorized recycler.",
        "reuse_guidance": "Upgrade RAM/storage where practical.",
        "disposal_guidance": "Use an authorized e-waste collection channel.",
    },
    "Keyboard": {
        "category": "Computer Peripheral",
        "materials": "ABS plastic, copper, electronic components",
        "handling_concern": "Plastic housing and electronic circuit components.",
        "recommended_action": "Reuse if functional; otherwise recycle.",
        "reuse_guidance": "Clean and test keys before disposal.",
        "disposal_guidance": "Send to an e-waste recycler.",
    },
    "Mouse": {
        "category": "Computer Peripheral",
        "materials": "Plastic, copper, electronic components",
        "handling_concern": "Electronic components and plastic housing.",
        "recommended_action": "Reuse if functional or recycle.",
        "reuse_guidance": "Test buttons and sensor.",
        "disposal_guidance": "Do not burn or landfill.",
    },
    "Mobile Phone": {
        "category": "Communication Device",
        "materials": "Glass, aluminium, plastics, copper, lithium-ion battery, PCBs",
        "handling_concern": "Lithium-ion battery and valuable electronic components.",
        "recommended_action": "Back up and erase data, then refurbish or recycle.",
        "reuse_guidance": "Factory reset and verify battery condition.",
        "disposal_guidance": "Use an authorized electronics collection point.",
    },
    "Smartphone": {
        "category": "Communication Device",
        "materials": "Glass, aluminium, plastics, copper, lithium-ion battery, PCBs",
        "handling_concern": "Battery and electronic components require responsible recycling.",
        "recommended_action": "Erase personal data and recycle or refurbish.",
        "reuse_guidance": "Check display, battery and charging port.",
        "disposal_guidance": "Use authorized e-waste collection.",
    },
    "Tablet": {
        "category": "Communication Device",
        "materials": "Glass, aluminium, plastics, lithium-ion battery, PCBs",
        "handling_concern": "Battery and display components.",
        "recommended_action": "Factory reset and refurbish or recycle.",
        "reuse_guidance": "Check battery and touchscreen.",
        "disposal_guidance": "Send to authorized e-waste recycling.",
    },
    "Television": {
        "category": "Display Device",
        "materials": "Glass, plastics, metals, PCBs",
        "handling_concern": "Large electronic assembly and display components.",
        "recommended_action": "Repair/reuse if possible, otherwise recycle.",
        "reuse_guidance": "Test display and power system.",
        "disposal_guidance": "Use authorized e-waste collection.",
    },
    "CRT TV": {
        "category": "Display Device",
        "materials": "Lead-containing glass, metals, plastics, PCBs",
        "handling_concern": "CRT glass requires specialized handling.",
        "recommended_action": "Send directly to an authorized e-waste recycler.",
        "reuse_guidance": "Reuse only if professionally assessed.",
        "disposal_guidance": "Never break or dismantle casually.",
    },
    "Monitor": {
        "category": "Display Device",
        "materials": "Glass, plastics, metals, PCBs",
        "handling_concern": "Display and electronic components.",
        "recommended_action": "Repair/reuse where possible, otherwise recycle.",
        "reuse_guidance": "Test panel and ports.",
        "disposal_guidance": "Use an authorized e-waste recycler.",
    },
    "HDD": {
        "category": "Storage Device",
        "materials": "Aluminium, steel, magnets, PCBs",
        "handling_concern": "Potentially contains personal data.",
        "recommended_action": "Securely erase or destroy data before recycling.",
        "reuse_guidance": "Test drive health before reuse.",
        "disposal_guidance": "Recycle through an authorized channel.",
    },
    "SSD": {
        "category": "Storage Device",
        "materials": "Silicon, copper, plastics, PCBs",
        "handling_concern": "Stored personal data.",
        "recommended_action": "Securely erase data before reuse or recycling.",
        "reuse_guidance": "Check drive health.",
        "disposal_guidance": "Use an authorized e-waste recycler.",
    },
    "Battery": {
        "category": "Power Component",
        "materials": "Lithium compounds, nickel, cobalt, copper, plastics",
        "handling_concern": "Fire and chemical hazards if damaged.",
        "recommended_action": "Keep away from heat and send to battery/e-waste collection.",
        "reuse_guidance": "Only reuse batteries that pass appropriate safety checks.",
        "disposal_guidance": "Never place in general household waste.",
    },
    "Charger": {
        "category": "Power Accessory",
        "materials": "Copper, plastics, electronic components",
        "handling_concern": "Electronic components and insulation.",
        "recommended_action": "Reuse if safe; otherwise recycle.",
        "reuse_guidance": "Check cable and casing for damage.",
        "disposal_guidance": "Send to an e-waste collection point.",
    },
    "Power Adapter": {
        "category": "Power Accessory",
        "materials": "Copper, plastics, ferrite, PCBs",
        "handling_concern": "Electrical components.",
        "recommended_action": "Reuse if safe and compatible; otherwise recycle.",
        "reuse_guidance": "Inspect insulation and connector.",
        "disposal_guidance": "Recycle as electronic waste.",
    },
    "Power Supply": {
        "category": "Power Component",
        "materials": "Steel, copper, aluminium, PCBs",
        "handling_concern": "Electrical components and capacitors.",
        "recommended_action": "Reuse or recycle through authorized channels.",
        "reuse_guidance": "Only test by qualified personnel.",
        "disposal_guidance": "Do not dismantle casually.",
    },
    "PCB": {
        "category": "Electronic Component",
        "materials": "Fiberglass, copper, solder, electronic components",
        "handling_concern": "Contains recoverable metals and electronic materials.",
        "recommended_action": "Send to specialized e-waste recycling.",
        "reuse_guidance": "Reuse only after technical testing.",
        "disposal_guidance": "Do not burn or landfill.",
    },
    "Circuit Board": {
        "category": "Electronic Component",
        "materials": "Fiberglass, copper, solder, electronic components",
        "handling_concern": "Electronic components and recoverable metals.",
        "recommended_action": "Recycle through an authorized facility.",
        "reuse_guidance": "Test before reuse.",
        "disposal_guidance": "Avoid informal dismantling.",
    },
    "Electronic Component": {
        "category": "Electronic Component",
        "materials": "Metals, plastics, semiconductor materials",
        "handling_concern": "Electronic components require controlled recycling.",
        "recommended_action": "Reuse where possible or recycle.",
        "reuse_guidance": "Test component before reuse.",
        "disposal_guidance": "Use an authorized e-waste recycler.",
    },
    "Router": {
        "category": "Networking Device",
        "materials": "Plastics, copper, PCBs",
        "handling_concern": "Electronic components.",
        "recommended_action": "Reset and reuse if functional; otherwise recycle.",
        "reuse_guidance": "Factory reset before transfer.",
        "disposal_guidance": "Recycle through an e-waste collection point.",
    },
    "Modem": {
        "category": "Networking Device",
        "materials": "Plastics, copper, PCBs",
        "handling_concern": "Electronic components.",
        "recommended_action": "Reset and reuse or recycle.",
        "reuse_guidance": "Remove account/network configuration.",
        "disposal_guidance": "Use authorized e-waste collection.",
    },
    "Printer": {
        "category": "Office Electronics",
        "materials": "Plastics, metals, PCBs, motors",
        "handling_concern": "Electronic and mechanical components.",
        "recommended_action": "Repair/reuse where possible, otherwise recycle.",
        "reuse_guidance": "Check print mechanism and connectivity.",
        "disposal_guidance": "Use authorized e-waste recycling.",
    },
    "Scanner": {
        "category": "Office Electronics",
        "materials": "Plastics, glass, metals, PCBs",
        "handling_concern": "Electronic and mechanical components.",
        "recommended_action": "Reuse or recycle.",
        "reuse_guidance": "Test scanning mechanism.",
        "disposal_guidance": "Send to authorized e-waste recycling.",
    },
    "USB Flash Drive": {
        "category": "Storage Device",
        "materials": "Plastic/metal casing, NAND flash, PCB",
        "handling_concern": "May contain personal data.",
        "recommended_action": "Securely erase data before reuse or recycling.",
        "reuse_guidance": "Format and test storage.",
        "disposal_guidance": "Recycle as electronic waste.",
    },
    "Memory Card": {
        "category": "Storage Device",
        "materials": "Plastic, silicon, copper, PCB",
        "handling_concern": "May contain personal data.",
        "recommended_action": "Erase data before disposal.",
        "reuse_guidance": "Format and test card.",
        "disposal_guidance": "Recycle through e-waste collection.",
    },
    "Cable": {
        "category": "Electronic Accessory",
        "materials": "Copper, aluminium, PVC/plastic",
        "handling_concern": "Plastic insulation and recoverable metals.",
        "recommended_action": "Reuse or recycle.",
        "reuse_guidance": "Test continuity and connectors.",
        "disposal_guidance": "Recycle through an e-waste facility.",
    },
    "USB Cable": {
        "category": "Electronic Accessory",
        "materials": "Copper, plastics, insulation",
        "handling_concern": "Recoverable copper and plastic insulation.",
        "recommended_action": "Reuse or recycle.",
        "reuse_guidance": "Test charging/data transfer.",
        "disposal_guidance": "Recycle as e-waste.",
    },
    "Calculator": {
        "category": "Electronic Device",
        "materials": "Plastic, LCD, PCB, battery, copper",
        "handling_concern": "Small electronic components and battery.",
        "recommended_action": "Reuse if functional; otherwise recycle.",
        "reuse_guidance": "Check display, keys and battery.",
        "disposal_guidance": "Send to an e-waste collection point.",
    },
}

UNKNOWN_DEVICE_INFO: dict[str, str] = {
    "category": "Unknown / Unsupported",
    "materials": "Unverified (object not in e-waste catalog)",
    "handling_concern": "Object class could not be mapped to a supported e-waste category.",
    "recommended_action": "Manual verification required before handling or recycling.",
    "reuse_guidance": "Inspect physically to confirm whether this item is electronic waste.",
    "disposal_guidance": "Do not apply automated recycling guidance without manual verification.",
}


def get_ewaste_info(ewaste_name: str) -> dict[str, str]:
    """Return structured knowledge base information for a canonical e-waste name."""
    if ewaste_name in EWASTE_DATABASE:
        return dict(EWASTE_DATABASE[ewaste_name])
    lowered = ewaste_name.strip().lower()
    for key, val in EWASTE_DATABASE.items():
        if key.lower() == lowered:
            return dict(val)
    return dict(UNKNOWN_DEVICE_INFO)


def search_ewaste_database(query: str = "", category: str = "All") -> list[dict[str, str]]:
    """Search and filter the e-waste knowledge base."""
    q = query.strip().lower()
    results: list[dict[str, str]] = []
    for name, info in EWASTE_DATABASE.items():
        if category != "All" and info["category"] != category:
            continue
        if q:
            haystack = " ".join([name, *info.values()]).lower()
            if q not in haystack:
                continue
        results.append({"device": name, **info})
    return results
