# Automatic annotator labels (large language model) on the 100 VAAS units, written from the unit text, title and
# context only, without access to gold_verify while labelling. Same codebook as the blind file.
POS = {1, 4, 5, 7, 10, 11, 13, 15, 19, 20, 22, 23, 25, 27, 30, 31, 32, 33, 35, 37, 39, 42, 44, 45, 47, 48, 51, 53, 54,
       55, 57, 59, 60, 62, 66, 67, 68, 69, 70, 73, 75, 76, 78, 81, 82, 83, 90, 93, 99, 100}
UNSURE = {1, 14, 19, 22, 38, 41, 46, 51, 55, 57, 58, 64, 69, 76, 92, 94, 96, 99}
REASON = {
 1: "Lettuce varieties from cold areas grown hydroponically (weak)", 2: "City plan and targets", 3: "Proposed solutions",
 4: "Household feeds cows composted straw with probiotics", 5: "Farmers apply IPM and water management",
 6: "Action plan goals", 7: "Cooperative produces 40 ha of organic rice", 8: "Expectation for 2026", 9: "Forum statement",
 10: "Cooperative imposes technical procedures and grafted varieties", 11: "No chemical fertiliser, expanded net houses",
 12: "Staff capacity limited", 13: "IoT, drones widely adopted in China", 14: "Practice named only in the context",
 15: "Livestock-slaughterhouse linkage models formed", 16: "Start-up investment", 17: "Role statement",
 18: "Tax law", 19: "Farmers registered certified seed for organic rice this season (borderline)",
 20: "Hamlets use solar power", 21: "Visitors, no practice", 22: "Experts introduced varieties and technologies",
 23: "Household applies rolling production and diversification", 24: "Commune administration, handicrafts",
 25: "Trellis house, automatic sprinkler, hanging racks for mushrooms", 26: "Health statistics",
 27: "Cooperative implemented organic coffee project", 28: "Plan for a farm-visit service", 29: "Assignment and pilot plan",
 30: "Cooperative invested in processing equipment", 31: "Digitalisation applied by enterprises and cooperatives",
 32: "High-tech production models formed", 33: "Farm certified organic", 34: "National plan",
 35: "Net house and smart sprinkler irrigation installed", 36: "Photo caption", 37: "Enterprise implemented a breeding model project",
 38: "Mostly future impact and access (borderline)", 39: "Farm diversified into new crops", 40: "Planting and prices only",
 41: "Photo caption of a model (borderline)", 42: "QR-code traceability on products", 43: "Inspection statistics",
 44: "Centre grows Maya cucumber in greenhouses", 45: "Farmers grow new grape varieties in greenhouses",
 46: "Crop description (borderline)", 47: "Cooperative's clean coffee production", 48: "Organic fertiliser, automatic irrigation",
 49: "Income quote", 50: "Reference list", 51: "Caption: crop conversion done (borderline)", 52: "Province will support",
 53: "Cooperative mechanised many stages", 54: "Transplanting machines spread to hundreds", 55: "Manure sold to farms (circular; borderline)",
 56: "Congress caption", 57: "Institute transferred technical processes (borderline)", 58: "Explains a method (borderline)",
 59: "Demonstration of reduced-nitrogen inputs in durian", 60: "Opened a high-tech farm", 61: "Project approved; future activities",
 62: "Embryo transfer and biogas applied", 63: "Draft project", 64: "Contract supply and difficulties (borderline)",
 65: "Photo caption", 66: "Provinces grow pineapple for a processing centre", 67: "Cooperative converted rice to high-tech fruit",
 68: "VietGAP/organic production and its results", 69: "Caption: drones used in banana gardens (borderline)",
 70: "Statistics of VietGAP/organic areas applied", 71: "Failed pig farm (not a focal practice)", 72: "Meeting caption",
 73: "Biogas plants installed", 74: "Food shortages", 75: "5 ha strawberries under VietGAP",
 76: "Caption: melons in greenhouse (borderline)", 77: "Orientations", 78: "Station implemented high-tech cucumber model",
 79: "Planned activities", 80: "Targets", 81: "Machinery in all stages; drone-like sprayer", 82: "Typical models implemented",
 83: "Large-field rice model, 100 ha", 84: "What localities need to do", 85: "Biography", 86: "Difficulties",
 87: "Support policies, no practice named", 88: "Rainfall", 89: "Policy caption", 90: "Converted land, built net house in 2016",
 91: "Limited application", 92: "Support for packaging (borderline)", 93: "Giant rice variety sown and transplanted",
 94: "Herd expanded; practice only in context (borderline)", 95: "Introduces advice", 96: "Variety research only (borderline)",
 97: "Statement", 98: "Intention", 99: "VietGAP, machinery, traceability taken up (borderline)", 100: "Households planted new rice varieties",
}


def labels():
    return {f"V{i:03d}": {"label": int(i in POS), "unsure": int(i in UNSURE), "reason": REASON[i]} for i in range(1, 101)}

# After the codebook rules were made explicit (pronouns resolved from context; photo captions that state a practice
# in place; variety creation and testing by institutes count; statistics-only units are 0), they were re-applied.
# NOT independent of the file: these rules follow the gold file's conventions.
CODEBOOK_FLIPS = {14: 1, 41: 1, 70: 0, 94: 1, 96: 1}


def codebook_labels():
    out = labels()
    for k, v in out.items():
        i = int(k[1:])
        v["label_codebook"] = CODEBOOK_FLIPS.get(i, v["label"])
    return out
