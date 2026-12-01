# Automatic annotator labels (large language model), written from the unit text and context only,
# without access to gold_verify while labelling.
NEG = {2,6,9,12,16,17,28,29,34,36,43,46,47,49,50,52,64,65,70,71,72,74,77,84,85,86,87,88,89,91,92,97,98}
UNSURE = {5,17,20,26,36,38,42,45,46,49,58,72,100}
CHANGE = {3,19,27,32,41,53,68,73,94,99,100}
REASON = {
 1:"Named variety + pumping with machines", 2:"Land rental only", 3:"Change: 2 rice cycles and better inputs after canal rehabilitation",
 4:"Named varieties used in 2023/2024", 5:"Pond used to grow more crops (weak)", 6:"Social role / feelings",
 7:"3 rice cycles, broadcasting, pumping", 8:"Engineered pipe used to transfer water", 9:"Plot description only",
 10:"Double cropping; cover crop grown in 2020 (then stopped)", 11:"Variety, pumping with hand-tractor, PVC pipe", 12:"Hopes and fears",
 13:"Pesticide spraying, pumping", 14:"Detailed field operations", 15:"Repeated pumping from canal (despite problems)",
 16:"Wishes for the future", 17:"Photo motive; no dated practice", 18:"Pumping with gasoline when soil dries",
 19:"Variety; villagers started using OM", 20:"Double cropping schedule only (thin)", 21:"Broadcasting and pumping",
 22:"Pumping events described", 23:"Pumping and draining", 24:"Pumping schedule", 25:"Pumping, draining via concrete pipe",
 26:"Hired villagers to re-plant parts of plot (weak)", 27:"Cover crops in Golden Soil programme since 2020", 28:"Land purchase/ownership",
 29:"Area + FWUC meetings, no practice", 30:"Drone spraying service, fertiliser", 31:"Named variety broadcast", 32:"Switched corn to lemon, pond irrigation",
 33:"Variety, draining and pumping", 34:"Land sale, family", 35:"Variety, double cropping", 36:"Water conflict description, no own practice",
 37:"Pumping with Kha Chae, dikes, PVC pipes", 38:"Crop calendar only (thin)", 39:"Variety, double cropping", 40:"Variety, pumping",
 41:"Change in fertiliser rate", 42:"Photo caption: drip irrigation on her plot", 43:"Wishes (deepen pond, drill well)",
 44:"Named variety", 45:"Topsoil removed (for road works)", 46:"FWUC schedule announced; mostly future", 47:"Hopes and fears",
 48:"3 cycles to test canal, pumping", 49:"Photo captions only", 50:"Land rental history", 51:"Named variety on all plots",
 52:"Rented land, no practice", 53:"Bought a drone, rents spraying service", 54:"Variety, dikes to drain", 55:"Pipe to pond for vegetables, fish",
 56:"Pumping, pipeline, dikes", 57:"Variety, pumping, water depth management", 58:"Village variety adoption history (general)",
 59:"Variety, pumping", 60:"Variety, fertiliser", 61:"Variety, pumping with hand-tractors", 62:"Variety, draining",
 63:"Pumping with 3 machines when FWUC opened water", 64:"Hope", 65:"Land rental", 66:"Variety OM 54, pumping",
 67:"3rd cycle, pumping", 68:"Started raising an improved chicken breed", 69:"Named variety", 70:"Feelings; generic crops",
 71:"FWUC fee collection role", 72:"General norm about broadcasting days", 73:"First-time drone herbicide after variety change",
 74:"Feelings; market problem", 75:"Pumping, broadcasting", 76:"Variety, pumping", 77:"Plot description", 78:"Variety, pumping",
 79:"Pumping from restored canal", 80:"Installed concrete pipes (also neighbours)", 81:"Variety, irrigation", 82:"Mung beans to improve soil",
 83:"Variety choice", 84:"Feelings; neighbour pesticide", 85:"Ownership/topography", 86:"Canal governance problem", 87:"Could not use canal",
 88:"FWUC role", 89:"Plot description", 90:"Variety, pumping", 91:"Security hopes", 92:"Area and land title", 93:"Variety, pumping from lake",
 94:"Tested simultaneous rice + mung bean broadcasting", 95:"Excavator to level plot (topsoil removal)", 96:"Variety, sunn hemp, pumping",
 97:"Water fee collection", 98:"Land rental history", 99:"Started double cropping 2017, switched to Sra Ngae 2021",
 100:"Villagers started double cropping from 2016",
}
def labels():
    out = {}
    for i in range(1, 101):
        sid = f"S{i:03d}"
        out[sid] = {"label": 0 if i in NEG else 1, "unsure": int(i in UNSURE),
                    "explicit_change": int(i in CHANGE), "reason": REASON[i]}
    return out

# After the explicit codebook was written (rule 2: routine irrigation operations alone = 0), it was re-applied.
# NOT independent of the file: rule 2 was made explicit after seeing where the blind labels disagreed.
CODEBOOK_TO_NEG = {8, 15, 18, 21, 22, 24, 26, 37, 38, 55, 56, 63, 79}
def codebook_labels():
    out = labels()
    for i in CODEBOOK_TO_NEG:
        out[f"S{i:03d}"]["label_codebook"] = 0
    for k, v in out.items():
        v.setdefault("label_codebook", v["label"])
    return out
