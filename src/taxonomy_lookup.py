"""Passive Nilgiris taxonomy formatter (Taxonomic Class + Common Name + Scientific Name).

Pure metadata lookup with zero hardcoded visual/filename classification rules.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

from src.config import ROUTE_AMBIGUOUS, ROUTE_KNOWN, ROUTE_NOISE, ROUTE_UNKNOWN

# Species/Guild -> (common_name, scientific_name, taxon_class, prior_key)
SPECIES_CATALOG: Dict[str, Tuple[str, str, str, Optional[str]]] = {
    # Merged Known & Held-Out Wildlife Species
    "Elephant": ("Asian Elephant", "Elephas maximus", "Mammalia", "Elephant"),
    "Elephas maximus": ("Asian Elephant", "Elephas maximus", "Mammalia", "Elephant"),
    "Tiger": ("Bengal Tiger", "Panthera tigris", "Mammalia", "Tiger"),
    "Panthera tigris": ("Bengal Tiger", "Panthera tigris", "Mammalia", "Tiger"),
    "Gaur": ("Indian Gaur", "Bos gaurus", "Mammalia", "Gaur"),
    "Bos gaurus": ("Indian Gaur", "Bos gaurus", "Mammalia", "Gaur"),
    "Peacock": ("Indian Peafowl", "Pavo cristatus", "Aves", "Peacock"),
    "Pavo cristatus": ("Indian Peafowl", "Pavo cristatus", "Aves", "Peacock"),
    "Sambar_Deer": ("Sambar Deer", "Rusa unicolor", "Mammalia", "Sambar_Deer"),
    "Sambar Deer": ("Sambar Deer", "Rusa unicolor", "Mammalia", "Sambar_Deer"),
    "Rusa unicolor": ("Sambar Deer", "Rusa unicolor", "Mammalia", "Sambar_Deer"),
    "Wild_Boar": ("Indian Wild Boar", "Sus scrofa", "Mammalia", "Wild_Boar"),
    "Wild Boar": ("Indian Wild Boar", "Sus scrofa", "Mammalia", "Wild_Boar"),
    "Sus scrofa": ("Indian Wild Boar", "Sus scrofa", "Mammalia", "Wild_Boar"),
    "Leopard": ("Indian Leopard", "Panthera pardus", "Mammalia", "Leopard"),
    "Panthera pardus": ("Indian Leopard", "Panthera pardus", "Mammalia", "Leopard"),
    "Spotted_Deer": ("Spotted Deer / Chital", "Axis axis", "Mammalia", "Spotted_Deer"),
    "Spotted Deer": ("Spotted Deer / Chital", "Axis axis", "Mammalia", "Spotted_Deer"),
    "Axis axis": ("Spotted Deer / Chital", "Axis axis", "Mammalia", "Spotted_Deer"),

    # Real GBIF Nilgiris Mammals
    "Macaca radiata": ("Bonnet Macaque", "Macaca radiata", "Mammalia", None),
    "Muntiacus muntjak": ("Indian Muntjac / Barking Deer", "Muntiacus muntjak", "Mammalia", None),
    "Ratufa indica": ("Malabar Giant Squirrel", "Ratufa indica", "Mammalia", None),
    "Funambulus sublineatus": ("Dusky-Striped Squirrel", "Funambulus sublineatus", "Mammalia", None),
    "Herpestes vitticollis": ("Stripe-Necked Mongoose", "Herpestes vitticollis", "Mammalia", None),
    "Paradoxurus jerdoni": ("Brown Palm Civet", "Paradoxurus jerdoni", "Mammalia", None),

    # Real GBIF Nilgiris Insects
    "Vanessa cardui": ("Painted Lady", "Vanessa cardui", "Insecta", None),
    "Phalanta phalantha": ("Common Leopard Butterfly", "Phalanta phalantha", "Insecta", None),
    "Melanitis leda": ("Common Evening Brown", "Melanitis leda", "Insecta", None),
    "Mycalesis anaxias": ("Whitebar Bushbrown", "Mycalesis anaxias", "Insecta", None),
    "Cicindela aurofasciata": ("Golden-Banded Tiger Beetle", "Cicindela aurofasciata", "Insecta", None),
    "Apis cerana": ("Asiatic Honeybee", "Apis cerana", "Insecta", None),
    "Apis florea": ("Red Dwarf Honeybee", "Apis florea", "Insecta", None),
    "Cepora nerissa": ("Common Gull", "Cepora nerissa", "Insecta", None),
    "Coccinella transversalis": ("Transverse Ladybird", "Coccinella transversalis", "Insecta", None),
    "Colias nilagiriensis": ("Nilgiri Clouded Yellow", "Colias nilagiriensis", "Insecta", None),
    "Libythea myrrha": ("Club Beak", "Libythea myrrha", "Insecta", None),
    "Papilio crino": ("Common Banded Peacock Butterfly", "Papilio crino", "Insecta", None),
    "Platylomia amicta": ("Nilgiri Cicada", "Platylomia amicta", "Insecta", None),
    "Talicada nyseus": ("Red Pierrot", "Talicada nyseus", "Insecta", None),
    "Telinga oculus": ("Red-Disc Bushbrown", "Telinga oculus", "Insecta", None),

    # Real GBIF Nilgiris Birds (Aves)
    "Aegithina tiphia": ("Common Iora", "Aegithina tiphia", "Aves", None),
    "Anser cygnoides": ("Swan Goose", "Anser cygnoides", "Aves", None),
    "Centropus sinensis": ("Greater Coucal", "Centropus sinensis", "Aves", None),
    "Copsychus saularis": ("Oriental Magpie-Robin", "Copsychus saularis", "Aves", None),
    "Culicicapa ceylonensis": ("Grey-Headed Canary-Flycatcher", "Culicicapa ceylonensis", "Aves", None),
    "Cyornis tickelliae": ("Tickell's Blue Flycatcher", "Cyornis tickelliae", "Aves", None),
    "Eudynamys scolopaceus": ("Asian Koel", "Eudynamys scolopaceus", "Aves", None),
    "Myophonus horsfieldii": ("Malabar Whistling Thrush", "Myophonus horsfieldii", "Aves", None),
    "Pellorneum ruficeps": ("Puff-Throated Babbler", "Pellorneum ruficeps", "Aves", None),
    "Phylloscopus trochiloides": ("Greenish Warbler", "Phylloscopus trochiloides", "Aves", None),
    "Phylloscopus magnirostris": ("Large-Billed Leaf Warbler", "Phylloscopus magnirostris", "Aves", None),
    "Pomatorhinus horsfieldii": ("Indian Scimitar Babbler", "Pomatorhinus horsfieldii", "Aves", None),
    "Prinia socialis": ("Ashy Prinia", "Prinia socialis", "Aves", None),
    "Psilopogon viridis": ("White-Cheeked Barbet", "Psilopogon viridis", "Aves", None),
    "Pycnonotus jocosus": ("Red-Whiskered Bulbul", "Pycnonotus jocosus", "Aves", None),
    "Trochalopteron cachinnans": ("Nilgiri Laughingthrush", "Trochalopteron cachinnans", "Aves", None),
    "Turdoides striata": ("Jungle Babbler", "Turdoides striata", "Aves", None),
    "Turdus simillimus": ("Indian Blackbird", "Turdus simillimus", "Aves", None),
    "Upupa epops": ("Eurasian Hoopoe", "Upupa epops", "Aves", None),
    "Strix leptogrammica": ("Brown Wood Owl", "Strix leptogrammica", "Aves", None),
    "Aquila clanga": ("Greater Spotted Eagle", "Aquila clanga", "Aves", None),
    "Aquila fasciata": ("Bonelli's Eagle", "Aquila fasciata", "Aves", None),
    "Ictinaetus malayensis": ("Black Eagle", "Ictinaetus malayensis", "Aves", None),
    "Pernis ptilorhynchus": ("Oriental Honey-Buzzard", "Pernis ptilorhynchus", "Aves", None),
    "Zosterops palpebrosus": ("Indian White-Eye", "Zosterops palpebrosus", "Aves", None),

    # Real GBIF Nilgiris Amphibians & Reptiles
    "Duttaphrynus melanostictus": ("Asian Common Toad", "Duttaphrynus melanostictus", "Amphibia", None),
    "Ghatixalus variabilis": ("Nilgiri Bush Frog", "Ghatixalus variabilis", "Amphibia", None),
    "Indirana beddomii": ("Beddome's Leaping Frog", "Indirana beddomii", "Amphibia", None),
    "Micrixalus phyllophilus": ("Pink-Thighed Dancing Frog", "Micrixalus phyllophilus", "Amphibia", None),
    "Micrixalus spelunca": ("Cave Dancing Frog", "Micrixalus spelunca", "Amphibia", None),
    "Raorchestes coonoorensis": ("Coonoor Bush Frog", "Raorchestes coonoorensis", "Amphibia", None),
    "Raorchestes ravii": ("Ravi's Bush Frog", "Raorchestes ravii", "Amphibia", None),
    "Raorchestes signatus": ("Cross-Backed Bush Frog", "Raorchestes signatus", "Amphibia", None),
    "Raorchestes tinniens": ("Nilgiri Shrieking Bush Frog", "Raorchestes tinniens", "Amphibia", None),
    "Monilesaurus montanus": ("Nilgiri Spiny-Headed Lizard", "Monilesaurus montanus", "Squamata", None),

    # Taxon Guild Fallbacks
    "Aves": ("Avian Wildlife Guild", "Class Aves", "Aves", None),
    "Mammalia": ("Mammalian Wildlife Guild", "Class Mammalia", "Mammalia", None),
    "Amphibia": ("Amphibian Guild", "Class Amphibia", "Amphibia", None),
    "Insecta": ("Arthropod / Insect Guild", "Class Insecta", "Insecta", None),
    "Squamata": ("Reptilian Guild", "Order Squamata", "Squamata", None),
}


def resolve_species_info(raw_key: Optional[str], default_taxon: str = "Wildlife") -> Dict[str, str]:
    """Resolve species key or formatted label into common name, scientific name, and taxonomic class."""
    key = (raw_key or "").strip()
    if not key:
        key = default_taxon

    extracted = key
    if "—" in extracted:
        extracted = extracted.split("—", 1)[1].strip()
    m = re.match(r"^[^()]+\(([^()]+)\)$", extracted)
    if m:
        extracted = m.group(1).strip()

    for lookup_key in (extracted, extracted.replace("_", " "), key, default_taxon):
        if lookup_key in SPECIES_CATALOG:
            common, sci, tax, prior_k = SPECIES_CATALOG[lookup_key]
            return {
                "common_name": common,
                "scientific_name": sci,
                "taxon_class": tax,
                "display_name": f"{common} ({sci})",
                "taxon_display": f"{tax} — {common} ({sci})",
                "prior_key": prior_k or lookup_key,
            }

    clean = extracted.replace("_", " ")
    tax_cls = default_taxon or "Wildlife"
    return {
        "common_name": clean,
        "scientific_name": clean,
        "taxon_class": tax_cls,
        "display_name": clean,
        "taxon_display": f"{tax_cls} — {clean}" if tax_cls != clean else clean,
        "prior_key": clean,
    }


def enrich_analysis_response(result: Dict[str, Any], **_unused: Any) -> Dict[str, Any]:
    """Format model predictions with Taxonomic Class + Common/Scientific Name and candidate badges."""
    res = dict(result)
    route = res.get("route", ROUTE_NOISE)
    top_taxon = str(res.get("top_taxon") or "Wildlife")
    raw_cand = str(res.get("top_known_candidate") or top_taxon)
    pred_label = str(res.get("predicted_label") or route)

    species_key_for_info = raw_cand
    if route == ROUTE_KNOWN:
        if raw_cand in SPECIES_CATALOG and raw_cand != top_taxon:
            species_key_for_info = raw_cand
        elif "(" in pred_label or "—" in pred_label or pred_label in SPECIES_CATALOG:
            species_key_for_info = pred_label
    elif raw_cand in SPECIES_CATALOG:
        species_key_for_info = raw_cand

    cand_info = resolve_species_info(species_key_for_info, default_taxon=top_taxon)
    conf_val = float(res.get("fused_confidence") or 0.0)
    conf_pct = round(conf_val * 100.0, 1)

    res["common_name"] = cand_info["common_name"]
    res["scientific_name"] = cand_info["scientific_name"]
    res["taxon_class"] = cand_info["taxon_class"]
    res["confidence_pct"] = conf_pct
    res["closest_known_taxon"] = top_taxon
    res["closest_known_candidate"] = cand_info["display_name"]
    res["closest_known_score_pct"] = conf_pct

    if route == ROUTE_KNOWN:
        res["display_name"] = cand_info["taxon_display"]
        res["predicted_label"] = cand_info["taxon_display"]
        res["closest_known_summary"] = (
            f"Taxonomic Class: {cand_info['taxon_class']} • {conf_pct:.1f}% calibrated confidence"
        )
    elif route in (ROUTE_UNKNOWN, ROUTE_AMBIGUOUS):
        res["display_name"] = pred_label
        if (
            cand_info["scientific_name"] != f"Class {top_taxon}"
            and not cand_info["scientific_name"].startswith("Order ")
            and raw_cand != top_taxon
        ):
            cand_desc = f"{top_taxon} — {cand_info['display_name']}"
        else:
            cand_desc = top_taxon
        res["closest_known_candidate"] = cand_desc
        res["closest_known_summary"] = (
            f"Closest Known Taxon: {cand_desc} ({conf_pct:.1f}% calibrated confidence)"
        )
    else:
        noise_pct = round(float(res.get("env_noise_score") or 0.0) * 100.0, 1)
        bio_pct = round(float(res.get("bio_signal_score") or 0.0) * 100.0, 1)
        res["confidence_pct"] = noise_pct
        res["display_name"] = pred_label
        res["closest_known_summary"] = (
            f"Background Noise Control • Bio-signal {bio_pct:.1f}% below gate ({noise_pct:.1f}% noise confidence)"
        )

    return res
