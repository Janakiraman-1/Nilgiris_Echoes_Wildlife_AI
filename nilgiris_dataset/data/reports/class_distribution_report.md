# Class distribution and rare observations
Labels are **occurrence-level reported names**, not independent expert event/crop annotations. Counts include raw downloaded media unless otherwise stated; do not interpret counts as populations or independent sightings. Multiple media assets can share one occurrence.

## Wildlife audio
32 files, 28 occurrence IDs, 26 reported canonical species, 20 singleton species.
### Animal classes
| Value | Records |
|---|---:|
| Aves | 25 |
| Mammalia | 4 |
| Amphibia | 2 |
| Insecta | 1 |
### Species
| Value | Records |
|---|---:|
| Centropus sinensis | 2 |
| Muntiacus muntjak | 2 |
| Prinia socialis | 2 |
| Raorchestes tinniens | 2 |
| Strix leptogrammica | 2 |
| Upupa epops | 2 |
| Aegithina tiphia | 1 |
| Anser cygnoides | 1 |
| Copsychus saularis | 1 |
| Culicicapa ceylonensis | 1 |
| Cyornis tickelliae | 1 |
| Eudynamys scolopaceus | 1 |
| Funambulus sublineatus | 1 |
| Myophonus horsfieldii | 1 |
| Pellorneum ruficeps | 1 |
| Phylloscopus magnirostris | 1 |
| Phylloscopus trochiloides | 1 |
| Platylomia amicta | 1 |
| Pomatorhinus horsfieldii | 1 |
| Psilopogon viridis | 1 |
| Pycnonotus jocosus | 1 |
| Ratufa indica | 1 |
| Trochalopteron cachinnans | 1 |
| Turdoides striata | 1 |
| Turdus simillimus | 1 |
| Zosterops palpebrosus | 1 |
## Wildlife photographs (not camera traps)
56 files, 39 occurrence IDs, 36 reported canonical species, 19 singleton species.
### Animal classes
| Value | Records |
|---|---:|
| Insecta | 19 |
| Amphibia | 18 |
| Mammalia | 9 |
| Aves | 8 |
| Squamata | 2 |
### Species
| Value | Records |
|---|---:|
| Duttaphrynus melanostictus | 4 |
| Macaca radiata | 3 |
| Apis cerana | 2 |
| Cepora nerissa | 2 |
| Coccinella transversalis | 2 |
| Ghatixalus variabilis | 2 |
| Herpestes vitticollis | 2 |
| Ictinaetus malayensis | 2 |
| Indirana beddomii | 2 |
| Libythea myrrha | 2 |
| Micrixalus phyllophilus | 2 |
| Micrixalus spelunca | 2 |
| Monilesaurus montanus | 2 |
| Paradoxurus jerdoni | 2 |
| Pernis ptilorhynchus | 2 |
| Phalanta phalantha | 2 |
| Raorchestes signatus | 2 |
| Apis florea | 1 |
| Aquila clanga | 1 |
| Aquila fasciata | 1 |
| Axis axis | 1 |
| Cicindela aurofasciata | 1 |
| Colias nilagiriensis | 1 |
| Culicicapa ceylonensis | 1 |
| Melanitis leda | 1 |
| Mycalesis anaxias | 1 |
| Papilio crino | 1 |
| Parus cinereus | 1 |
| Raorchestes coonoorensis | 1 |
| Raorchestes ravii | 1 |
| Raorchestes tinniens | 1 |
| Sus scrofa | 1 |
| Talicada nyseus | 1 |
| Telinga oculus | 1 |
| Uperodon triangularis | 1 |
| Vanessa cardui | 1 |
## Environmental noise
20 external controls, 5 distinct original source recordings per category. 
| Value | Records |
|---|---:|
| environmental category: chainsaw | 5 |
| environmental category: crackling_fire | 5 |
| environmental category: helicopter | 5 |
| environmental category: rain | 5 |
## Occurrences
R01 495 historical plant occurrences (274 mapped canonical species); R02 4,139 mammal occurrences (42 mapped canonical species). Unresolved names retained separately. These are non-exhaustive presence records rather than species prevalence. No class balancing/oversampling or rare observation exclusion was performed.
## Provisional partitions
| Partition | Media | Reported animal species (excludes noise) |
|---|---:|---:|
| train | 26 | 21 |
| validation | 2 | 2 |
| test | 9 | 7 |
| unknown_pool | 7 | 2 |
| noise_pool | 20 | 0 |
| review_pool | 44 | 29 |
Held-out task species: Duttaphrynus melanostictus, Macaca radiata. These are known biological taxa reserved as simulated unknowns; they are not species discoveries. Automatic choice was based on available independent groups, not intended as a final scientific protocol. Most classes have too few independent observations for class-stratified splits. Validation and test are not representative and cannot support reliable accuracy/AUROC or calibration claims. Acquire more independent recording sessions, sites, species examples and camera deployments.
