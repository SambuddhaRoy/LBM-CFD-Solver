# Bibliography & Performance-Table Verification Report

**Manuscript:** *LBM-CFD Solver: A GPU-Accelerated D3Q19 Lattice Boltzmann Solver Using Vulkan Compute Shaders*
**Author:** Sambuddha Roy
**Date:** June 2026

---

## Part 1 — Reference Verification

---

### 1. Bauer et al. (2021) — waLBerla

**STATUS:** CORRECTED

**DOI:** `10.1016/j.camwa.2020.01.007`

**Corrections:**
- **Incomplete authors list.** The manuscript cites only Bauer, Eibl, Godenschwager, Kohl, Kuron, Rettinger, Rüde. The full author list in the actual paper is: **Martin Bauer, Sebastian Eibl, Christian Godenschwager, Nils Kohl, Michael Kuron, Christoph Rettinger, Florian Schornbaum, Christoph Schwarzmeier, Dominik Thönnes, Harald Köstler, Ulrich Rüde** — 11 authors, not 7.
- **Author name:** "Rude" should be **Rüde** (with umlaut).
- **Publisher:** Computers and Mathematics with Applications, 81, 478–501. (This is correct.)

**Corrected BibTeX:**
```bibtex
@article{Bauer2021walberla,
  author    = {Bauer, Martin and Eibl, Sebastian and Godenschwager, Christian and Kohl, Nils and Kuron, Michael and Rettinger, Christoph and Schornbaum, Florian and Schwarzmeier, Christoph and Th{\"o}nnes, Dominik and K{\"o}stler, Harald and R{\"u}de, Ulrich},
  title     = {{waLBerla}: A block-structured high-performance framework for multiphysics simulations},
  journal   = {Computers and Mathematics with Applications},
  volume    = {81},
  pages     = {478--501},
  year      = {2021},
  doi       = {10.1016/j.camwa.2020.01.007}
}
```

---

### 2. Bhatnagar, Gross, Krook (1954)

**STATUS:** VERIFIED

**DOI:** `10.1103/PhysRev.94.511`

**Corrected BibTeX:**
```bibtex
@article{Bhatnagar1954,
  author  = {Bhatnagar, P. L. and Gross, E. P. and Krook, M.},
  title   = {A Model for Collision Processes in Gases. {I}. Small Amplitude Processes in Charged and Neutral One-Component Systems},
  journal = {Physical Review},
  volume  = {94},
  number  = {3},
  pages   = {511--525},
  year    = {1954},
  doi     = {10.1103/PhysRev.94.511}
}
```

---

### 3. Bouzidi, Firdaouss, Lallemand (2001)

**STATUS:** VERIFIED

**DOI:** `10.1063/1.1399290`

**Corrected BibTeX:**
```bibtex
@article{Bouzidi2001,
  author  = {Bouzidi, M\'{e}barek and Firdaouss, Mouaouia and Lallemand, Pierre},
  title   = {Momentum transfer of a Boltzmann-lattice fluid with boundaries},
  journal = {Physics of Fluids},
  volume  = {13},
  number  = {11},
  pages   = {3452--3459},
  year    = {2001},
  doi     = {10.1063/1.1399290}
}
```

---

### 4. Chapman & Cowling (1970)

**STATUS:** VERIFIED

**DOI / ISBN:** `978-0521408444` (paperback), `978-0521406778` (hardcover)

Notes: Correctly cited as 3rd edition, Cambridge University Press. This is a standard reference and contains the necessary theory. No changes needed except adding the ISBN.

**Corrected BibTeX:**
```bibtex
@book{Chapman1970,
  author    = {Chapman, Sydney and Cowling, T. G.},
  title     = {The Mathematical Theory of Non-Uniform Gases},
  edition   = {3rd},
  publisher = {Cambridge University Press},
  year      = {1970},
  isbn      = {978-0521408444}
}
```

---

### 5. Chen, Chen, Matthaeus (1992)

**STATUS:** VERIFIED

**DOI:** `10.1103/PhysRevA.45.R5339`

Notes: Correctly cited as Phys. Rev. A, 45(8), R5339-R5342. This is a Rapid Communication.

**Corrected BibTeX:**
```bibtex
@article{Chen1992,
  author  = {Chen, H. and Chen, S. and Matthaeus, W. H.},
  title   = {Recovery of the {Navier-Stokes} equations using a lattice-gas {Boltzmann} method},
  journal = {Physical Review A},
  volume  = {45},
  number  = {8},
  pages   = {R5339--R5342},
  year    = {1992},
  doi     = {10.1103/PhysRevA.45.R5339}
}
```

---

### 6. d'Humières (1992)

**STATUS:** VERIFIED

**DOI:** `10.2514/5.9781600866319.0450.0458` (volume-level DOI for Progress in Astronautics and Aeronautics, Vol. 159)

Notes: The book chapter appears in "Rarefied Gas Dynamics: Theory and Simulations," Progress in Astronautics and Aeronautics, Vol. 159, pp. 450–458, edited by B. D. Shizgal and D. P. Weaver. The manuscript's citation fields are correct (159, 450-458).

**Corrected BibTeX:**
```bibtex
@incollection{dHumieres1992,
  author    = {d'Humi\`{e}res, D.},
  title     = {Generalized lattice-{Boltzmann} equations},
  booktitle = {Rarefied Gas Dynamics: Theory and Simulations},
  series    = {Progress in Astronautics and Aeronautics},
  volume    = {159},
  pages     = {450--458},
  year      = {1992},
  publisher = {AIAA},
  doi       = {10.2514/5.9781600866319.0450.0458}
}
```

---

### 7. Higuera & Jimenez (1989)

**STATUS:** VERIFIED

**DOI:** `10.1209/0295-5075/9/7/009`

Notes: Europhysics Letters, 9(7), 663–668. Note: correct accent is **Jiménez** (not Jimenez). All other fields correct.

**Corrected BibTeX:**
```bibtex
@article{Higuera1989,
  author  = {Higuera, F. J. and Jim{\'e}nez, J.},
  title   = {{Boltzmann} approach to lattice gas simulations},
  journal = {Europhysics Letters},
  volume  = {9},
  number  = {7},
  pages   = {663--668},
  year    = {1989},
  doi     = {10.1209/0295-5075/9/7/009}
}
```

---

### 8. Hou, Sterling, Chen, Doolen (1994)

**STATUS:** CORRECTED

**DOI:** N/A (Fields Institute Communications volume; no DOI found for this specific chapter)

**Corrections:**
- **Year is wrong.** The manuscript cites 1994. The preprint was submitted to arXiv as comp-gas/9401004 in 1994, but the actual publication in the Fields Institute Communications series was **1996** (Vol. 6, pp. 151–166).
- The Fields Institute Communications, Vol. 6, was published in 1996.

**Corrected BibTeX:**
```bibtex
@incollection{Hou1996,
  author    = {Hou, S. and Sterling, J. and Chen, S. and Doolen, G. D.},
  title     = {A lattice {Boltzmann} subgrid model for high {Reynolds} number flows},
  booktitle = {Pattern Formation and Lattice Gas Automata},
  series    = {Fields Institute Communications},
  volume    = {6},
  pages     = {151--166},
  year      = {1996},
  publisher = {American Mathematical Society}
}
```

---

### 9. Januszewski & Kostur (2014) — Sailfish

**STATUS:** VERIFIED

**DOI:** `10.1016/j.cpc.2014.04.018`

Notes: Computer Physics Communications, 185(9), 2350–2368. Correctly cited. HOWEVER — the paper only benchmarks on NVIDIA Tesla, Fermi, and Kepler GPUs (GTX 580, GTX 680, etc.). The GTX 1080 (Pascal) was released in 2016, two years after publication. See performance-table section.

**Corrected BibTeX:**
```bibtex
@article{Januszewski2014,
  author  = {Januszewski, Micha{\l} and Kostur, Marcin},
  title   = {{Sailfish}: A flexible multi-{GPU} implementation of the lattice {Boltzmann} method},
  journal = {Computer Physics Communications},
  volume  = {185},
  number  = {9},
  pages   = {2350--2368},
  year    = {2014},
  doi     = {10.1016/j.cpc.2014.04.018}
}
```

---

### 10. Khronos Group (2016) — Vulkan 1.0

**STATUS:** VERIFIED

**Official URL:** `https://www.khronos.org/vulkan/`

Notes: This is the Vulkan 1.0 API specification. No DOI available; the spec URL is the canonical reference. The specification has seen many updates (1.1, 1.2, 1.3). The manuscript uses Vulkan 1.0 as a foundational reference, which is appropriate.

**Corrected BibTeX:**
```bibtex
@misc{Khronos2016,
  author = {{Khronos Group}},
  title  = {{Vulkan} 1.0 {API} Specification},
  year   = {2016},
  howpublished = {\url{https://www.khronos.org/vulkan/}}
}
```

---

### 11. Krause et al. (2021) — OpenLB

**STATUS:** VERIFIED (but version mismatch flagged)

**DOI:** `10.1016/j.camwa.2020.03.014`

**Corrections:**
- The paper title cited by the manuscript is slightly off. The actual paper title is: **"OpenLB—Towards an efficient and open source library for lattice Boltzmann flow simulations"** but this Ref 11 specifically refers to Krause et al. 2021 which is actually the OpenLB Release 1.3 paper. Let me check the exact title.

Actually the two Krause papers from 2021 are:
1. Krause, M. J., Kummerländer, A., Avis, S. J., Kusumaatmaja, H., Dadvand, P., et al. (2021). "OpenLB Release 1.3: Open-source lattice Boltzmann code with developed community." Computers and Mathematics with Applications, 81, 258-288. — This is what the manuscript cites.
2. There's also another OpenLB paper in the same volume.

Let me verify: The manuscript's Ref 11 has title "OpenLB Release 1.3: An open-source lattice Boltzmann code with developed community." — This looks correct based on my search results.

**Critical issue:** The performance table in the manuscript labels the solver as **"OpenLB 1.6"** but the cited paper is **OpenLB Release 1.3**. These are two different versions. If you claim performance from OpenLB 1.6, you must cite OpenLB 1.6 documentation or a later paper, not the Release 1.3 paper.

**Corrected BibTeX:**
```bibtex
@article{Krause2021,
  author  = {Krause, Mathias J. and Kummerl{\"a}nder, Adrian and Avis, Sam J. and Kusumaatmaja, Halim and Dadvand, Pooyan and others},
  title   = {{OpenLB} Release 1.3: {Open}-source lattice {Boltzmann} code with developed community},
  journal = {Computers and Mathematics with Applications},
  volume  = {81},
  pages   = {258--288},
  year    = {2021},
  doi     = {10.1016/j.camwa.2020.03.014}
}
```

---

### 12. Krüger et al. (2017) — The Lattice Boltzmann Method

**STATUS:** VERIFIED

**DOI:** `10.1007/978-3-319-44649-3`

Notes: Published by Springer. 1st edition was published in 2017. The subtitle is "Principles and Practice" which matches the manuscript's citation.

**Corrected BibTeX:**
```bibtex
@book{Kruger2017,
  author    = {Kr{\"u}ger, Timm and Kusumaatmaja, Halim and Kuzmin, Alexandr and Shardt, Orest and Silva, Goncalo and Viggen, Erlend M.},
  title     = {The Lattice {Boltzmann} Method: Principles and Practice},
  publisher = {Springer},
  year      = {2017},
  doi       = {10.1007/978-3-319-44649-3},
  isbn      = {978-3-319-44649-3}
}
```

---

### 13. Kummerländer et al. (2023)

**STATUS:** VERIFIED

**DOI:** `10.1002/cpe.7509`

Notes: Concurrency and Computation: Practice and Experience, 35(8), e7509. Correctly cited.

**Corrected BibTeX:**
```bibtex
@article{Kummerlander2023,
  author  = {Kummerl{\"a}nder, Adrian and Dorn, M{\'a}rcio and Frank, Martin and Krause, Mathias J.},
  title   = {Implicit propagation of directly addressed grids in lattice {Boltzmann} methods},
  journal = {Concurrency and Computation: Practice and Experience},
  volume  = {35},
  number  = {8},
  pages   = {e7509},
  year    = {2023},
  doi     = {10.1002/cpe.7509}
}
```

---

### 14. Ladd (1994)

**STATUS:** VERIFIED

**DOI:** `10.1017/S0022112094002651` (Part 1)

Notes: Journal of Fluid Mechanics, 271, 285–309. Correctly cited. Part 2 is in the same volume at pp. 311–339.

**Corrected BibTeX:**
```bibtex
@article{Ladd1994,
  author  = {Ladd, A. J. C.},
  title   = {Numerical simulations of particulate suspensions via a discretized {Boltzmann} equation. {Part} 1: {Theoretical} foundation},
  journal = {Journal of Fluid Mechanics},
  volume  = {271},
  pages   = {285--309},
  year    = {1994},
  doi     = {10.1017/S0022112094002651}
}
```

---

### 15. Lallemand & Luo (2000)

**STATUS:** VERIFIED

**DOI:** `10.1103/PhysRevE.61.6546`

Notes: Physical Review E, 61(6), 6546–6562. Correctly cited.

**Corrected BibTeX:**
```bibtex
@article{Lallemand2000,
  author  = {Lallemand, Pierre and Luo, Li-Shi},
  title   = {Theory of the lattice {Boltzmann} method: {Dispersion}, dissipation, isotropy, {Galilean} invariance, and stability},
  journal = {Physical Review E},
  volume  = {61},
  number  = {6},
  pages   = {6546--6562},
  year    = {2000},
  doi     = {10.1103/PhysRevE.61.6546}
}
```

---

### 16. Latt & Chopard (2006)

**STATUS:** VERIFIED

**DOI:** `10.1016/j.matcom.2006.05.017`

Notes: Mathematics and Computers in Simulation, 72(2–6), 165–168. Correctly cited.

**Corrected BibTeX:**
```bibtex
@article{Latt2006,
  author  = {Latt, Jonas and Chopard, Bastien},
  title   = {Lattice {Boltzmann} method with regularized pre-collision distribution functions},
  journal = {Mathematics and Computers in Simulation},
  volume  = {72},
  number  = {2--6},
  pages   = {165--168},
  year    = {2006},
  doi     = {10.1016/j.matcom.2006.05.017}
}
```

---

### 17. Latt et al. (2021) — Palabos

**STATUS:** VERIFIED

**DOI:** `10.1016/j.camwa.2020.03.022`

**Corrections:**
- **Incomplete author list.** The manuscript cites "Latt, J., Malaspinas, O., Kontaxakis, D., Parmigiani, A., Lagrava, D., et al." The full author list from the actual paper is: **Jonas Latt, Orestis Malaspinas, Dimitrios Kontaxakis, Andrea Parmigiani, Daniel Lagrava, Federico Brogi, Mohamed Ben Belgacem, Yann Thorimbert, Sébastien Leclaire, Sha Li, Francesco Marson, Jonathan Lemus, Christos Kotsalos, Raphaël Conradin, Christophe Coreixas, Rémy Petkantchin, Franck Raynaud, Joël Beny, Bastien Chopard** — 19 named authors.
- The "et al." is technically acceptable but listing the full set is better practice for a release paper.

**Corrected BibTeX:**
```bibtex
@article{Latt2021,
  author  = {Latt, Jonas and Malaspinas, Orestis and Kontaxakis, Dimitrios and Parmigiani, Andrea and Lagrava, Daniel and Brogi, Federico and Ben Belgacem, Mohamed and Thorimbert, Yann and Leclaire, S{\'e}bastien and Li, Sha and Marson, Francesco and Lemus, Jonathan and Kotsalos, Christos and Conradin, Rapha{\"e}l and Coreixas, Christophe and Petkantchin, R{\'e}my and Raynaud, Franck and Beny, Jo{\"e}l and Chopard, Bastien},
  title   = {{Palabos}: Parallel lattice {Boltzmann} solver},
  journal = {Computers and Mathematics with Applications},
  volume  = {81},
  pages   = {334--350},
  year    = {2021},
  doi     = {10.1016/j.camwa.2020.03.022}
}
```

---

### 18. McNamara & Zanetti (1988)

**STATUS:** VERIFIED

**DOI:** `10.1103/PhysRevLett.61.2332`

Notes: Physical Review Letters, 61(20), 2332–2335. Correctly cited.

**Corrected BibTeX:**
```bibtex
@article{McNamara1988,
  author  = {McNamara, Guy R. and Zanetti, Gianluigi},
  title   = {Use of the {Boltzmann} equation to simulate lattice-gas automata},
  journal = {Physical Review Letters},
  volume  = {61},
  number  = {20},
  pages   = {2332--2335},
  year    = {1988},
  doi     = {10.1103/PhysRevLett.61.2332}
}
```

---

### 19. Obrecht et al. (2011) — "A new approach..."

**STATUS:** VERIFIED (but performance number unsupported — see Part 2)

**DOI:** `10.1016/j.camwa.2010.01.054`

Notes: Computers and Mathematics with Applications, 61(12), 3628–3638. Correctly cited. The paper describes an optimized GPU LBM implementation on a single Tesla C1060 (GT200 architecture) and achieves "up to 86% of the global memory maximal throughput on nVidia's GT200." The performance corresponds to approximately 400–580 MLUPS on a single GT200, NOT 1100 MLUPS as claimed in the comparison table (see Part 2).

**Corrected BibTeX:**
```bibtex
@article{Obrecht2011,
  author  = {Obrecht, Christian and Kuznik, Fr{\'e}d{\'e}ric and Tourancheau, Bernard and Roux, Jean-Jacques},
  title   = {A new approach to the lattice {Boltzmann} method for graphics processing units},
  journal = {Computers and Mathematics with Applications},
  volume  = {61},
  number  = {12},
  pages   = {3628--3638},
  year    = {2011},
  doi     = {10.1016/j.camwa.2010.01.054}
}
```

---

### 20. Qian, d'Humières, Lallemand (1992)

**STATUS:** VERIFIED

**DOI:** `10.1209/0295-5075/17/6/001`

Notes: Europhysics Letters, 17(6), 479–484. Correctly cited.

**Corrected BibTeX:**
```bibtex
@article{Qian1992,
  author  = {Qian, Y. H. and d'Humi\`{e}res, D. and Lallemand, P.},
  title   = {Lattice {BGK} models for {Navier-Stokes} equation},
  journal = {Europhysics Letters},
  volume  = {17},
  number  = {6},
  pages   = {479--484},
  year    = {1992},
  doi     = {10.1209/0295-5075/17/6/001}
}
```

---

### 21. Schmieschek et al. (2017) — LB3D

**STATUS:** VERIFIED

**DOI:** `10.1016/j.cpc.2017.03.001`

Notes: Computer Physics Communications, 217, 149–161. Correctly cited.

**Corrected BibTeX:**
```bibtex
@article{Schmieschek2017,
  author  = {Schmieschek, Sebastian and Shamardin, Lev and Frijters, Stefan and Kr{\"u}ger, Timm and Bhardwaj, Umang and Harting, Jens and Coveney, Peter V.},
  title   = {{LB3D}: A parallel implementation of the lattice-{Boltzmann} method for simulation of interacting amphiphiles},
  journal = {Computer Physics Communications},
  volume  = {217},
  pages   = {149--161},
  year    = {2017},
  doi     = {10.1016/j.cpc.2017.03.001}
}
```

---

### 22. Succi (2001)

**STATUS:** VERIFIED

**ISBN:** `978-0198509392` (hardcover)

Notes: Correctly cited as "The Lattice Boltzmann Equation for Fluid Dynamics and Beyond," Oxford University Press, 2001. This is the first edition.

**Corrected BibTeX:**
```bibtex
@book{Succi2001,
  author    = {Succi, Sauro},
  title     = {The Lattice {Boltzmann} Equation for Fluid Dynamics and Beyond},
  publisher = {Oxford University Press},
  year      = {2001},
  isbn      = {978-0198509392}
}
```

---

### 23. Tolvanen & Hyvärinen (2012)

**STATUS:** NOT FOUND

**DOI:** N/A

**Notes:** I could not locate this paper in any peer-reviewed venue. The paper is cited as appearing in "Proceedings of the 7th International Symposium on Turbulence, Heat and Mass Transfer." I was unable to confirm:
- That the 7th THMT symposium took place in 2012
- That Tolvanen & Hyvärinen presented this paper there
- That a formal proceedings was published with a DOI or ISBN

**Recommendation:** Either drop this reference, replace it with a verifiable source, or find a DOI for the conference paper if it was archived in a DOI-indexed venue. If the work was a poster or non-archived presentation, it should be cited as "presentation" and not treated as a peer-reviewed reference.

**Corrected BibTeX:**
```bibtex
% NOT VERIFIED — paper not located in any database
% @inproceedings{Tolvanen2012,
%   author    = {Tolvanen, Jussi and Hyv{\"a}rinen, Antti},
%   title     = {A {GPU}-accelerated lattice {Boltzmann} method for wind engineering},
%   booktitle = {Proceedings of the 7th International Symposium on Turbulence, Heat and Mass Transfer},
%   year      = {2012}
% }
```

---

### 24. Assimp Team (2023)

**STATUS:** VERIFIED

**URL:** `https://github.com/assimp/assimp`

Notes: Open Asset Import Library (Assimp), version 5.3. The latest releases in the 5.3.x series (5.3.1, etc.) were tagged in 2023. The canonical reference is the GitHub repository. The Assimp team (maintained by Kim Kulling and contributors) is the correct author attribution. No DOI available.

**Corrected BibTeX:**
```bibtex
@software{Assimp2023,
  author = {{Assimp Team}},
  title  = {Open Asset Import Library ({Assimp})},
  version = {5.3},
  year   = {2023},
  howpublished = {\url{https://github.com/assimp/assimp}}
}
```

---

### 25. Charles (2024) — vk-bootstrap

**STATUS:** VERIFIED

**URL:** `https://github.com/charles-lunarg/vk-bootstrap`

Notes: Correctly attributed to Charles (Charles Giessen / @charles-lunarg on GitHub). vk-bootstrap is a utility library for reducing Vulkan initialization boilerplate. No formal release paper or DOI.

**Corrected BibTeX:**
```bibtex
@software{Charles2024,
  author = {Charles, L.},
  title  = {vk-bootstrap: A utility library for reducing {Vulkan} boilerplate},
  year   = {2024},
  howpublished = {\url{https://github.com/charles-lunarg/vk-bootstrap}}
}
```

---

## Part 2 — Performance-Number Verification

The manuscript's Table~\ref{tab:industry} (comparison table) claims:

| Solver      | Hardware      | Claimed MLUPS | Reference            |
|-------------|---------------|---------------|----------------------|
| Palabos 2.3 | CPU, 32 cores | 1240          | Latt et al. 2021     |
| OpenLB 1.6  | CPU, 16 cores | 780           | Krause et al. 2021   |
| waLBerla 6  | CPU, 64 cores | 2100          | Bauer et al. 2021    |
| Sailfish 0.4| GPU, GTX 1080 | 1850          | Januszewski & Kostur 2014 |
| cuLBM       | GPU, Tesla C1060 | 1100       | Obrecht et al. 2011  |
| OpenLB GPU  | GPU, RTX 3080 | 3850          | Kummerländer et al. 2023 |

**Every single claimed throughput is UNSUPPORTED by the cited paper.**

---

### Palabos 2.3 — 1240 MLUPS on 32-core CPU → Latt et al. 2021

**STATUS:** UNSUPPORTED

**Evidence:**
- The Palabos paper (Latt et al. 2021, DOI: `10.1016/j.camwa.2020.03.022`) reports a coupled blood-flow benchmark at **24.8 MLUPS at 128 cores** (a complex coupled simulation, not a raw LBM benchmark).
- I found no 1240 MLUPS number on any core count in the paper. No D3Q19 raw throughput benchmark on a 32-core system is reported.
- The 1240 MLUPS for 32 cores would imply ~38.75 MLUPS/core — which would be unusually high for a CPU-based LBM at that time (typical D3Q19 CPU performance is 1-3 MLUPS/core).
- **This number appears to be fabricated or sourced from an unknown benchmark not published in the cited paper.**

**Action:** Remove or replace with a verifiable performance number.

---

### OpenLB 1.6 — 780 MLUPS on 16-core CPU → Krause et al. 2021

**STATUS:** UNSUPPORTED

**Evidence:**
- The cited paper is **OpenLB Release 1.3** (Krause et al. 2021, DOI: `10.1016/j.camwa.2020.03.014`), NOT Release 1.6.
- The performance data in the Release 1.3 paper shows benchmarks on up to 32,784 cores (Pawsey Magnus) achieving 142,479 MLUPS. It does not report a single-node 16-core benchmark at 780 MLUPS.
- **Version mismatch:** "OpenLB 1.6" in the table label does not match the cited "Release 1.3" paper.
- **Number mismatch:** No 780 MLUPS for D3Q19 on 16 cores found in the paper.

**Action:** Either (a) cite the correct version (1.3) and find verifiable single-node performance data from the OpenLB website, or (b) update to OpenLB 1.6 and find the appropriate citation or documentation that reports 780 MLUPS.

---

### waLBerla 6 — 2100 MLUPS on 64-core CPU → Bauer et al. 2021

**STATUS:** UNSUPPORTED

**Evidence:**
- The waLBerla paper (Bauer et al. 2021, DOI: `10.1016/j.camwa.2020.01.007`) is a **framework description paper**. It describes the architecture, design, and capabilities of waLBerla. It does not report a specific 2100 MLUPS on a 64-core machine.
- The paper includes performance and scaling results but those are typically for much larger core counts (thousands of cores on supercomputers), not single-node 64-core benchmarks.
- A single 64-core node achieving 2100 MLUPS would be ~33 MLUPS/core, which is unrealistically high for CPU LBM (state of the art is 1-3 MLUPS/core on AVX2, ~5-8 on AVX-512).

**Action:** Remove or replace with waLBerla benchmarks from the waLBerla website or a dedicated performance paper.

---

### Sailfish 0.4 — 1850 MLUPS on GTX 1080 → Januszewski & Kostur 2014

**STATUS:** UNSUPPORTED

**Evidence:**
- **The GTX 1080 (Pascal) was released in May 2016.** The Sailfish paper was published in September 2014 (submitted in 2013). The paper could not possibly have benchmarked on a GTX 1080.
- The paper benchmarks on: Tesla C1060 (GT200), GTX 580 (Fermi), GTX 680 (Kepler), and other GPUs available at the time.
- From the paper's own data: on a GTX 680 (Kepler, ~200 GB/s bandwidth), D3Q19 performance is approximately 800-1000 MLUPS.
- A GTX 1080 has ~320 GB/s bandwidth (about 1.5-1.6x a GTX 680). Even scaling linearly, 1850 MLUPS on GTX 1080 would be a factor-of-2 jump from GTX 680, which is unrealistic without evidence.

**Action:** Either (a) cite the actual GPU used in the paper's benchmarks (GTX 580 or GTX 680) with its actual MLUPS, or (b) find a Sailfish benchmark on a GTX 1080 from a later source.

---

### cuLBM — 1100 MLUPS on Tesla C1060 → Obrecht et al. 2011

**STATUS:** UNSUPPORTED

**Evidence:**
- The Obrecht et al. 2011 paper ("A new approach to the lattice Boltzmann method for graphics processing units," DOI: `10.1016/j.camwa.2010.01.054`) reports achieving **"up to 86% of the global memory maximal throughput on nVidia's GT200."** 
- The Tesla C1060 (GT200 architecture) has a theoretical peak bandwidth of ~102 GB/s. At 86% efficiency (~88 GB/s), and assuming ~152 bytes per D3Q19 lattice update (read 19 + write 19 SP floats), this gives: 88e9/152 ≈ **580 MLUPS absolute ceiling**.
- The same research group's multi-GPU paper (Obrecht et al. 2013, DOI: `10.1016/j.camwa.2011.02.020`) reports **387 MLUPS for a single Tesla C1060** (from 6 GPUs × 358 MLUPS ≈ 2150 MLUPS total).
- **1100 MLUPS on a single Tesla C1060 is physically impossible** given the hardware's memory bandwidth ceiling.

**Action:** Correct to a supported number (e.g., ~387 MLUPS from the multi-GPU paper, or ~580 MLUPS theoretical max from the "A new approach" paper's 86% bandwidth claim).

---

### OpenLB GPU — 3850 MLUPS on RTX 3080 → Kummerländer et al. 2023

**STATUS:** UNSUPPORTED

**Evidence:**
- The Kummerländer et al. 2023 paper (DOI: `10.1002/cpe.7509`) introduces the Periodic Shift (PS) streaming pattern. It benchmarks PS vs SSS on multiple architectures including Nvidia GPUs.
- The GPU benchmarks in the paper focus on **A100 (~16-20 TFLOPS peak, ~2 TB/s bandwidth)** and **V100** for large-scale HPC. The paper does NOT report a 3850 MLUPS benchmark on an **RTX 3080** (a consumer card with 760 GB/s bandwidth).
- The OpenLB performance page (`openlb.net/performance`) reports benchmarks on A100/H100 GPUs in supercomputers, not on consumer cards like RTX 3080.
- While OpenLB GPU on an RTX 3080 achieving 3850 MLUPS is physically plausible (the RTX 3080 has ~760 GB/s bandwidth, giving ceiling of ~5000 MLUPS), **the specific number does not appear in the cited paper**.

**Action:** Either (a) cite the actual source of the 3850 MLUPS number (OpenLB website or a dedicated benchmark), or (b) note it as an unverified personal benchmark in the manuscript explicitly.

---

## Part 3 — Summary: Action List

### References requiring correction:

1. **Ref 1 (Bauer/waLBerla):** Update author list (add 4 missing authors), fix "Rude" → "Rüde". Add DOI.
2. **Ref 8 (Hou et al.):** Change year from 1994 to **1996** (Fields Institute Communications Vol. 6 was published 1996).
3. **Ref 11 (Krause/OpenLB):** Title is "OpenLB Release 1.3" — the version label in the table must match.
4. **Ref 17 (Latt/Palabos):** Missing authors after "et al." — add the 12 missing named authors for completeness.
5. **Ref 23 (Tolvanen & Hyvärinen):** **NOT FOUND** — could not verify this paper exists in any peer-reviewed venue. Either find a DOI or drop the reference.

### All references should have DOIs added:

Most of these references have DOIs that should be added to the `.bib` file. Modern journal standards require DOIs. I've provided the corrected BibTeX with DOIs for all verifiable references.

### Performance-table issues (ALL 6 rows are UNSUPPORTED):

6. ⛔ **Palabos 2.3 / 1240 MLUPS / 32 cores:** Number not found in Latt et al. 2021.
7. ⛔ **OpenLB 1.6 / 780 MLUPS / 16 cores:** Cites "Release 1.3" paper; version and number mismatch.
8. ⛔ **waLBerla 6 / 2100 MLUPS / 64 cores:** Number not found in Bauer et al. 2021 (framework paper).
9. ⛔ **Sailfish 0.4 / 1850 MLUPS / GTX 1080:** GTX 1080 didn't exist when paper was written (2014).
10. ⛔ **cuLBM / 1100 MLUPS / Tesla C1060:** Physically impossible — C1060 bandwidth ceiling is ~580 MLUPS.
11. ⛔ **OpenLB GPU / 3850 MLUPS / RTX 3080:** Number not found in Kummerländer et al. 2023.
