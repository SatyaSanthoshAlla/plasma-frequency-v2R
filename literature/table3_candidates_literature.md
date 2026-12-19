# Prior literature on the Table III candidate monolayers

Checked 19 Dec 2026 against Table III of the manuscript uploaded today (nine materials, which match the coordinator's list). The C2DB fields quoted here come from the project's own C2DB export (magnetic state, total moment, parent-bulk ICSD/COD ids).

## Headline

- **Plasma frequency or Drude response:** I found no published value for any of the nine. All nine are unlabelled in C2DB, and no paper reports their optical conductivity. So every predicted ωP in Table III is new.
- **Synthesised as bulk parents:** Sr4Mn2Cl2O6, whose bulk parent is Sr2MnO3Cl, and Na4O8, whose bulk parent is NaO2. None of the nine has been made as a monolayer.
- **Predicted in earlier DFT work:** VSi2N4, HfSi2As4 and, by analogy only, Hf4Cl2C3.
- **No prior work found at all:** Sr4Ni2Br2O6, Sr4Mn2Br2O6, NiTa2S6 and NiNb2S6. These are the most novel claims. They are also the least tested.
- **Magnetism is the main risk for the paper.** Six of the nine candidates are, or are reported to be, magnetic. Four of them (the three Sr oxyhalides and Na4O8) are stored in C2DB as ferromagnetic half-metals, and those four fill 13 of the 18 rows in the table. The real compounds (bulk Sr2MnO3Cl, bulk NaO2) order antiferromagnetically and behave as correlated insulators. If the monolayers behave the same way, their metallic Drude response is an artefact of FM DFT without +U. VSi2N4 is stored in C2DB as non-magnetic. The literature, however, agrees it is a ferromagnet, and once +U or HSE06 is used it becomes a semiconductor with no Drude weight.

## Material by material

### VSi2N4 (SPR row)
- **Status:** Predicted only. Within the MA2Z4 family, only MoSi2N4 and WSi2N4 have been grown, by CVD ([Hong 2020](https://doi.org/10.1126/science.abb7023) (not read in full)). I found no synthesis of VSi2N4.
- **Magnetism:** Every DFT study I found makes it a ferromagnet with about 1 μB per V and an in-plane easy axis:
  - [Wang 2021](https://doi.org/10.1038/s41467-021-22324-8): 0.97 μB per V, "on the edge of" half-metallic FM. Read in its arXiv version.
  - [Cui 2021](https://doi.org/10.1103/PhysRevB.103.085421): 1.2 μB, Tc ≈ 307 K. Half-metallic with PBE (U = 0). With PBE+U (Ueff = 3 eV) it becomes a direct-gap semiconductor at ±K, which HSE06 confirms.
  - [Akanda 2021](https://doi.org/10.1063/5.0055878): PBE gives a semimetal at 0.93 μB. HSE06 gives a 0.78 eV direct gap at 1.19 μB. Monte Carlo Tc is 301–506 K depending on functional.
  - [Pedroza-Rojas 2025](https://doi.org/10.1021/acsomega.5c02195): with PBE+U = 3 eV, a FM semiconductor with 0.54 eV (up) and 1.95 eV (down) gaps.
  - [Qiao 2024](https://doi.org/10.1021/acs.nanolett.4c01416) (not read in full): room-temperature FM, 2.01 eV direct gap at K, mobility of about 10^6 cm² V⁻¹ s⁻¹.
  - Device proposals that assume the FM state: [Zhan 2023](https://doi.org/10.1103/PhysRevApplied.19.014020) (not read in full).
- **Optical or plasmonic data:** None found.
- **What it means for us:** C2DB stores VSi2N4 as non-magnetic, and our DFT check (4.77 eV Å^½ against the model's 8.40) was also non-magnetic. Both are in a state the literature rules out. In the FM ground state, plain PBE gives a half-metal or semimetal, so any Drude weight comes from one spin channel and is likely well below the NM value. With +U or HSE06 the material is gapped, and intraband ωP drops to zero. As an SPR candidate it should be flagged, or rerun spin-polarised before it is claimed.

### HfSi2As4 (SPR row)
- **Status:** Predicted only.
- **Prior work:** [Verzola 2024](https://doi.org/10.1021/acs.jpcc.3c08285), read via the OIST repository copy, studies MA2Z4 with M = Ti/Zr/Hf and Z = N…Bi. Its findings:
  - HfSi2As4 is one of five compounds that are topologically non-trivial under HSE06+SOC, with Z2 = 1.
  - It is a semimetal with a system gap of −866 meV and a 243 meV gap at Γ.
  - It is dynamically and thermally stable.
  - The T phase is lower in energy than the H phase for all 30 compounds. **Check which phase C2DB's 1HfSi2As4-1 is.** If it is the H phase, it is not the ground-state polymorph in that paper.
- **Other appearances:** It also appears in [Du 2025](https://doi.org/10.1016/j.jcis.2024.09.106) (not read in full), on Li–S battery hosts. Wang 2021 covers Hf phosphides but not HfSi2As4.
- **Magnetism:** Non-magnetic in C2DB and in Verzola.
- **Optical data:** None found.

### Hf4Cl2C3 (Cl-terminated Hf4C3 MXene, SPR row)
- **Status:** I found no paper on Hf4C3Cl2 itself, so it is predicted only, via C2DB.
- **Closest experimental work:**
  - Hf3C2Tz MXene made from a Hf–Al(Si)–C parent ([Zhou 2017](https://doi.org/10.1021/acsnano.7b00030) (not read in full)).
  - Cl-terminated MXenes made by Lewis-acid molten-salt etching ([Li 2019](https://doi.org/10.1021/jacs.9b00574) (not read in full); [Kamysbayev 2020](https://doi.org/10.1126/science.aba8311) (not read in full)).
  - I found no Hf4C3 MXene or Hf4AC3 MAX parent in what I searched.
- **Magnetism:** Non-magnetic in C2DB.
- **Assessment:** Plausible as a metal, and novel as a claim.

### Sr4Mn2Cl2O6 (top candidate in 4 rows)
- **Status:** The bulk parent Sr2MnO3Cl has been synthesised. It is a K2NiF4-type layered Mn(III) oxychloride with MnO5 square pyramids between SrCl layers ([Knee 2002, Chem. Commun.](https://doi.org/10.1039/B110122F) (not read in full)).
- **Magnetism:** Magnetic susceptibility shows antiferromagnetic ordering at about 95 K ([Knee 2002, MRS Proc.](https://doi.org/10.1557/PROC-718-D7.33) (not read in full)). C2DB instead stores the monolayer as a FM half-metal: 8 μB per cell, so 4 μB per Mn (high-spin d4), with a 2.9 eV gap (PBE) and a 5.6 eV gap (HSE06) in the gapped spin channel.
- **Electrical or optical data:** None found for the bulk or the monolayer. A Mn(III) d4 oxide with AFM order would normally be an insulator. That is my inference: the abstracts I read report no conductivity.
- **What it means for us:** This is the biggest risk in Table III. The 5.93 eV Å^½ Drude response rests on a FM, U = 0 metallic state, while the real parent is an AFM compound. Treat it as unconfirmed until a spin-polarised AFM PBE+U calculation shows it stays metallic.

### Sr4Mn2Br2O6 (4 rows)
- **Status:** I found no report of bulk Sr2MnO3Br or of the monolayer. It is a hypothetical bromide analogue of Sr2MnO3Cl. Knee & Weller report only the chloride.
- **Magnetism:** C2DB lists it as a FM half-metal, 8 μB. The same AFM and insulating caveat applies.

### Sr4Ni2Br2O6 (4 rows)
- **Status:** I found no report of bulk Sr2NiO3Br or of the monolayer, and C2DB lists no ICSD or COD parent.
- **Magnetism:** Magnetic in C2DB, at 1.94 μB per cell, which is about 1 μB per Ni (low-spin Ni(III) d7), with a 0 eV half-metal gap.
- **Assessment:** Novel, but untested.

### Na4O8 (NaO2 monolayer, anisotropic row)
- **Status:** Bulk NaO2 (sodium superoxide) is a well-known compound, and C2DB gives COD 2310700 as its parent. I found no work on a NaO2 monolayer.
- **Bulk magnetism:** Bulk NaO2 carries S = ½ on each O2⁻ ion in a narrow, partly filled π* band. It needs a Hubbard-type treatment (U ≈ 3.65 eV). Measured order sets in below about 43 K in the marcasite phase, with AFM correlations ([Solovyev 2014](https://doi.org/10.1039/c3ce41349g)). A spin-Peierls spin gap linked to π-orbital order has been reported ([Miyajima 2021](https://doi.org/10.1103/physrevb.104.l140402) (not read in full)).
- **C2DB:** Stores the monolayer as a FM half-metal, 4 μB per cell (1 μB per O2).
- **What it means for us:** The predicted anisotropic Drude response (1.26 / 4.24) very likely comes from treating a correlated π* Mott system at the FM U = 0 level. I would not present it as a plasmonic material without a caveat.

### NiTa2S6 and NiNb2S6 (anisotropic row)
- **Status:** I found no paper on either compound, as bulk or monolayer.
- **Nearest known relative:** The Pd analogue Ta2PdS6 is a known layered bulk compound. It has been exfoliated to atomic layers and used in a broadband phototransistor ([Yu 2020](https://doi.org/10.1002/adma.202005607) (not read in full)).
- **Magnetism:** Non-magnetic metals in C2DB, with E_hull = 0.
- **Assessment:** Novel. Citing the Pd and Pt family gives a structural precedent for the anisotropy.

## Suggested wording for the paper

1. The predicted ωP values are new for all nine materials. Cite C2DB ([Haastrup 2018](https://doi.org/10.1088/2053-1583/aacfc1) (not read in full); [Gjerding 2021](https://doi.org/10.1088/2053-1583/ac1059) (not read in full)) as the structure source.
2. Add a caveat that the Sr oxyhalide and NaO2 candidates are magnetic. Their parents are AFM, correlated compounds, and the metallic state comes from FM PBE without U. Cite Knee & Weller and Solovyev.
3. For VSi2N4, cite Cui 2021 and Akanda 2021, and state that its FM ground state is semiconducting at the PBE+U and HSE06 levels. This explains why a non-magnetic DFT value can't confirm the model. A spin-polarised rerun would be the fair test.
4. Present NiTa2S6, NiNb2S6, Sr4Ni2Br2O6, Sr4Mn2Br2O6 and Hf4Cl2C3 as previously unreported, with "to our knowledge".

Coverage: The search used web search and Crossref. I did not search Scopus or Web of Science, so an obscure report on the Br or Ni compounds could have been missed. The papers I read came to me as an automatic summary of their full text, not the text itself, so check any exact number against the paper before reusing it. Papers marked "(not read in full)" were read only as abstracts or titles.
