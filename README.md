# Fracture: fatigue crack arrest in a titanium bone plate

Code and results for the manuscript *"Fatigue crack arrest under a load that falls with healing: probabilistic fracture mechanics of a titanium femoral locking plate"*, Zulkifli Ahmad (in preparation for submission).

The study asks when a fatigue crack at a screw hole of a titanium bone plate arrests while the healing bone takes over the load. It is computational and uses published data only. No experiments were performed.

## Layout

| Folder | Content |
|---|---|
| `code/` | Steps 1 to 22, the crack model (`crack3d.py`), the healing and crack growth model (`healing_model.py`), the femur, plate and callus model (`femur_plate.py`) and the design model (`design_model.py`) |
| `results/` | Tables and result files behind the numbers of the paper |
| `figures/` | Figures 1 to 11 and S1 to S6, 400 dpi |
| `data/` | Outer and inner surfaces of the Muscle Standardised Femur |

## Run

    pip install -r requirements.txt
    python code/1_stress_intensity.py   # a few minutes
    python code/2_analysis.py           # about 5 minutes
    python code/3_figures.py
    python code/4_setup_figure.py       # Figure 2: plate design, mesh, boundary conditions
    python code/5_setup_checks.py       # model length and integration domain
    python code/6_femur_plate_runs.py   # femur, plate and callus model, about 10 minutes
    python code/6b_table_6mm.py         # stress intensity table for the 6 mm plate
    python code/6c_published_check.py   # comparison with a published model, about 8 minutes
    python code/7_design_analysis.py    # fracture probability of every design
    python code/8_femur_figures.py      # Figures 3 and 9
    python code/9_review_checks.py      # starting stress, healing spread, crack initiation, all holes, load rise; about 5 minutes
    python code/10_check_figure.py      # Figure S5
    python code/11_measured_load.py     # plate loads measured in patients, about 2 minutes
    python code/12_measured_load_figure.py  # Figure S4
    python code/13_crack_speed_simulation.py  # crack-tip simulation, about 5 minutes
    python code/14_predicted_growth_runs.py   # grade 4 prediction and healing model, about 3 minutes
    python code/15_predicted_growth_figure.py # Figure S6
    python code/16_summary_checks.py          # two values of Table 4, under 1 minute
    python code/17_measured_grade4.py         # curves measured on grade 4 titanium, about 1 minute
    python code/18_gap_movement.py            # movement in the fracture gap, about 11 minutes
    python code/19_movement_healing.py        # healing that depends on movement, about 13 minutes
    python code/20_movement_figure.py         # Figure 10
    python code/21_growth_number.py           # equivalent cycles and arrest criterion, about 1 minute
    python code/22_growth_number_figure.py    # Figure 11

pypardiso needs an Intel or AMD processor. On an Apple silicon Mac, replace `pypardiso.spsolve` in code/crack3d.py with `scipy.sparse.linalg.spsolve` (slower; not tested here).


Random sampling uses fixed seeds. Step 18 also writes `results/gap_strain.npz` (12 MB), which no later step needs and which is not included.

## Main results

For a plate with an initial crack of 0.05 to 0.5 mm, the probability of fracture within 52 weeks is 14.7% with normal healing, 49.1% when healing takes twice as long and 99.8% without healing. No plate fractured in 229,376 simulations when the equivalent cycles were fewer than the constant-load life. The probabilities depend on assumed inputs, listed in Table 2 of the paper. They compare scenarios and must not be used for decisions about patients.

## Sources of input data

- Plate, bench test and implanted stress: Bologna et al. 2023, doi:10.3389/fmede.2023.1241312. The plate width of 16.365 mm comes from an earlier calibration, doi:10.5281/zenodo.23696181.
- Plate load share: Kienast et al. 2016, doi:10.1302/2046-3758.55.2000611. Step counts: Brodke et al. 2025, doi:10.2106/JBJS.24.00842.
- Crack growth curves of grade 4 titanium: Fintová et al. 2017, doi:10.1016/j.ijfatigue.2017.01.028.
- Femur geometry: M. Viceconti, The "Muscle Standardised Femur" model, The University of Sheffield, 2017, doi:10.15131/shef.data.4578298.v1, CC BY 4.0. The files in `data/` are surfaces in STL format taken from that model.

The full list of sources is in the paper.

## Archive

Version 1.0.0 is archived on Zenodo: https://doi.org/10.5281/zenodo.25636881

## Licence

The code is under the MIT licence (see `LICENSE`). The femur surfaces in `data/` stay under CC BY 4.0 and must be credited to M. Viceconti.

## Use of AI

Claude (Anthropic) assisted with the code and the analysis. The author reviewed the content and takes responsibility for it.

## Contact

Zulkifli Ahmad, Faculty of Mechanical and Automotive Engineering Technology, Universiti Malaysia Pahang Al-Sultan Abdullah, 26600 Pekan, Pahang, Malaysia. kifli@umpsa.edu.my. ORCID 0000-0003-3206-567X.
