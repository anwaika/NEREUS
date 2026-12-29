# NEREUS

**An Integrated FEM–LBM Computational Framework for Deformation-Aware Control of Underwater Robotic Manipulators**

NEREUS is a multiphysics simulation and control framework for analyzing a two-link flexible underwater robotic manipulator. It integrates:
- **Finite Element Method (FEM):** Euler–Bernoulli beam theory for structural deformation, strain, and bending stress.
- **Lattice Boltzmann Method (LBM):** 2D D2Q9 fluid simulation for hydrodynamic flow fields, drag, and fluid disturbances.
- **Feedback Control:** Conventional vs. physics-informed (deformation-aware) PID control.

---

## Project Structure

```text
NEREUS/
├── nereus/
│   ├── __init__.py
│   ├── config.py          # Physical constants, material, fluid, and simulation parameters
│   ├── control/           # 2-link kinematics, rigid-body dynamics, and PID controllers
│   ├── fem/               # Euler-Bernoulli beam FEM solver (Month 1, Week 2)
│   ├── lbm/               # 2D D2Q9 LBM fluid solver (Month 1, Week 3)
│   ├── coupling/          # FSI coupling between LBM, FEM, and Control (Month 1-2)
│   └── ui/                # Interactive visualization dashboard (Month 2)
├── tests/                 # Validation benchmarks and unit tests
├── scripts/               # Runnable demo & experiment scripts
├── outputs/               # Generated plots and simulation results
└── requirements.txt
```

---

## Roadmap

- **Month 1 (Mid-Review Milestone):**
  - [x] Week 1: Repository setup, system configuration, 2-link kinematics/dynamics, and baseline PID control
  - [ ] Week 2: 1D/2D Euler–Bernoulli beam FEM solver & analytical cantilever validation
  - [ ] Week 3: 2D D2Q9 LBM fluid solver & cylinder-flow validation
  - [ ] Week 4: One-way FSI coupling (LBM hydrodynamic loads → FEM link deformation)
- **Month 2 (Completion):**
  - [ ] Week 5: Physics-informed (deformation-aware) PID controller
  - [ ] Week 6: Comparative study (Rigid vs. Flexible, Conventional vs. Physics-Informed PID)
  - [ ] Week 7: Quantitative metrics (end-effector error, max deformation, bending stress, settling time)
  - [ ] Week 8: Interactive Streamlit dashboard & documentation

---

## Quick Start

```bash
pip install -r requirements.txt
python scripts/demo_week1_rigid_pid.py
```

---

## References & Acknowledgments

- Kinematics/dynamics formulation inspired in part by standard DH & Newton-Euler underwater manipulator modeling (e.g., `LiuYuha0/underwater_robot_sim`).
- Al-khafaji & Mat Darus (2014), *Finite element method for dynamic modelling of an underwater flexible single-link manipulator*, J. Vibroengineering.
- Flouris et al. (2018), *Fluid structure interaction with curved space lattice Boltzmann*, Computers & Fluids.
