# QUEDSol: QUantum Electronic Descriptors in SOLution

Repository containing the **QUEDSol** framework as presented in the publication:

> *"From Vacuum Geometry to Solution-Phase Electronic Properties and Thermodynamics via Equivariant Neural Networks."* (https://chemrxiv.org/doi/full/10.26434/chemrxiv.15010245/v1)

QUEDSol allows the user to rapidly generate electronic descriptors representative of the **solvated phase** starting from **gas-phase coordinates**.

---

## Repository Structure

- **`enn/`** — Property prediction models trained with *MACE* on the 70-set. All other models (*Allegro* and smaller training sets) are available for download from the associated **Zenodo** repository (https://doi.org/10.5281/zenodo.22704381).
- **`models_analysis/`** — Scripts to reproduce the results presented in the original publication.
- **`scripts/`** — All scripts necessary to employ the QUEDSol framework, for both hydration free energy predictions and custom studies.

---

## Requirements

- **MACE-torch** — Required to run the scripts. See the [official installation guide](https://mace-docs.readthedocs.io/en/latest/guide/installation.html).
- **SHAP** — Required for the feature importance analysis. See the [SHAP documentation](https://shap.readthedocs.io/en/latest/).
- **SciPy** — We recommend updating to any version **> 1.9**.

---

## Citation

If you use QUEDSol in your research, please cite the original publication:

```bibtex
@article{hilfiker2026vacuum,
  title={From Vacuum Geometry to Solution-Phase Electronic Properties and Thermodynamics via Equivariant Neural Networks},
  author={Hilfiker, Mathias and D’Amore, Lorenzo and Van Rompaey, Dries and Klähn, Marco and Engkvist, Ola and Tkatchenko, Alexandre and Medrano Sandonas, Leonardo},
  year={2026}
}
```

Please also cite the associated **Zenodo** repository if you use the downloadable model weights.

