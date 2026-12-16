# klfields demos

Short, runnable tutorials. Each demo exists as a plain script (`NN_name.py`, cells marked with `# %%`) and as a
Jupyter notebook (`NN_name.ipynb`, with outputs and figures). The scripts are the source: edit them and rebuild the
notebooks with `python demos/build_notebooks.py`.

| demo | what you learn | run time* |
|---|---|---|
| [01_quickstart](01_quickstart.ipynb) | mesh, covariance, `kf.solve`, eigenvalue decay, `variance_fraction`, `truncate`, `sample`, building a realization by hand, sampling methods (`mc`, `lhs`, `sobol`, `halton`), saving the germs with `save_samples`, save/load | seconds |
| [02_covariances](02_covariances.ipynb) | squared exponential, Matérn, exponential, rational quadratic; correlation length; 2D anisotropy; user kernels with `Isotropic` and `Callable` (non-stationary); `from_legacy` | < 1 min |
| [03_meshes_and_solvers](03_meshes_and_solvers.ipynb) | built-in and file meshes (3D left ventricle), consistent/lumped/external mass matrices, `eigh`/`lanczos`/`block`, matrix-free memory, Nyström `evaluate_modes` | ~1 min |
| [04_gpu](04_gpu.ipynb) | `backend="cuda"`, double vs mixed precision, accuracy check (skipped without a GPU) | < 1 min |
| [05_spe10_permeability](05_spe10_permeability.ipynb) | log-normal permeability on SPE10; **inverse problem**: projecting the SPE10 field on the KL basis, energy vs number of modes and error; Monte Carlo through a Darcy flow model | ~3 min |
| [06_vector_fields_and_fibers](06_vector_fields_and_fibers.ipynb) | `vector_kl` with correlated components; uncertain cardiac fibers on a left ventricle and on a left atrium surface mesh | ~1 min |

\*on a laptop (4 cores).

## Running

```bash
# from the repository root, with klfields installed (pip install -e .)
python demos/01_quickstart.py               # as a script (figures open in windows)
jupyter lab demos/                          # or open the notebooks

pip install nbformat nbclient ipykernel     # only to rebuild the notebooks
python demos/build_notebooks.py             # rebuild and execute all
python demos/build_notebooks.py 05          # just one
```

The demos read the SPE10 layer and the LV mesh from `data/`. Longer, end-to-end studies are in `examples/`.
