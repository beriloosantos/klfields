from generate_mesh import ProcessMesh
from solve_expansion import ComputeKL, EvaluateKL
import numpy as np
import chaospy as cp

# STEP 1: Create or read mesh file and then provide data required by KLE
ProcessMesh(dim=2, nx=22, ny=6, x0=0.0, x1=3.67, y0=0.0, y1=1.0, directory='squares_22_6')
ProcessMesh(meshfile="/home/lamap/source/CAD_codes/meshes/LV_mesh.xml", directory='LV_mesh')

# STEP 2: Read files, set number of terms to be saved and platform to run. Then, save eigenfunctions and eigenvalues
ComputeKL(directory='squares_22_6', n_trunc=10, platform='cpu')


# STEP 3: GENERATE RANDOM VARIABLES
n_kl=10
ns = 500
v = 1.0

dist_kl = cp.J(cp.Normal(0, v))
for i in range(n_kl-1):
    dist_kl = cp.J(dist_kl, cp.Normal(0, v))
dist = cp.J(dist_kl)
print(dist)
print(f"Number of input parameters: {n_kl}")
print(f"Number of samples: {ns}")
samples = dist.sample(ns)
print(np.shape(samples))
np.savetxt(f"outputs/dists_kl.txt", samples)

# STEP 4: 
# parametros: scalar/vec, ns, nkl
# caso escalar ou vetorial / gerar numeros aleatorios
# saidas: ns amostras, graficos de energia, decaimento de autovalores e nkl autofunções
EvaluateKL()