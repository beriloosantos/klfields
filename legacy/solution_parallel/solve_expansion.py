import sys, os
import numpy as np
from scipy import sparse
import argparse
import re

# FEniCS imports (if available)
try:
    from dolfin import *
    FENICS_AVAILABLE = True
except ImportError:
    FENICS_AVAILABLE = False
    print("Warning: FEniCS is not available. Some functionality may be limited.")

class ComputeKL:
    # TODO adapt C and CUDA files to accept different kinds of cov_functions
    # TODO corrrect C and CUDA to receive properly information
    # TODO corrrect C and CUDA to truncate the saving of files

    def __init__(self, directory=None, n_trunc=100, platform='cpu', sigma_kl=1., l_kl=1.):
        """
        Compute Karhunen-Loève Expansion through C or CUDA.
        It is necessary to provide the directory path whose files from ProcessMesh are contained

        directory [Directory containing data to read]:  type=str,   default=None
        n_trunc [Number of terms to save]:              type=int,   default=100
        platform [Plataform to solve the expansion]:    type=str,   default='cpu',   choices=['cpu', 'gpu']
        sigma_kl [KL parameter]:                        type=float, default=1.
        l_kl [KL parameter]:                            type=float, default=1.
        """
        self.directory = directory
        self.n_trunc = n_trunc
        self.platform = platform
        self.sigma_kl = sigma_kl
        self.l_kl = l_kl

        assert directory is not None, 'You must provide the directory path containing ProcessMesh files'
        if not os.path.exists(directory):
            raise FileNotFoundError(f"Directory '{directory}' does not exist")

        self.extract_info_from_file()

        if platform == 'cpu':
            self.solve_in_cpu()
        elif platform == 'gpu':
            self.solve_in_gpu()
        else:
            raise ValueError('Platform must be "cpu" or "gpu"')


    def extract_info_from_file(self):
        """Find info file and extract necessary data for computation"""
        directory = self.directory

        # Find files containing 'info' in their name
        info_files = [f for f in os.listdir(directory) if 'info' in f.lower()]
        
        if not info_files:
            raise FileNotFoundError(f"Info file not found in '{directory}'")

        # Use the first info file found
        info_file_path = os.path.join(directory, info_files[0])

        with open(info_file_path, 'r') as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                if ':' in line:
                    key, value = line.split(':', 1)
                    key = key.strip()
                    value = value.strip()
                    try:
                        if key == 'dimension':
                            self.dim = int(value)
                        elif key == 'num_vertices':
                            self.num_vertices = int(value)
                        elif key == 'num_cells':
                            self.num_cells = int(value)
                        elif key == 'dof_coordinates_shape':
                            numbers = re.findall(r'\d+', value)
                            if len(numbers) >= 2:
                                self.dof_coordinates_shape = (int(numbers[0]), int(numbers[1]))
                    except ValueError as e:
                        print(f"Error converting value for '{key}': {e}")

        print(f"Data extracted from: {info_files[0]}")
        print(f"Dimension: {self.dim}")
        print(f"Number of vertices: {self.num_vertices}")
        print(f"Number of cells: {self.num_cells}")
        print(f"DOF coordinates shape: {self.dof_coordinates_shape}")
        
        if self.n_trunc > self.num_cells-1:
            self.n_trunc = self.num_cells-1
            print(f'n_trunc too large: changed to {self.num_cells-1}')

    def solve_in_cpu(self):
        # run compute_KL.c
        print('Solving eigenvalue problem with C (OpenMP)')
        pass

    def solve_in_gpu(self):
        # run compute_KL.cu
        print('Solving eigenvalue problem with CUDA')
        pass

# caso escalar ou vetorial / gerar numeros aleatorios / chamar em codigo c/cuda o evaluateKL
# saidas: ns amostras, graficos de energia, decaimento de autovalores e nkl autofunções
class EvaluateKL:
    """
    Evaluates the KL expansion at a given sample (eta)
    F_{KL} = F_bar + sum_k ( eta_k * sqrt(lamb_k) * phi_k )
    where
    - F_bar    -> is the baseline fireld (reference)
    - F_{KL}   -> is the "random perturbation"
    """
    def __init__(self, directory=None, plots=True, mean_field=None, random_variables=None, n_kl=10):

        self.directory = directory
        self.plots = plots
        self.mean_field = mean_field
        self.random_variables = random_variables
        self.n_kl = n_kl
    
        assert directory is not None, 'You must provide the directory path containing ProcessMesh files.'
        if not os.path.exists(directory):
            raise FileNotFoundError(f"Directory '{directory}' does not exist")

        is_filename = False
        mesh_files = [f for f in os.listdir(directory) if 'mesh' in f.lower()]
        for filename in mesh_files:
            if filename.endswith(".xdmf") or filename.endswith(".xml"):
                self.mesh = Mesh(filename)
                self.dim = self.mesh.geometry().dim()
                print(f"Mesh file '{filename}' loaded: {self.dim}D with "
                    f"{self.mesh.num_cells()} cells and {self.mesh.num_vertices()} vertices")
                is_filename = True
        if not is_filename:
            raise ValueError('Mesh file did not found.')

        self.nelems = self.mesh.num_cells()
        self.npoints = self.mesh.num_vertices()

        if random_variables is None:
            raise ValueError('Random variables missing.')

        if self.n_kl > self.nelems:
            self.n_kl = self.nelems
            print(f'n_kl too large: changed to {self.nelems}')

        self.load_eigen()

        self.generate_samples()

        if plots:
            self.make_plots()

    def load_eigen(self):
        self.eigenvalues = np.zeros(self.n_kl)
        self.eigenfunctions = np.zeros((self.n_kl, self.n_kl))
        pass

    def generate_samples(self):

        VCG1 = FunctionSpace(self.mesh, "Lagrange", 1)    
        VDG0 = FunctionSpace(self.mesh, "DG", 0)

        self.n_samples = np.shape(self.random_variables)[0]
        lamb = self.eigenvalues
        phi = self.eigenfunctions

        for i in range(self.n_samples):
            eta = self.random_variables[i]
            PKL = np.zeros(self.nelems)

            for k in range(self.n_kl):
                term = eta * sqrt(lamb[k]) * phi[:,k]
                mod = phi[:,k]
                PKL[:] = PKL[:] + term

                modf = Function(VCG1)
                modf.vector().set_local( mod )
                modf_cells = project(modf, VDG0)
                modf_cells_array = modf_cells.vector().get_local()

            # sum pertubation to the field (eq. 10)
            if self.mean_field is None:
                pnew = PKL
            else:
                # TODO pnew = mean_field + PKL
                pass
            ptemp = Function(VCG1)
            ptemp.vector().set_local( pnew )
            pnew_cells = project(ptemp, VDG0)
            pnew_cells_array = pnew_cells.vector().get_local()

            # TODO save pnew_cells and pnew_cells array as 'sample_{i}'
            
            if self.plots:
                # TODO plot samples
                pass

    def make_plots(self):
        pass


def main():
    parser = argparse.ArgumentParser(description='Compute Karhunen-Loève Expansion through C or CUDA')
    parser.add_argument('--directory',      type=str,   default=None,                                 help='Directory containing data to read')
    parser.add_argument('--n_trunc',        type=int,   default=100,                                  help='Number of terms to save')
    parser.add_argument('--platform',       type=str,   choices=['cpu', 'gpu'],    default='cpu',     help='Plataform to solve the expansion')
    parser.add_argument('--sigma_kl',       type=float, default=1.,                                   help='KL parameter')
    parser.add_argument('--l_kl',           type=float, default=1.,                                   help='KL parameter')

    args = parser.parse_args()

    ComputeKL(
        directory=args.directory,
        n_trunc=args.n_trunc,
        platform=args.platform,
        sigma_kl=args.sigma_kl,
        l_kl=args.l_kl
    )

    EvaluateKL(
        directory=args.directory,
        plots=True,
        mean_field=None,
        random_variables=np.zeros(6396),
        n_kl=6396
    )

if __name__ == "__main__":

    main()
