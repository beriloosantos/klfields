import sys, os
import dolfin as df
from dolfin import *
# import dolfinx
import numpy as np
from scipy import sparse
import argparse
import meshio
import ufl
import pyvista as pv


class ProcessMesh:

    def __init__(self, dim=2, nx=1, ny=1, nz=1, x0=0.0, x1=1.0, y0=0.0, y1=1.0, z0=0.0, z1=1.0, meshfile=None, directory='kl_files'):
        """
        Mesh generator or processor.
        If meshfile is None, generates a structured grid.
        If meshfile is provided, reads and processes the file.

        dim [Mesh dimension (1, 2, 3)]: type=int,   default=2
        nx [Number of cells in x]:      type=int,   default=1
        ny [Number of cells in y]:      type=int,   default=1
        nz [Number of cells in z]:      type=int,   default=1
        x0 [Initial x coordinate]:      type=float, default=0.0
        x1 [Final x coordinate]:        type=float, default=1.0
        y0 [Initial y coordinate]:      type=float, default=0.0
        y1 [Final y coordinate]:        type=float, default=1.0
        z0 [Initial z coordinate]:      type=float, default=0.0
        z1 [Final z coordinate]:        type=float, default=1.0
        meshfile [Mesh filename]:       type=str,   default=None
        directory [Path to directory]:        type=str,   default='kl_files'
        """

        self.dim = dim
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.x0 = x0
        self.x1 = x1
        self.y0 = y0
        self.y1 = y1
        self.z0 = z0
        self.z1 = z1
        self.meshfile = meshfile
        self.directory = directory

        os.makedirs(directory, exist_ok=True)
        print(directory)
        assert os.path.exists(directory), 'directory does not exist'
        
        if meshfile:
            print(f"Processing mesh file: {meshfile}")
        else:
            print(f"ProcessMesh initialized for {dim}D mesh")
            print("Generating structured mesh")
            if dim == 1:
                print(f"nx={nx}, x0={x0}, x1={x1}")
            elif dim == 2:
                print(f"nx={nx}, x0={x0}, x1={x1}, ny={ny}, y0={y0}, y1={y1}")
            elif dim == 3:
                print(f"nx={nx}, x0={x0}, x1={x1}, ny={ny}, y0={y0}, y1={y1}, nz={nz}, z0={z0}, z1={z1}")

        if meshfile is None:
            self.make_mesh()
        else:
            self.process_mesh_file(meshfile)


    def generate_structured_grid(self):
        """Generate mesh with 1, 2 or 3 dimensions"""
        if self.dim == 1:
            mesh = IntervalMesh(self.nx, self.x0, self.x1)
        elif self.dim == 2:
            p0 = Point(self.x0, self.y0)
            p1 = Point(self.x1, self.y1)
            mesh = RectangleMesh.create([p0, p1], [self.nx, self.ny], CellType.Type.quadrilateral)
        elif self.dim == 3:
            p0 = Point(self.x0, self.y0, self.z0)
            p1 = Point(self.x1, self.y1, self.z1)
            mesh = BoxMesh.create([p0, p1], [self.nx, self.ny, self.nz], CellType.Type.hexahedron)
        else:
            raise ValueError("Dimension must be 1, 2 or 3")
        return mesh


    def save_coordinates(self, p, filename=None):
        """ Save coordinates to a text file """
        np.savetxt(os.path.join(self.directory, filename), p, fmt='%.15e')


    def save_mesh_data(self):
        """
        Save coordinates, mass matrix and mesh info for a given mesh
        """
        dim = self.dim
        mesh = self.mesh

        # Coordinates of the points
        V = FunctionSpace(mesh, 'Lagrange', 1)
        p = V.tabulate_dof_coordinates()

        print(f"Coordinates shape: {p.shape}")
        print(f"Space dimension: {p.shape[1]}")

        # Save coordinates
        self.save_coordinates(p.T, f'coordinates_{dim}_{mesh.num_cells()}.txt')

        # Variational terms
        u = TrialFunction(V)
        v = TestFunction(V)
        a_M = u * v * dx
        
        # Assemble matrices
        M = assemble(a_M)

        # Extract sparse matrix in CSR format
        row, col, val = as_backend_type(M).mat().getValuesCSR()
        M_coo = sparse.csr_matrix((val, col, row)).tocoo()

        # Save mass matrix
        np.savetxt(os.path.join(self.directory, f"Matrix_M_{dim}_{mesh.num_cells()}.txt"), 
                np.column_stack((M_coo.row, M_coo.col, M_coo.data)), 
                fmt=['%d', '%d', '%.15e'])

        # Save additional mesh information
        with open(os.path.join(self.directory, f"mesh_info_{dim}_{mesh.num_cells()}.txt"), "w") as f:
            f.write(f"dimension: {dim}\n")
            f.write(f"num_vertices: {mesh.num_vertices()}\n")
            f.write(f"num_cells: {mesh.num_cells()}\n")
            f.write(f"dof_coordinates_shape: {p.shape}\n")
        
        # Save mesh in XML or XDMF format
        try:
            xml_filename = os.path.join(self.directory, f"mesh_{dim}_{mesh.num_cells()}.xml")
            mesh_file = File(xml_filename)
            mesh_file << mesh
            print(f"Mesh saved in XML format: {xml_filename}")
        except:
            xdmf_filename = os.path.join(self.directory, f"mesh_{dim}_{mesh.num_cells()}.xdmf")
            with XDMFFile(MPI.comm_world, xdmf_filename) as xdmf_file:
                xdmf_file.write(mesh)
            print(f"Mesh saved in XDMF format: {xdmf_filename}")


    def make_mesh(self):
        """
        Generate structured mesh and save data
        """
        self.mesh = self.generate_structured_grid()
        print(f"Mesh {self.dim}D generated with {self.mesh.num_cells()} cells and {self.mesh.num_vertices()} vertices")
        self.save_mesh_data()


    def plot_mesh(self):
        """Plot the mesh using PyVista"""
        try:
            # Create a plotter
            plotter = pv.Plotter(off_screen=True)

            # Get vertex coordinates
            vertices = self.mesh.coordinates()

            # Get cells - use a different name to avoid conflict
            mesh_cells = []
            for cell in df.cells(self.mesh):
                mesh_cells.append(cell.entities(0))
            mesh_cells = np.array(mesh_cells)

            # Create array of cells in PyVista format
            if self.dim == 2:
                # For 2D meshes (triangles or quadrilaterals)
                if mesh_cells.shape[1] == 3:  # Triangles
                    cell_types = np.full(mesh_cells.shape[0], pv.CellType.TRIANGLE)
                    cells_pv = np.insert(mesh_cells, 0, 3, axis=1)
                else:  # Quadrilaterals
                    cell_types = np.full(mesh_cells.shape[0], pv.CellType.QUAD)
                    cells_pv = np.insert(mesh_cells, 0, 4, axis=1)
            else:
                # For 3D meshes (tetrahedra or hexahedra)
                if mesh_cells.shape[1] == 4:  # Tetrahedra
                    cell_types = np.full(mesh_cells.shape[0], pv.CellType.TETRA)
                    cells_pv = np.insert(mesh_cells, 0, 4, axis=1)
                else:  # Hexahedra
                    cell_types = np.full(mesh_cells.shape[0], pv.CellType.HEXAHEDRON)
                    cells_pv = np.insert(mesh_cells, 0, 8, axis=1)

            grid = pv.UnstructuredGrid(cells_pv.ravel(), cell_types, vertices)
            plotter.add_mesh(grid, show_edges=True, color='lightblue', opacity=0.8)
            plotter.add_points(vertices, color='red', point_size=5)
            plotter.camera_position = 'xy'
            plotter.camera.zoom(1.2)

            plotter.add_text(f"Mesh: {self.dim}D, {self.mesh.num_cells()} cells, {self.mesh.num_vertices()} vertices", position='upper_edge', font_size=20)

            # Save screenshot
            if hasattr(self, 'meshfile') and self.meshfile:
                plot_filename = os.path.join(self.directory, (os.path.splitext(os.path.basename(self.meshfile))[0] + "_plot.png"))
            else:
                plot_filename = os.path.join(self.directory, f"mesh_plot_{self.dim}d.png")
        
            plotter.screenshot(plot_filename)
            print(f"Mesh plot saved as {plot_filename}")

            plotter.close()

        except Exception as e:
            print(f"Error plotting mesh with PyVista: {e}")
            import traceback
            traceback.print_exc()


    def process_mesh_file(self, filename):
        """
        Read mesh file and create coordinates/matrix/info files
        """
        if not os.path.exists(filename):
            raise FileNotFoundError(f"Mesh file '{filename}' not found.")

        # if filename.endswith(".msh"):
        #     # Use meshio to read the .msh file
        #     import tempfile
        #     msh = meshio.read(filename)
            
        #     # Criar arquivo temporário no formato XDMF
        #     with tempfile.NamedTemporaryFile(suffix='.xdmf', delete=False) as temp_file:
        #         temp_filename = temp_file.name
            
        #     # Escrever o mesh no formato XDMF
        #     meshio.write(temp_filename, msh)
            
        #     # Ler o arquivo XDMF com o DOLFIN
        #     self.mesh = Mesh()
        #     with XDMFFile(temp_filename) as infile:
        #         infile.read(self.mesh)
            
        #     # Remover arquivo temporário
        #     os.remove(temp_filename)
            
        #     self.dim = self.mesh.geometry().dim()
        #     print(f"Mesh file '{filename}' loaded: {self.dim}D with "
        #         f"{self.mesh.num_cells()} cells and {self.mesh.num_vertices()} vertices")

        if filename.endswith(".xdmf") or filename.endswith(".xml"):
            self.mesh = Mesh(filename)
            self.dim = self.mesh.geometry().dim()
            print(f"Mesh file '{filename}' loaded: {self.dim}D with "
                  f"{self.mesh.num_cells()} cells and {self.mesh.num_vertices()} vertices")

        else:
            raise ValueError("Unsupported mesh file format. Use .xdmf, or .xml")

        self.plot_mesh()
        self.save_mesh_data()


def main():
    parser = argparse.ArgumentParser(description='Generate FEniCS meshes for different dimensions')
    parser.add_argument('--dim',      type=int,   choices=[1, 2, 3], default=2, help='Mesh dimension (1, 2, 3)')
    parser.add_argument('--nx',       type=int,   default=220,                  help='Number of cells in x')
    parser.add_argument('--ny',       type=int,   default=60,                   help='Number of cells in y')
    parser.add_argument('--nz',       type=int,   default=85,                   help='Number of cells in z')
    parser.add_argument('--x0',       type=float, default=0.0,                  help='Initial x coordinate')
    parser.add_argument('--x1',       type=float, default=3.67,                 help='Final x coordinate')
    parser.add_argument('--y0',       type=float, default=0.0,                  help='Initial y coordinate')
    parser.add_argument('--y1',       type=float, default=1.0,                  help='Final y coordinate')
    parser.add_argument('--z0',       type=float, default=0.0,                  help='Initial z coordinate')
    parser.add_argument('--z1',       type=float, default=1.0,                  help='Final z coordinate')
    parser.add_argument('--meshfile', type=str,   default=None,                 help='Base filename for output')
    parser.add_argument('--directory',type=str,   default='kl_files',           help='Path to directory to save file')

    args = parser.parse_args()

    ProcessMesh(
        dim=args.dim,
        nx=args.nx,
        ny=args.ny,
        nz=args.nz,
        x0=args.x0,
        x1=args.x1,
        y0=args.y0,
        y1=args.y1,
        z0=args.z0,
        z1=args.z1,
        meshfile=args.meshfile,
        directory=args.directory
    )


if __name__ == "__main__":

    main()
