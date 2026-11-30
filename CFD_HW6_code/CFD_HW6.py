###################################################################
#                                                                 #
#          Computational Fluid Dynamics (24-718) - HW6            #
#                                                                 #
###################################################################


# Import required python modules
import numpy as np
import time

# Import additional modules
import methods
import plots



if __name__ == "__main__":

    # Input Data ##################################################

    lx = 0.4      #[m]
    ly = 0.4      #[m]
    dx = 0.01     #[m]
    dy = 0.01     #[m]
    dt_1 = 0.0005 #[s]
    dt_2 = 0.002  #[s]
    t_max = 3.0   #[s]    
    nu = 0.01     #[s/m^2]

    tol = 0.00001
    
    # Define number of points
    
    Nx = round(lx/dx)
    Ny = round(ly/dy)
    num_timesteps_1 = round(t_max/dt_1)
    num_timesteps_2 = round(t_max/dt_2)
    
    # Make position arrays
    
    x_pos = np.linspace(0, lx, Nx+1)
    y_pos = np.linspace(0, ly, Ny+1)

    # Define Initial condition:
    uo = 5.0    #[m/s]
    u1 = 1.2    #[m/s]
    vo = 0.0    #[m/s]

    # Define Boundary conditions:

    # PART 1:   BC = 1 
    
    # PART 2:   BC = 2
    
    
    # Run Problem Code
    
    # Set up boundaries
    
    BC_1 = 1
    BC_2 = 2
    
    u_bc_v1, u_bc_h1, v_bc_v1, v_bc_h1 = methods.Boundary_Conditions(uo, u1, vo, Nx, Ny, BC_1)
    u_bc_v2, u_bc_h2, v_bc_v2, v_bc_h2 = methods.Boundary_Conditions(uo, u1, vo, Nx, Ny, BC_2)

    ###############################################################

    
    print('Number of points (x-direction): {0:2d} '.format(Nx+1))
    print('Number of points (y-direction): {0:2d} '.format(Ny+1))
    print('Mesh size (dx): {0:.8f} m'.format(dx))
    print('Mesh size (dy): {0:.8f} m'.format(dy))
    print('Number of time steps 1: {0:2d} '.format(num_timesteps_1))
    print('Number of time steps 2: {0:2d} '.format(num_timesteps_2))
    print('Time step 1 (dt_1): {0:.8f} s'.format(dt_1))
    print('Time step 2 (dt_2): {0:.8f} s'.format(dt_2))


    # Implicit schemes

    # Matrix inversion (np.linlg.inv()):      solverID = 0 
    # LU decomposition (np.linalg.solve()):   solverID = 1
    # Tri-diagonal Matrix Algorithm :         solverID = 2
    # Iterative solver - Point Jacobi:        solverID = 3
    # Iterative solver - Gauss Seidel:        solverID = 4
    # Iterative solver - SOR:                 solverID = 5


    # PART 1

    solverID = 1
    q = 0
    start = time.time()
    w_p1a, psi_p1a, u_p1a, v_p1a = methods.CavityFlow_SfV(u_bc_h1, u_bc_v1, v_bc_h1, v_bc_v1, nu, dt_1, dx, dy, Nx, Ny, num_timesteps_1, q, solverID, BC_1, tol)
    end = time.time()
    print('time elpased: {0:.8f} s'.format(end - start))
    for i in range(0,3):
        print('Time Record ', i)
        print('w = ', w_p1a[i][20,30])
        print('psi = ', psi_p1a[i][20,30])
        print('u = ', u_p1a[i][20,30])
        print('v = ', v_p1a[i][20,30])
    
    solverID = 1
    q = 0.5
    start = time.time()
    w_p1b, psi_p1b, u_p1b, v_p1b = methods.CavityFlow_SfV(u_bc_h1, u_bc_v1, v_bc_h1, v_bc_v1, nu, dt_1, dx, dy, Nx, Ny, num_timesteps_1, q, solverID, BC_1, tol)
    end = time.time()
    print('time elapsed: {0:.8f} s'.format(end-start))
    for i in range(0,3):
        print('Time Record ', i)
        print('w = ', w_p1b[i][20,30])
        print('psi = ', psi_p1b[i][20,30])
        print('u = ', u_p1b[i][20,30])
        print('v = ', v_p1b[i][20,30])

    # PART 2

    solverID = 1
    q = 0.25
    start = time.time()
    w_p2, psi_p2, u_p2, v_p2 = methods.CavityFlow_SfV(u_bc_h2, u_bc_v2, v_bc_h2, v_bc_v2, nu, dt_2, dx, dy, Nx, Ny, num_timesteps_2, q, solverID, BC_2, tol)
    end = time.time()
    print('time elpased: {0:.8f} s'.format(end - start))
    for i in range(0,3):
        print('Time Record ', i)
        print('w = ', w_p2[i][20,30])
        print('psi = ', psi_p2[i][20,30])
        print('u = ', u_p2[i][20,30])
        print('v = ', v_p2[i][20,30])



    # Plot results

    # Plot problem 1 q = 0 at 3.0 seconds
    plots.VelocityField(x_pos, y_pos, u_p1a[2].T, v_p1a[2].T,'Streamlines (q=0)','streamlines_q_0.png')
    plots.VelocityVectors(x_pos, y_pos, u_p1a[2].T, v_p1a[2].T, 'Velocity Vectors (q=0)','vectors_q_0.png')
    plots.VorticityContours(x_pos, y_pos, w_p1a[2].T, 'Vorticity Contour (q=0)', 'vorticity_q_0.png')
    
    # Plot problem 1 q = 0.5 at 3.0 seconds
    plots.VelocityField(x_pos, y_pos, u_p1b[2].T, v_p1b[2].T, 'Streamlines (q=0.5)', 'streamlines_q_0.5.png')
    plots.VelocityVectors(x_pos, y_pos, u_p1b[2].T, v_p1b[2].T, 'Velocity Vectors (q=0.5)', 'vectors_q_0.5.png')
    plots.VorticityContours(x_pos, y_pos, w_p1b[2].T, 'Vorticity Contour (q=0.5)', 'vorticity_q_0.5.png')
    
    # Plot problem 2 q = 0.25 at 3.0 seconds
    plots.VelocityField(x_pos, y_pos, u_p2[2].T, v_p2[2].T, 'Open Cavity Streamlines (q=0.25)', 'streamlines_q_0.25.png')
    plots.VelocityVectors(x_pos, y_pos, u_p2[2].T, v_p2[2].T, 'Open Cavity Velocity Vectors (q=0.25)', 'vectors_q_0.25.png')
    plots.VorticityContours(x_pos, y_pos, w_p2[2].T, 'Open Cavity Vorticity Contour (q=0.25)', 'vorticity_q_0.25.png')
