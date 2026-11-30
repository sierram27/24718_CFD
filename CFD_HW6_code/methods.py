###################################################################
#                                                                 #
#         Computational Fluid Dynamics (24-718) - Methods         #
#                                                                 #
###################################################################


import numpy as np
from numba import jit

def Boundary_Conditions(uo, u1, v, Nx, Ny, BC):
    u_bc_v = np.zeros([Ny+1,2])
    u_bc_h = np.zeros([Nx+1,2])

    v_bc_v = np.zeros([Ny+1,2])
    v_bc_h = np.zeros([Nx+1,2])


    if BC == 1:

        #PART 1

        # left boundary
        u_bc_h[:,0] = 0
        # right boundary
        u_bc_h[:,1] = 0
        # bottom boundary
        u_bc_v[:,0] = 0
        # top boundary 
        u_bc_v[:,1] = uo

        # left boundary
        v_bc_h[:,0] = 0
        # right boundary
        v_bc_h[:,1] = 0
        # bottom boundary
        v_bc_v[:,0] = 0
        # top boundary 
        v_bc_v[:,1] = 0
    
    elif BC == 2:

        # PART 2

        # left boundary
        u_bc_h[0:20,0] = 0
        u_bc_h[20:31,0] = u1
        u_bc_h[31:40,0] = 0
        # right boundary
        u_bc_h[0:10,1] = 0
        u_bc_h[10:21,1] = u1
        u_bc_h[21:40,1] = 0
        # bottom boundary
        u_bc_v[:,0] = 0
        # top boundary 
        u_bc_v[:,1] = uo

        # left boundary
        v_bc_h[:,0] = 0
        # right boundary
        v_bc_h[:,1] = 0
        # bottom boundary
        v_bc_v[0,:] = 0
        # top boundary 
        v_bc_v[1,:] = 0
    
    return u_bc_v, u_bc_h, v_bc_v, v_bc_h


def StreamFunctionBC(u, v, psi, dx, dy, Nx, Ny):
    """
    You can use this function to define the boundary nodal values of psi
    """

    psi[:,0] = 0
    psi[:,Ny] = 0.12
    
    for j in range(0,Ny+1):
        for i in range(0,Nx+1):
            if i == 0:
                if j <= 20:
                    psi[i,j] = 0
                elif j <= 30:
                    psi[i,j] = 1.2*(j*dy - 0.2)
                else:
                    psi[i,j] = 0.12
            elif i == Nx:
                if j <= 10:
                    psi[i,j] = 0
                elif j <= 20:
                    psi[i,j] = 1.2*(j*dy - 0.1)
                else:
                    psi[i,j] = 0.12

    return psi


def CavityFlow_SfV(u_bc_h, u_bc_v, v_bc_h, v_bc_v, nu, dt, dx, dy, Nx, Ny, num_timesteps, q, solverID, BC, tol):
    """
    The lid-driven cavity flow problem solved using Stream Function-Vorticity formulation

    Input:
    u_bc_h: horizontal velocity boundary condition
    u_bc_v: vertical velocity boundary condition
    v_bc_h: horizontal velocity boundary condition
    v_bc_v: vertical velocity boundary condition
    nu: kinematic viscosity
    dt: time step
    dx: grid spacing in x
    dy: grid spacing in y
    Nx: number of grid points in x
    Ny: number of grid points in y
    num_timesteps: number of time steps
    q: upwind scheme parameter
    solverID: Poisson solver ID
    BC: boundary condition ID
    """
    mu_x = nu*dt/(dx*dx)
    mu_y = nu*dt/(dy*dy)
    a = dt/(4*dx*dy)
    
    psi_t = []     # you can use this to store psi at time points of interest
    w_t =[]        # you can use this to store w at time points of interest
    u_t = []
    v_t = []


    # STEP 1: Initialize velocity field
    # ------------------------------------------------------
    u = np.zeros([Nx+1,Ny+1])
    v = np.zeros([Nx+1,Ny+1])

    u[:,0] = u_bc_v[:,0]    
    u[:,-1] = u_bc_v[:,1]    
    u[0,1:Nx] = u_bc_h[1:Nx,0]    
    u[-1,1:Nx] = u_bc_h[1:Nx,1]


    # STEP 2: Compute w on interior nodes
    # ------------------------------------------------------
    w = np.zeros([Nx+1,Ny+1])

    for j in range(1,Ny):
        for i in range(1,Nx):
            w[i,j] = ((v[i+1,j]-v[i-1,j])/(2*dx)) - ((u[i,j+1]-u[i,j-1])/(2*dy))



    # STEP 3: Compute psi on interior nodes
    # ------------------------------------------------------
    psi = np.zeros([Nx+1,Ny+1])
    check = 1
    n = 0

    if BC==2:
        psi = StreamFunctionBC(u, v, psi, dx, dy, Nx, Ny)
    
    while check > tol and n < 10000:
        psi_old = psi.copy()
        for j in range(1,Ny):
            for i in range(1,Nx):
                psi[i,j] = (dx*dx*dy*dy*w[i,j] + dy*dy*(psi[i-1,j]+psi_old[i+1,j]) + dx*dx*(psi[i,j-1]+psi_old[i,j+1]))/(2*(dx*dx+dy*dy))
        check = np.max(abs(psi-psi_old))
        n = n + 1



    # STEP 4: Compute BCs for w
    # ------------------------------------------------------
    if BC == 1:
        for j in range(0,Ny+1):
            for i in range(0,Nx+1):
                if j == 0:
                    w[i,j] = -2*psi[i,1] / (dy*dy)
                elif j == Ny:
                    w[i,j] = -2*psi[i,Ny-1]/(dy*dy) - 2*u[i,j]/dy
                elif i == 0:
                    w[i,j] = -2*psi[1,j] / (dx*dx)
                elif i == Nx:
                    w[i,j] = -2*psi[Nx-1,j] / (dx*dx)
    elif BC == 2:
        for j in range(0,Ny+1):
            for i in range(0,Nx+1):
                if j == 0:
                    w[i,j] = -2*(psi[i,1] - psi[i,0]) / (dy*dy)
                elif j == Ny:
                    w[i,j] = -2*(psi[i,Ny-1] - psi[i,Ny]) / (dy*dy) - 2*u[i,j]/dy
                elif i == 0:
                    w[i,j] = -2*(psi[1,j] - psi[0,j]) / (dx*dx)
                elif i == Nx:
                    w[i,j] = -2*(psi[Nx-1,j] - psi[Nx,j]) / (dx*dx)
        w[0,20:31] = 0
        w[Nx,10:21] = w[Nx-1,10:21]

    w_ref = w.copy()



    # STEP 5 & 6: Solve
    # ------------------------------------------------------

    for n in range(num_timesteps):
    
        w = np.zeros([Nx+1,Ny+1]) 

        # STEP 5: Solve Vorticity Transport Equation, we provide the upwind scheme implementation for you

        for i in range(1,Nx):
            for j in range(1,Ny):
                upwind_x = 0.0
                upwind_y = 0.0
                if i>1 and i<Nx-1 and j>1 and j< Ny-1:
                    u_local = (psi[i,j+1] - psi[i,j-1])/2.0/dy
                    v_local = - (psi[i+1,j] - psi[i-1,j])/2.0/dx
                
                    upwind_x = max(u_local,0)*(w_ref[i-2,j] - 3*w_ref[i-1, j] +3*w_ref[i,j] - w_ref[i+1,j])/(3*dx)+ min(u_local,0)*(-w_ref[i+2,j] + w_ref[i-1, j] -3*w_ref[i,j] + 3*w_ref[i+1,j])/(3*dx)
                    upwind_y= max(v_local,0)*(w_ref[i,j-2] - 3*w_ref[i,j-1] +3*w_ref[i,j] - w_ref[i,j+1])/(3*dy)+ min(v_local,0)*(-w_ref[i,j+2] + w_ref[i,j-1] -3*w_ref[i,j] + 3*w_ref[i,j+1])/(3*dy)
                
                w[i,j] = w_ref[i,j] + mu_x*(w_ref[i-1,j] - 2*w_ref[i,j] + w_ref[i+1,j]) + mu_y*(w_ref[i,j-1] - 2*w_ref[i,j] + w_ref[i,j+1]) - a*(psi[i,j+1] - psi[i,j-1])*(w_ref[i+1,j]-w_ref[i-1,j]) -q*dt*upwind_x + a*(psi[i+1,j] - psi[i-1,j])*(w_ref[i,j+1]-w_ref[i,j-1]) - q*dt*upwind_y

    
        # STEP 6: Solve Poisson Equation

        check = 1
        iter = 0
        while check > tol and iter < 10000:
            psi_old = psi.copy()
            for j in range(1,Ny):
                for i in range(1,Nx):
                    psi[i,j] = (dx*dx*dy*dy*w[i,j] + dy*dy*(psi[i-1,j]+psi_old[i+1,j]) + dx*dx*(psi[i,j-1]+psi_old[i,j+1]))/(2*(dx*dx+dy*dy))
            check = np.max(abs(psi-psi_old))
            iter = iter + 1
        
        if BC == 1:
            for j in range(0,Ny+1):
                for i in range(0,Nx+1):
                    if j == 0:
                        w[i,j] = -2*psi[i,1] / (dy*dy)
                    elif j == Ny:
                        w[i,j] = -2*psi[i,Ny-1]/(dy*dy) - 2*u[i,j]/dy
                    elif i == 0:
                        w[i,j] = -2*psi[1,j] / (dx*dx)
                    elif i == Nx:
                        w[i,j] = -2*psi[Nx-1,j] / (dx*dx)
        elif BC == 2:
            for j in range(0,Ny+1):
                for i in range(0,Nx+1):
                    if j == 0:
                        w[i,j] = -2*(psi[i,1] - psi[i,0]) / (dy*dy)
                    elif j == Ny:
                        w[i,j] = -2*(psi[i,Ny-1] - psi[i,Ny]) / (dy*dy) - 2*u[i,j]/dy
                    elif i == 0:
                        w[i,j] = -2*(psi[1,j] - psi[0,j]) / (dx*dx)
                    elif i == Nx:
                        w[i,j] = -2*(psi[Nx-1,j] - psi[Nx,j]) / (dx*dx)
            w[0,20:31] = 0
            w[Nx,10:21] = w[Nx-1,10:21]
        w_ref = w.copy()

        if n+1 == round(0.5/dt) or n+1 == round(1.5/dt) or n+1 == round(3.0/dt):
            for j in range(1,Ny):
                for i in range(1,Nx):
                    u[i,j] = (psi[i,j+1] - psi[i,j-1]) / (2 * dy)
                    v[i,j] = -(psi[i+1,j] - psi[i-1,j]) / (2 * dx)  
            u_t.append(u.copy())
            v_t.append(v.copy())
            w_t.append(w.copy())
            psi_t.append(psi.copy())





    return w_t, psi_t, u_t, v_t

