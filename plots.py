import matplotlib.pyplot as plt
import numpy as np

# You may add additional functions for plotting as you see fit


def VelocityField(x,y,u,v,title,filename=None):

    xx, yy = np.meshgrid(x,y)
    
    plt.streamplot(xx,yy,u, v, color=np.sqrt(u*u + v*v),density=1.5,linewidth=1.5, cmap=plt.cm.viridis)
    plt.colorbar(label = 'velocity [m/s]')
    plt.xlabel('x [m]',fontsize = 14 )
    plt.ylabel('y [m]',fontsize = 14 )
    plt.title(title, fontsize = 14)
    plt.tick_params(labelsize=12)
    plt.ylim([0,0.4])
    plt.xlim([0,0.4])
    if filename is not None:
        plt.savefig(filename, dpi=200)
    plt.show()

def VelocityVectors(x,y,u,v,title,filename=None):

    xx, yy = np.meshgrid(x,y)
    
    xx_s = xx[::2, ::2]
    yy_s = yy[::2, ::2]
    u_s  = u[::2, ::2]
    v_s  = v[::2, ::2]
    
    plt.quiver(xx_s, yy_s, u_s, v_s, np.sqrt(u_s*u_s + v_s*v_s),cmap=plt.cm.viridis)
    plt.colorbar(label = 'velocity [m/s]')
    plt.xlabel('x [m]',fontsize = 14 )
    plt.ylabel('y [m]',fontsize = 14 )
    plt.title(title, fontsize = 14)
    plt.tick_params(labelsize=12)
    plt.ylim([0,0.4])
    plt.xlim([0,0.4])
    plt.gca().set_aspect('equal')
    if filename is not None:
        plt.savefig(filename, dpi=200)
    plt.show()

def VorticityContours(x,y,w,title,filename=None):

    xx, yy = np.meshgrid(x,y)
    
    levels = np.linspace(-50,50,41)
    plt.contourf(xx, yy, w, levels=levels, cmap=plt.cm.RdBu_r, extend='both')
    plt.colorbar(label = 'vorticity [1/s]')
    plt.xlabel('x [m]',fontsize = 14 )
    plt.ylabel('y [m]',fontsize = 14 )
    plt.title(title, fontsize = 14)
    plt.tick_params(labelsize=12)
    plt.ylim([0,0.4])
    plt.xlim([0,0.4])
    plt.gca().set_aspect('equal')
    if filename is not None:
        plt.savefig(filename, dpi=200)
    plt.show()