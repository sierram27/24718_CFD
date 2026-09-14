# ------------------ #
# HOMEWORK 1 - 24718 #
# ---- sierram ----- #
# ------------------ #

# ------------- #
# Load packages #
# ------------- #

import matplotlib.pyplot as plt
import polars as pl
import numpy as np
from matplotlib.patches import Rectangle

#####################
##### PROBLEM 2 #####
#####################

# ---------------- #
# Define variables #
# ---------------- #

x = 2.5						# value to estimate function at
dist_btwn_h = 0.0001				# distance between different step lengths
num_steps = int(1 / dist_btwn_h)		# get number of steps for array setup
h_range_start = 0.00010

step_size = np.empty([num_steps])		# setup array for different step lengths
for i in range(0,num_steps) :
	step_size[i] = h_range_start + dist_btwn_h * i

first_method = np.empty([num_steps])		# applying first derivative twice
first_method_error = np.empty([num_steps])	# error for applying the first derivative twice
second_method = np.empty([num_steps])		# using taylor series straight to second derivative
second_method_error = np.empty([num_steps])	# error for straight to second derivative

# ---------------------------------------------------------------------------------------- #
# Second derivative using two applications of first derivative central difference estimate #
# ---------------------------------------------------------------------------------------- #

for i in range(0,num_steps) :
	# Compute estimate
	x_two_ahead = x + 2*step_size[i]
	u_two_ahead = np.sin(6*x_two_ahead)
	x_two_behind = x - 2*step_size[i]
	u_two_behind = np.sin(6*x_two_behind)
	u_current = np.sin(6*x)
	first_method[i] = (u_two_ahead - 2*u_current + u_two_behind) / (4 * step_size[i] * step_size[i])
	
	#Compute error
	first_method_error[i] = abs(first_method[i] + 36*np.sin(6*x))	

# ----------------------------------------------------------------------------------------------- #
# Second derivative using direct application of the second derivative central difference estimate #
# ----------------------------------------------------------------------------------------------- #

for i in range(0,num_steps) :
	# Compute estimate
	x_one_ahead = x + step_size[i]
	u_one_ahead = np.sin(6*x_one_ahead)
	x_one_behind = x - step_size[i]
	u_one_behind = np.sin(6*x_one_behind)
	u_current = np.sin(6*x)
	second_method[i] = (u_one_ahead - 2*u_current + u_one_behind) / (step_size[i] *step_size[i])
	
	# Compute error
	second_method_error[i] = abs(second_method[i] + 36*np.sin(6*x))

# ----------- # 
# Plot errors #
# ----------- #

fig = plt.figure()
ax = fig.add_subplot(111)
for i in enumerate(first_method) :
	ax.plot(
		step_size[:],
		first_method_error[:],
		c='r')
	ax.plot(
		step_size[:],
		second_method_error[:],
		c='b')
ax.set_xscale('log')
plt.xlabel("Step Size")
ax.set_yscale('log')
plt.ylabel("Error")
plt.title("Error vs. Step Size")
plt.legend(["Equation 13", "Equation 14"], loc="upper left")
plt.show()

#####################
##### PROBLEM 5 #####
#####################

# ---------------- #
# Define Variables #
# ---------------- #

h = 0.01		# m; problem prescribed distance between plates
v = 0.001		# Pa*s; problem prescribed viscosity (of water)
dp_dx = -0.1		# Pa; problem prescribed external pressure gradient
num_steps = 100

# problem a
beta = dp_dx * 1/(2*v)

velocity_a = np.empty([num_steps])
height_a = np.empty([num_steps])
for i in range(0,num_steps):
	height_a[i] = i * 0.0001 + 0.0001
	velocity_a[i] = height_a[i] * height_a[i] * beta - h * beta * height_a[i]

fig, ax = plt.subplots(figsize=(4.2,2))
ax.add_patch(Rectangle((0,0), 1, 1, fc="#eaf2fb", ec="none"))
for xs, ys in [([1,0], [1,1]), ([0,1], [0,0])]:
	ax.plot(xs, ys, color="0.15", lw=2)
plt.plot(velocity_a, height_a)
plt.xlabel("u (m/s)")
plt.xlim(0,max(velocity_a))
plt.ylabel("y (m)")
plt.ylim(0,h)
plt.title("Velocity Profile")
plt.show()

#problem b
domain_upper_lim = 4 * np.pi
num_steps_b = 1000
domain_step = domain_upper_lim / num_steps_b

x = np.empty([num_steps_b])
y = np.empty([num_steps_b])
u = np.empty([num_steps_b,num_steps_b])
v = np.empty([num_steps_b,num_steps_b])
u_tot = np.empty([num_steps_b,num_steps_b])
u_1 = np.empty([num_steps_b,num_steps_b])	#unit vector
v_1 = np.empty([num_steps_b,num_steps_b])	#unit vector

for i in range(0,num_steps_b):
	x[i] = i * domain_step
	for j in range(0,num_steps_b):
		y[j] = j * domain_step

		u[i,j] = y[j] * np.cos(x[i])
		v[i,j] = y[j] * np.sin(y[j])
		u_sq = u[i,j] * u[i,j]
		v_sq = v[i,j] * v[i,j]
		tot_sq = u_sq + v_sq
		u_tot[i,j] = np.sqrt(tot_sq)

		u_1[i,j] = u[i,j] / (u_tot[i,j] + 1e-12)
		v_1[i,j] = v[i,j] / (u_tot[i,j] + 1e-12)

fig, ax = plt.subplots(figsize=(5.0,4.2))
levels = np.linspace(u_tot.min(), u_tot.max(), 30)
cf = ax.contourf(x, y, u_tot, levels=levels, cmap="viridis")
ax.contour(x, y, u_tot, levels=levels[::3], colors="k", linewidths=0.4, alpha=0.6)
cb = fig.colorbar(cf, ax=ax, shrink=0.92)
cb.set_label(r"$u$ [m/s]")
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_title("Horizontal Velocity $u$")
ax.set_aspect("equal")
fig.tight_layout()
plt.show()

s = 50
fig, ax = plt.subplots(figsize=(5.0,5.0), constrained_layout=True)
arrows = ax.quiver(x[::s], y[::s], u_1[::s,::s], v_1[::s,::s], u_tot[::s,::s],
			cmap = "viridis", clim=(0,domain_upper_lim),
			scale=25, width=0.004, pivot="mid")
fig.colorbar(arrows, ax=ax, shrink=0.9, extend="max").set_label(r"$|\mathbf{u}|$ [m/s]")
ax.set_xlabel("$x$ [m]")
ax.set_ylabel("$y$ [m]")
ax.set_title("Velocity unit vectors, magnitude shown in color")
ax.set_aspect("equal")
plt.show()

max = u_tot.max()
fig, ax = plt.subplots(figsize=(5.0,5.0), constrained_layout=True)
line_width = 0.4 + 2.2 * np.clip(u_tot, 0, max) / max
stream = ax.streamplot(x, y, u, v, density=1.2, color=u_tot, 
			cmap="viridis", linewidth=line_width, arrowsize=1.0, norm=plt.Normalize(0,max))
fig.colorbar(stream.lines, ax=ax, shrink = 0.9, extend="max").set_label(r"$|\mathbf{u}|$ [m/s]")
ax.set_xlabel("$x$ [m]")
ax.set_ylabel("$y$ [m]")
ax.set_title("Streamlines")
ax.set_aspect("equal")
plt.show()













