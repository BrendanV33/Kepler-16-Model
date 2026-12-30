#Kepler-16 Binary Star System Simulation with Planet
#Simulates Kepler-16A/B and Kepler-16b using Velocity-Verlet Integration
#Includes elliptical orbits, conservation laws, timestep convergence, and animation

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import csv
from matplotlib import animation

OUTPUT = Path(__file__).resolve().parent / "results" if "__file__" in globals() else Path.cwd() / "results"
OUTPUT.mkdir(parents=True, exist_ok=True)


#Step 1) Constants
G = 6.67430e-11          #Gravitational constant (m^3 kg^-1 s^-2)
AU = 1.495978707e11      #1 astronomical unit in meters
M_sun = 1.98847e30       #Mass of the Sun (kg)
M_jupiter = 1.89813e27   #Mass of Jupiter (kg)
day = 24 * 3600          #Number of seconds in one day


#Step 2) Masses of bodies
#Using published parameters for the Kepler-16 system
mA = 0.6897 * M_sun      #Kepler-16A (kg)
mB = 0.20255 * M_sun     #Kepler-16B (kg)
mb = 0.333 * M_jupiter   #Kepler-16b (kg)

masses = np.array([mA, mB, mb])
M_binary = mA + mB       #Total mass of the binary stars
M_total = np.sum(masses) #Total mass of all three bodies


#Step 3) Semi-major axes and orbital eccentricities
a_binary = 0.22431 * AU    #Binary relative orbit semi-major axis (m)
a_planetary = 0.7048 * AU  #Planet semi-major axis (m)

e_binary = 0.15944         #Eccentricity of the binary orbit
e_planet = 0.0069          #Eccentricity of the planet orbit

#Periapsis distances using r_peri = a(1-e)
r_binary_peri = a_binary * (1 - e_binary)
r_planet_peri = a_planetary * (1 - e_planet)


#Step 4) Observed orbital periods
P_planet_days = 228.776  #Observed period of Kepler-16b (days)
P_binary_days = 41.07922 #Observed period of the binary stars (days)

P_sec = P_planet_days * day
P_binary_sec = P_binary_days * day

#Kepler's third law prediction for comparison (planet treated as a test particle)
P_planet_kepler = 2 * np.pi * np.sqrt(
    a_planetary**3 / (G * M_binary)
)

P_binary_kepler = 2 * np.pi * np.sqrt(
    a_binary**3 / (G * M_binary)
)

print("Kepler-16 System Parameters")
print(f"Mass of Kepler-16A: {mA:.4e} kg")
print(f"Mass of Kepler-16B: {mB:.4e} kg")
print(f"Mass of Kepler-16b: {mb:.4e} kg")
print(f"Observed planet period: {P_planet_days:.3f} days")
print(f"Keplerian planet period: {P_planet_kepler/day:.3f} days")
print(f"Observed binary period: {P_binary_days:.3f} days")
print(f"Keplerian binary period: {P_binary_kepler/day:.3f} days")


#Helper function: Euclidean norm of a vector
#Used to calculate distances and magnitudes
def norm(vec):
    return np.sqrt(np.sum(vec**2))


#Step 5) Initial positions (3D vectors)
#System COM for the binary: r_COM = (mA*r1 + mB*r2)/(mA+mB)
#The binary stars begin at their relative periapsis
#The planet also begins at its approximate periapsis
#All three bodies initially orbit in the xy-plane

r1 = np.array([
    -mB/M_binary * r_binary_peri, 0.0, 0.0
])

r2 = np.array([
     mA/M_binary * r_binary_peri, 0.0, 0.0
])

#Planet starts 90 degrees ahead of the binary periapsis direction
#This is an assumed initial phase, not an observed orbital phase
planet_phase = np.pi / 2

r3 = np.array([
    r_planet_peri * np.cos(planet_phase),
    r_planet_peri * np.sin(planet_phase),
    0.0
])

positions = np.array([r1, r2, r3], dtype=float)


#Step 6) Initial orbital velocities
#For elliptical orbits, use the vis-viva equation
#v = sqrt(G*M*(2/r - 1/a))

#Relative velocity of binary stars at periapsis
v_binary_rel = np.sqrt(
    G * M_binary *
    (2/r_binary_peri - 1/a_binary)
)

#Velocities of stars about the binary barycenter
v1 = np.array([
    0.0,
    -mB/M_binary * v_binary_rel,
    0.0
])

v2 = np.array([
    0.0,
     mA/M_binary * v_binary_rel,
    0.0
])

#Planet velocity at periapsis
#Approximation: binary acts as a single central mass
v_peri = np.sqrt(
    G * M_binary *
    (2/r_planet_peri - 1/a_planetary)
)

#Tangential direction perpendicular to planet position
v_dir = np.array([
    -np.sin(planet_phase),
     np.cos(planet_phase),
     0.0
])

v3 = v_peri * v_dir

velocities = np.array([v1, v2, v3], dtype=float)

#Move the system into its total center-of-mass frame
#This prevents uniform COM drift in the simulation
COM_initial = np.sum(
    masses[:, None] * positions, axis=0
) / M_total

COM_velocity_initial = np.sum(
    masses[:, None] * velocities, axis=0
) / M_total

positions -= COM_initial
velocities -= COM_velocity_initial

#Save initial positions and velocities
#Important because the integrator updates its own working arrays
initial_positions = positions.copy()
initial_velocities = velocities.copy()

print("\nInitial Orbital Velocities (before total-COM translation)")
print(f"Velocity of Kepler-16A: {v1} m/s")
print(f"Velocity of Kepler-16B: {v2} m/s")
print(f"Velocity of Kepler-16b: {v3} m/s")
print(f"Initial planet speed: {norm(v3):.2f} m/s")


#Step 7) Acceleration function using Newton's law of gravitation
#a_i = sum_(j!=i) G*m_j*(r_j-r_i)/|r_j-r_i|^3

def accelerations(pos, masses):
    N = pos.shape[0]
    a = np.zeros_like(pos)
    for i in range(N):
        for j in range(i + 1, N):
            r_vec = pos[j] - pos[i]
            distance_squared = float(np.dot(r_vec, r_vec))
            if distance_squared == 0:
                raise ValueError("Two bodies occupy the same position.")
            factor = G / (distance_squared * np.sqrt(distance_squared))
            a[i] += masses[j] * factor * r_vec
            a[j] -= masses[i] * factor * r_vec
    return a


#Step 8) Velocity-Verlet Integrator
#Numerically integrates Newton's equations of motion
#Updates positions and velocities using half-step velocity updates
#Records the initial state at t=0 and the final state

def integrate_verlet(pos, vel, masses, dt, n_steps, record_every=1):

    #Copy arrays to avoid changing the original initial conditions
    pos = pos.copy()
    vel = vel.copy()

    pos_hist = [pos.copy()]
    vel_hist = [vel.copy()]
    times = [0.0]

    a = accelerations(pos, masses)  #Initial acceleration

    for step in range(1, n_steps + 1):

        vel += 0.5 * a * dt       #First half-step velocity update
        pos += vel * dt           #Full-step position update

        a_new = accelerations(pos, masses)  #New acceleration

        vel += 0.5 * a_new * dt   #Second half-step velocity update
        a = a_new                #Update acceleration

        #Record every chosen step, including the final step
        if step % record_every == 0 or step == n_steps:
            pos_hist.append(pos.copy())
            vel_hist.append(vel.copy())
            times.append(step * dt)

    return (
        np.array(times),
        np.array(pos_hist),
        np.array(vel_hist)
    )


#Step 9) Simulation parameters
#Simulate two full observed planetary orbital periods
#Use a timestep much smaller than both orbital periods

T_planet = P_sec
T_binary = P_binary_sec

T_simulation = 2 * T_planet

dt_requested = min(
    T_planet/5000.0,
    T_binary/250.0
)

#Adjust timestep so the total integration time is exact
n_steps = int(np.ceil(T_simulation/dt_requested))
dt = T_simulation/n_steps

#Record approximately 500 animation frames
record_every = max(1, n_steps//500)

print("\nSimulation Settings")
print(f"Timestep: {dt:.2f} seconds")
print(f"Total timesteps: {n_steps}")
print(f"Simulation duration: {T_simulation/day:.2f} days")

#Run the simulation
times, pos_hist, vel_hist = integrate_verlet(
    initial_positions,
    initial_velocities,
    masses,
    dt,
    n_steps,
    record_every
)


#Step 10) Conservation of total mechanical energy
#E = K + U
#K = sum(1/2 * m_i * v_i^2)
#U = -G * sum_(i<j) m_i*m_j/r_ij

def total_energy(pos, vel, masses):

    kinetic = 0.5 * np.sum(
        masses * np.sum(vel**2, axis=1)
    )

    potential = 0.0
    N = len(masses)

    for i in range(N):
        for j in range(i + 1, N):

            distance = norm(pos[j] - pos[i])

            potential -= (
                G * masses[i] * masses[j] / distance
            )

    return kinetic + potential


#Calculate energy at every recorded timestep
energies = np.array([
    total_energy(pos_hist[i], vel_hist[i], masses)
    for i in range(len(times))
])

E0 = total_energy(
    initial_positions,
    initial_velocities,
    masses
)

#Relative energy error
energy_error = (energies - E0)/abs(E0)

print("\nEnergy Conservation")
print(f"Initial energy: {E0:.6e} J")
print(f"Maximum relative energy error: {np.max(np.abs(energy_error)):.6e}")


#Step 11) Conservation of angular momentum
#L = sum(m_i * (r_i x v_i))
#Angular momentum should remain constant in an isolated system

def total_angular_momentum(pos, vel, masses):

    L = np.sum(
        masses[:, None] * np.cross(pos, vel),
        axis=0
    )

    return L


L0 = total_angular_momentum(
    initial_positions,
    initial_velocities,
    masses
)

L_hist = np.array([
    total_angular_momentum(
        pos_hist[i],
        vel_hist[i],
        masses
    )
    for i in range(len(times))
])

#Relative angular momentum error
L_error = (
    np.linalg.norm(L_hist - L0, axis=1)
    / np.linalg.norm(L0)
)

print("\nAngular Momentum Conservation")
print(f"Initial angular momentum magnitude: {norm(L0):.6e}")
print(f"Maximum relative angular momentum error: {np.max(L_error):.6e}")


#Step 12) Conservation of linear momentum
#P = sum(m_i*v_i)
#An isolated system should conserve total linear momentum

P0 = np.sum(
    initial_velocities * masses[:, None],
    axis=0
)

P_hist = np.sum(
    vel_hist * masses[None, :, None],
    axis=1
)

#Measure change in momentum, normalized by a characteristic scale
P_scale = np.sum(
    masses * np.linalg.norm(initial_velocities, axis=1)
)

P_error = np.linalg.norm(
    P_hist - P0, axis=1
) / P_scale

print("\nLinear Momentum Conservation")
print(f"Maximum normalized momentum change: {np.max(P_error):.6e}")


#Step 13) Trajectory plots
#Plot the orbital paths of Kepler-16A, Kepler-16B, and Kepler-16b

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

#XY-plane trajectories in astronomical units
ax1.plot(
    pos_hist[:, 0, 0]/AU,
    pos_hist[:, 0, 1]/AU,
    label="Kepler-16A",
    color="orange"
)

ax1.plot(
    pos_hist[:, 1, 0]/AU,
    pos_hist[:, 1, 1]/AU,
    label="Kepler-16B",
    color="red"
)

ax1.plot(
    pos_hist[:, 2, 0]/AU,
    pos_hist[:, 2, 1]/AU,
    label="Kepler-16b",
    color="gold"
)

ax1.set_xlabel("x (AU)")
ax1.set_ylabel("y (AU)")
ax1.set_aspect("equal", "box")
ax1.set_title("Orbital trajectories (xy-projection)")
ax1.legend(loc="best")
ax1.grid(True, alpha=0.3)


#Step 14) Angular velocity of the planet relative to stellar COM
#omega = (r x v)_z / |r|^2
#Subtract COM position AND velocity for correct relative motion

#Center of mass of the two stars at each frame
COM_pos = (
    mA * pos_hist[:, 0, :]
    + mB * pos_hist[:, 1, :]
) / M_binary

COM_vel = (
    mA * vel_hist[:, 0, :]
    + mB * vel_hist[:, 1, :]
) / M_binary

#Relative planet position and velocity
r_vec = pos_hist[:, 2, :] - COM_pos
v_vec = vel_hist[:, 2, :] - COM_vel

#Angular velocity about the stellar COM
omega = (
    np.cross(r_vec, v_vec)[:, 2]
    / np.sum(r_vec**2, axis=1)
)

ax2.plot(
    times/day,
    omega,
    color="purple",
    label="Planet angular velocity"
)

ax2.set_xlabel("Time (days)")
ax2.set_ylabel("Angular velocity (rad/s)")
ax2.set_title("Kepler-16b angular velocity around stellar COM")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(OUTPUT / "01_trajectories_and_angular_velocity.png",dpi=180,bbox_inches="tight")
plt.show()


#Step 15) Conservation law plots
#Check whether the integrator conserves energy and angular momentum
#These errors should stay small for a sufficiently accurate timestep

fig3, (ax3, ax4) = plt.subplots(1, 2, figsize=(13, 5))

ax3.plot(
    times/day,
    energy_error,
    color="blue"
)

ax3.set_xlabel("Time (days)")
ax3.set_ylabel("Relative energy error")
ax3.set_title("Conservation of Total Mechanical Energy")
ax3.grid(True, alpha=0.3)

ax4.plot(
    times/day,
    L_error,
    color="green"
)

ax4.set_xlabel("Time (days)")
ax4.set_ylabel("Relative angular momentum error")
ax4.set_title("Conservation of Angular Momentum")
ax4.grid(True, alpha=0.3)

plt.tight_layout()
fig3.savefig(OUTPUT / "02_energy_and_angular_momentum.png",dpi=180,bbox_inches="tight")
plt.show()


#Step 16) Measure the simulated planetary orbital period
#Calculate the planet's orbital angle around the stellar barycenter
#Unwrap the angle to count complete revolutions

theta = np.unwrap(
    np.arctan2(
        r_vec[:, 1],
        r_vec[:, 0]
    )
)

#Number of revolutions completed
revolutions = (theta - theta[0])/(2*np.pi)

#Find when the planet completes its first revolution
#Linear interpolation between recorded time points
if revolutions[-1] >= 1.0 and np.all(np.diff(revolutions) > 0):

    P_simulated_sec = np.interp(
        1.0,
        revolutions,
        times
    )

    P_simulated_days = P_simulated_sec/day

    #Percent difference from the observed orbital period
    period_difference = (
        abs(P_simulated_days - P_planet_days)
        / P_planet_days * 100
    )

    print("\nPlanetary Orbital Period Comparison")
    print(f"Observed period: {P_planet_days:.4f} days")
    print(f"Simulated azimuthal period: {P_simulated_days:.4f} days")
    print(f"Percent difference: {period_difference:.4f}%")

else:
    print("\nA full monotonic azimuthal revolution could not be measured.")


#Step 17) Timestep convergence experiment
#Repeat the same simulation using smaller timesteps
#Velocity-Verlet is a second-order numerical integration method
#Its trajectory error should decrease approximately as dt^2
#Compare final planet positions at the same physical time

dt_values = [1200.0, 600.0, 300.0, 150.0]

energy_errors = []
final_positions = []
actual_dt_values = []

for dt_test in dt_values:

    n_test = int(np.ceil(T_simulation/dt_test))
    dt_actual = T_simulation/n_test

    #Store approximately 300 points to evaluate energy error
    record_test = max(1, n_test//300)

    t_test, p_test, v_test = integrate_verlet(
        initial_positions,
        initial_velocities,
        masses,
        dt_actual,
        n_test,
        record_every=record_test
    )

    #Calculate energy error for this timestep
    E_test = np.array([
        total_energy(p_test[i], v_test[i], masses)
        for i in range(len(t_test))
    ])

    E_error_test = np.max(
        np.abs((E_test - E0)/E0)
    )

    energy_errors.append(E_error_test)

    #Store final planet position for convergence comparison
    final_positions.append(p_test[-1, 2, :].copy())
    actual_dt_values.append(dt_actual)

energy_errors = np.array(energy_errors)
final_positions = np.array(final_positions)
actual_dt_values = np.array(actual_dt_values)

#Use the finest timestep as the numerical reference
#This measures differences from the finest solution, not exact error
reference_position = final_positions[-1]

position_errors = np.array([
    norm(final_positions[i] - reference_position)/AU
    for i in range(len(dt_values) - 1)
])

print("\nTimestep Convergence Results")
print("Timestep (s) | Max Energy Error | Final Position Difference (AU)")

for i in range(len(dt_values)):
    if i < len(dt_values) - 1:
        position_text = f"{position_errors[i]:.6e}"
    else:
        position_text = "Reference"

    print(
        f"{actual_dt_values[i]:12.2f} | "
        f"{energy_errors[i]:16.6e} | "
        f"{position_text}"
    )


#Step 18) Plot timestep convergence
#Energy error and trajectory disagreement should decrease as dt decreases

fig4, (ax5, ax6) = plt.subplots(1, 2, figsize=(13, 5))

ax5.loglog(
    actual_dt_values,
    energy_errors,
    "o-",
    color="blue",
    label="Maximum energy error"
)

ax5.set_xlabel("Timestep (seconds)")
ax5.set_ylabel("Maximum relative energy error")
ax5.set_title("Timestep Convergence: Energy")
ax5.grid(True, which="both", alpha=0.3)
ax5.legend()

ax6.loglog(
    actual_dt_values[:-1],
    position_errors,
    "o-",
    color="red",
    label="Position difference"
)

ax6.set_xlabel("Timestep (seconds)")
ax6.set_ylabel("Final planet position difference (AU)")
ax6.set_title("Timestep Convergence: Position")
ax6.grid(True, which="both", alpha=0.3)
ax6.legend()

plt.tight_layout()
fig4.savefig(OUTPUT / "03_timestep_convergence.png",dpi=180,bbox_inches="tight")
plt.show()

#Estimate self-convergence order using differences between successive runs.
#Unlike comparison with the finest available run, this has no finite-reference bias.
successive_differences = np.linalg.norm(np.diff(final_positions, axis=0), axis=1) / AU
orders = np.log(successive_differences[:-1]/successive_differences[1:])/np.log(2.0)
print("\nSuccessive-halving position convergence orders:", ", ".join(f"{p:.3f}" for p in orders))
print("Expected order for Velocity-Verlet: approximately 2")
print("Energy convergence orders:", ", ".join(f"{p:.3f}" for p in np.log(energy_errors[:-1]/energy_errors[1:])/np.log(actual_dt_values[:-1]/actual_dt_values[1:])))

#Additional diagnostics and export.
com_hist = np.sum(pos_hist * masses[None,:,None], axis=1)/M_total
com_drift = np.linalg.norm(com_hist-com_hist[0], axis=1)
print(f"Maximum system COM drift: {np.max(com_drift):.6e} m")
fig5, (ax7,ax8) = plt.subplots(1,2,figsize=(13,5))
ax7.plot(times/day,P_error,color="teal")
ax7.set(xlabel="Time (days)",ylabel="Normalized momentum change",title="Linear momentum conservation")
ax8.plot(times/day,com_drift,color="navy")
ax8.set(xlabel="Time (days)",ylabel="COM displacement (m)",title="System center-of-mass drift")
for ax_ in (ax7,ax8):
    ax_.grid(True,alpha=0.3)
fig5.tight_layout()
fig5.savefig(OUTPUT/"04_momentum_and_com.png",dpi=180,bbox_inches="tight")
plt.show()

#Retain all recorded numerical output with SI units and a flat CSV for inspection.
np.savez_compressed(OUTPUT/"simulation_data.npz",times_s=times,positions_m=pos_hist,velocities_m_s=vel_hist,
    masses_kg=masses,angular_velocity_rad_s=omega,total_energy_J=energies,
    angular_momentum_kg_m2_s=L_hist,linear_momentum_kg_m_s=P_hist,total_com_m=com_hist,
    stellar_com_m=COM_pos,relative_energy_error=energy_error,relative_angular_momentum_error=L_error,
    normalized_momentum_change=P_error)
labels=["time_days"]
for body in ("A","B","b"):
    labels.extend([f"{body}_{axis}_AU" for axis in "xyz"])
for body in ("A","B","b"):
    labels.extend([f"{body}_v{axis}_m_s" for axis in "xyz"])
labels.extend(["planet_omega_rad_s","relative_energy_error","relative_angular_momentum_error","normalized_momentum_change","com_drift_m"])
data=np.column_stack((times/day,pos_hist.reshape(-1,9)/AU,vel_hist.reshape(-1,9),
    omega,energy_error,L_error,P_error,com_drift))
np.savetxt(OUTPUT/"trajectory_data.csv",data,delimiter=",",header=",".join(labels),comments="")
with open(OUTPUT/"timestep_convergence.csv","w",newline="") as f:
    writer=csv.writer(f)
    writer.writerow(["timestep_s","max_sampled_relative_energy_error","final_planet_position_difference_from_finest_AU"])
    for i, step_dt in enumerate(actual_dt_values):
        writer.writerow([step_dt,energy_errors[i],position_errors[i] if i<len(position_errors) else "reference"])

assert np.all(np.isfinite(pos_hist)) and np.all(np.isfinite(vel_hist))
assert np.isclose(times[-1],T_simulation)
assert np.max(np.abs(energy_error)) < 1e-3
assert np.max(L_error) < 1e-10 and np.max(P_error) < 1e-10
assert np.all((orders > 1.8) & (orders < 2.2))
print("Numerical diagnostic checks passed.")

#Step 19) Animation of the Kepler-16 system
#Display the motion of both stars, the planet, and the system COM

fig2, ax = plt.subplots(figsize=(6, 6))
ax.set_aspect("equal")

allx = pos_hist[:, :, 0].ravel()/AU
ally = pos_hist[:, :, 1].ravel()/AU

pad = 0.1

ax.set_xlim(allx.min()-pad, allx.max()+pad)
ax.set_ylim(ally.min()-pad, ally.max()+pad)

ax.set_xlabel("x (AU)")
ax.set_ylabel("y (AU)")
ax.set_title("Kepler-16 System Animation (xy-projection)")
ax.grid(True, alpha=0.2)


#Initialize plot objects for stars, planet, and COM
starA_plot, = ax.plot(
    [], [], "*", markersize=10, color="orange",
    label="Kepler-16A"
)

starB_plot, = ax.plot(
    [], [], "*", markersize=8, color="red",
    label="Kepler-16B"
)

planet_plot, = ax.plot(
    [], [], "o", markersize=5, color="gold",
    label="Kepler-16b"
)

com_plot, = ax.plot(
    [], [], "x", markersize=6, color="black",
    label="System COM"
)

ax.legend(loc="upper right")


#Initialize trails for stars and planet
trailA, = ax.plot(
    [], [], "-", linewidth=1,
    alpha=0.6, color="orange"
)

trailB, = ax.plot(
    [], [], "-", linewidth=1,
    alpha=0.6, color="red"
)

trailP, = ax.plot(
    [], [], "-", linewidth=0.8,
    alpha=0.5, color="gold"
)


#X and Y positions for all bodies in astronomical units
x = pos_hist[:, :, 0]/AU
y = pos_hist[:, :, 1]/AU

n_frames = x.shape[0]
trail_length = max(1, n_frames//40)


#Initialization function for animation (empty data)
def init():

    starA_plot.set_data([], [])
    starB_plot.set_data([], [])
    planet_plot.set_data([], [])
    com_plot.set_data([], [])

    trailA.set_data([], [])
    trailB.set_data([], [])
    trailP.set_data([], [])

    return (
        starA_plot, starB_plot, planet_plot,
        com_plot, trailA, trailB, trailP
    )


#Update function for each animation frame
def update(frame):

    xa, xb, xp = x[frame, 0], x[frame, 1], x[frame, 2]
    ya, yb, yp = y[frame, 0], y[frame, 1], y[frame, 2]

    #Update body positions
    starA_plot.set_data([xa], [ya])
    starB_plot.set_data([xb], [yb])
    planet_plot.set_data([xp], [yp])

    #Calculate total system COM for each frame
    r_com_frame = (
        mA * np.array([xa, ya])
        + mB * np.array([xb, yb])
        + mb * np.array([xp, yp])
    ) / M_total

    com_plot.set_data(
        [r_com_frame[0]],
        [r_com_frame[1]]
    )

    #Update trails for the stars and planet
    start = max(0, frame-trail_length)

    trailA.set_data(
        x[start:frame+1, 0],
        y[start:frame+1, 0]
    )

    trailB.set_data(
        x[start:frame+1, 1],
        y[start:frame+1, 1]
    )

    trailP.set_data(
        x[start:frame+1, 2],
        y[start:frame+1, 2]
    )

    return (
        starA_plot, starB_plot, planet_plot,
        com_plot, trailA, trailB, trailP
    )


#Create the animation
anim = animation.FuncAnimation(
    fig2,
    update,
    frames=n_frames,
    init_func=init,
    blit=True,
    interval=30
)

#Export an MP4 using FFmpeg; fall back to GIF if FFmpeg is not installed.
if animation.writers.is_available("ffmpeg"):
    anim.save(OUTPUT/"05_orbital_animation.mp4", writer=animation.FFMpegWriter(fps=30),dpi=120)
else:
    anim.save(OUTPUT/"05_orbital_animation.gif", writer=animation.PillowWriter(fps=25),dpi=90)
plt.close(fig2)
print(f"Results saved in {OUTPUT}")
