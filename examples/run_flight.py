import matplotlib.pyplot as plt
import numpy as np

from ascent.engine.blocks.controller import PitchProgram
from ascent.engine.quaternion import q_to_R
from ascent.engine.simulation import make_default_simulation

program = PitchProgram([0.0, 4.0, 12.0], [90.0, 90.0, 70.0], azimuth_deg=0.0)
sim = make_default_simulation(elevation_deg=90.0, noise=True, program=program, h=0.002)
hist = sim.run()

t, x = hist["t"], hist["x"]
Rs = [q_to_R(q) for q in x[:, 6:10]]
elevation = np.degrees(np.arcsin(np.clip([R[2, 0] for R in Rs], -1, 1)))
desired = np.array([np.interp(tt, program.times, program.elevations_deg) for tt in t])
speed = np.linalg.norm(x[:, 3:6], axis=1)

print(f"apogee {sim.apogee:.0f} m, flight time {t[-1]:.1f} s, "
      f"downrange {np.hypot(x[-1, 0], x[-1, 1]):.0f} m")

fig, ax = plt.subplots(3, 2, figsize=(11, 9), sharex=True)
ax[0, 0].plot(t, x[:, 2]);                      ax[0, 0].set_ylabel("altitude [m]")
ax[0, 1].plot(t, speed);                        ax[0, 1].set_ylabel("speed [m/s]")
ax[1, 0].plot(t, elevation, label="actual")
ax[1, 0].plot(t, desired, "--", label="program"); ax[1, 0].set_ylabel("elevation [deg]")
ax[1, 0].legend()
ax[1, 1].plot(t, np.degrees(hist["u"][:, 0]), label="pitch gimbal")
ax[1, 1].plot(t, np.degrees(hist["u"][:, 1]), label="yaw gimbal")
ax[1, 1].set_ylabel("gimbal [deg]");            ax[1, 1].legend()
ax[2, 0].plot(t, x[:, 13]);                     ax[2, 0].set_ylabel("mass [kg]")
ax[2, 1].plot(t, np.degrees(x[:, 11]), label="q (about y)")
ax[2, 1].plot(t, np.degrees(x[:, 12]), label="r (about z)")
ax[2, 1].set_ylabel("rate [deg/s]");            ax[2, 1].legend()
for a in ax[2]:
    a.set_xlabel("time [s]")
fig.tight_layout()
fig.savefig("flight_overview.png", dpi=120)

fig3 = plt.figure(figsize=(7, 6))
a3 = fig3.add_subplot(projection="3d")
a3.plot(x[:, 0], x[:, 1], x[:, 2])
for i in range(0, len(t), 40):                 # short line = rocket axis
    axis = Rs[i][:, 0] * 80.0
    a3.plot([x[i, 0], x[i, 0] + axis[0]], [x[i, 1], x[i, 1] + axis[1]],
            [x[i, 2], x[i, 2] + axis[2]], color="tab:red", lw=1)
a3.set_xlabel("east [m]"); a3.set_ylabel("north [m]"); a3.set_zlabel("up [m]")
fig3.savefig("flight_3d.png", dpi=120)
plt.show()