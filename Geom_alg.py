import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Slider, Button
import clifford as cf
from scipy.spatial.transform import Rotation as R_sci

layout, blades = cf.Cl(3)
e1, e2, e3 = blades['e1'], blades['e2'], blades['e3']

target_pos = np.array([10.0, 20.0, 30.0])
current_pos = np.array([0.0, 0.0, 0.0])
dt = 0.1
steps = 200
cur_speed = 0.0
max_speed = 4.0
accel = 0.6
current_rotor = 1.0 + 0 * blades['e12']
prev_rotor_koef = 0.95

pos_all, rpy_all, speed_all, time_all = [], [], [], []

temp_pos = current_pos.copy()
temp_speed = cur_speed
temp_rotor = current_rotor

for i in range(steps):
    direction = target_pos - temp_pos
    dist = np.linalg.norm(direction)

    # if dist > 0.05:
    dir_unit_ga = (direction[0] * e1 + direction[1] * e2 + direction[2] * e3).normal()
    target_rotor = (1 + dir_unit_ga * e3).normal()
    temp_rotor = (prev_rotor_koef * temp_rotor + (1-prev_rotor_koef) * target_rotor).normal()

    # slowdown
    stop_dist = (temp_speed ** 2) / (2 * accel)
    if dist < stop_dist:
        temp_speed = max(temp_speed - accel * dt, 0.0)
    elif temp_speed < max_speed:
        temp_speed = min(temp_speed + accel * dt, max_speed)

    thrust_dir = temp_rotor * e3 * ~temp_rotor
    move_vec = np.array([thrust_dir.value[1], thrust_dir.value[2], thrust_dir.value[3]])
    temp_pos += move_vec * temp_speed * dt
    # else:
    #     temp_speed = max(temp_speed - accel * dt, 0.0)

    pos_all.append(temp_pos.copy())
    coeffs = temp_rotor.value
    euler = R_sci.from_quat([-coeffs[6], coeffs[5], -coeffs[4], coeffs[0]]).as_euler('xyz', degrees=True)
    rpy_all.append(euler)
    speed_all.append(temp_speed)
    time_all.append(i * dt)

pos_all = np.array(pos_all)
rpy_all = np.array(rpy_all)

# Interface
plt.style.use('dark_background')
fig = plt.figure(figsize=(15, 10))
gs = gridspec.GridSpec(3, 2, width_ratios=[1.2, 1], bottom=0.15)

ax_3d = fig.add_subplot(gs[:, 0], projection='3d')
ax_rpy = fig.add_subplot(gs[0, 1])
ax_xyz = fig.add_subplot(gs[1, 1])
ax_spd = fig.add_subplot(gs[2, 1])

line_traj, = ax_3d.plot([], [], [], color='cyan', alpha=0.5)
line_arm1, = ax_3d.plot([], [], [], color='white', linewidth=3)
line_arm2, = ax_3d.plot([], [], [], color='white', linewidth=3)
ax_3d.scatter(*target_pos, color='red', s=100)


line_roll, = ax_rpy.plot([], [], 'r', label='Roll (Крен)')
line_pitch, = ax_rpy.plot([], [], 'g', label='Pitch (Тангаж)')
line_yaw, = ax_rpy.plot([], [], 'b', label='Yaw (Рыскание)')
ax_rpy.legend(loc='upper right', fontsize='x-small')

line_x, = ax_xyz.plot([], [], 'c', label='X')
line_y, = ax_xyz.plot([], [], 'm', label='Y')
line_z, = ax_xyz.plot([], [], 'y', label='Z')
ax_xyz.legend(loc='upper right', fontsize='x-small')

line_spd, = ax_spd.plot([], [], 'w', label='V (м/с)')
ax_spd.legend(loc='upper right', fontsize='x-small')


ax_3d.set_xlim(-5, 15)
ax_3d.set_ylim(-5, 25)
ax_3d.set_zlim(-5, 35)
ax_rpy.set_ylim(-50, 50)
ax_xyz.set_ylim(-5, 40)
ax_spd.set_ylim(0, 5)

for ax in [ax_rpy, ax_xyz, ax_spd]:
    ax.set_xlim(0, steps * dt)
    ax.grid(True, alpha=0.2)


ax_slider = plt.axes([0.15, 0.05, 0.5, 0.03])
slider = Slider(ax_slider, 'Кадр', 0, steps - 1, valinit=0, valfmt='%d')
ax_pause = plt.axes([0.7, 0.04, 0.1, 0.05])
btn_pause = Button(ax_pause, 'Пауза/Пуск')

is_paused = False


def update_plot(idx):
    idx = int(idx)
    line_traj.set_data(pos_all[:idx, 0], pos_all[:idx, 1])
    line_traj.set_3d_properties(pos_all[:idx, 2])

    curr_r = R_sci.from_euler('xyz', rpy_all[idx], degrees=True)

    arms_l = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
    arms_g = curr_r.apply(arms_l) + pos_all[idx]

    line_arm1.set_data(arms_g[0:2, 0], arms_g[0:2, 1])
    line_arm1.set_3d_properties(arms_g[0:2, 2])
    line_arm2.set_data(arms_g[2:4, 0], arms_g[2:4, 1])
    line_arm2.set_3d_properties(arms_g[2:4, 2])

    line_roll.set_data(time_all[:idx], rpy_all[:idx, 0])
    line_pitch.set_data(time_all[:idx], rpy_all[:idx, 1])
    line_yaw.set_data(time_all[:idx], rpy_all[:idx, 2])

    line_x.set_data(time_all[:idx], pos_all[:idx, 0])
    line_y.set_data(time_all[:idx], pos_all[:idx, 1])
    line_z.set_data(time_all[:idx], pos_all[:idx, 2])

    line_spd.set_data(time_all[:idx], speed_all[:idx])
    fig.canvas.draw_idle()


def animate(frame):
    if not is_paused:
        slider.set_val(frame)
    return line_traj, line_arm1, line_arm2, line_roll, line_pitch, line_yaw, line_x, line_y, line_z, line_spd


slider.on_changed(update_plot)
btn_pause.on_clicked(lambda x: exec("global is_paused; is_paused = not is_paused"))

ani = FuncAnimation(fig, animate, frames=steps, interval=50, blit=False, repeat=True)

plt.subplots_adjust(left=0.05, bottom=0.15, right=0.95, top=0.9, wspace=0.1, hspace=0.5)
plt.show()
