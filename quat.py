import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Slider, Button
from scipy.spatial.transform import Rotation as R, Slerp

target_pos = np.array([10.0, 20.0, 30.0])
current_pos = np.array([0.0, 0.0, 0.0])
dt = 0.1
steps = 200
cur_speed = 0.0
max_speed = 4.0
accel = 0.6
current_quat = R.from_quat([0, 0, 0, 1])

pos_all, rpy_all, speed_all, time_all = [], [], [], []

temp_pos = current_pos.copy()
temp_speed = cur_speed
temp_quat = current_quat

for i in range(steps):
    direction = target_pos - temp_pos
    dist = np.linalg.norm(direction)

    # if dist > 0.05:
    dir_unit = direction / dist
    rot_axis = np.cross([0, 0, 1], dir_unit)
    axis_n = np.linalg.norm(rot_axis)
    if axis_n > 1e-6:
        angle = np.arccos(np.clip(np.dot([0, 0, 1], dir_unit), -1.0, 1.0))
        target_quat = R.from_rotvec((rot_axis / axis_n) * angle)
    else:
        target_quat = temp_quat

    slerp = Slerp([0, 1], R.from_quat([temp_quat.as_quat(), target_quat.as_quat()]))
    temp_quat = slerp(0.1)

    # slowdown
    stop_dist = (temp_speed ** 2) / (2 * accel)
    if dist < stop_dist:
        temp_speed = max(temp_speed - accel * dt, 0.1)
    elif temp_speed < max_speed:
        temp_speed = min(temp_speed + accel * dt, max_speed)

    move_dir = temp_quat.apply([0, 0, 1])
    temp_pos += move_dir * temp_speed * dt
    # else:
    #     temp_speed = max(temp_speed - accel * dt, 0.0)

    pos_all.append(temp_pos.copy())
    rpy_all.append(temp_quat.as_euler('xyz', degrees=True))
    speed_all.append(temp_speed)
    time_all.append(i * dt)

pos_all = np.array(pos_all)
rpy_all = np.array(rpy_all)

# Interface
plt.style.use('dark_background')
fig = plt.figure(figsize=(15, 10))
gs = gridspec.GridSpec(3, 2, width_ratios=[1.2, 1], bottom=0.15)

ax_3d = fig.add_subplot(gs[:, 0], projection='3d')
ax_3d.set_xlim(-5, 15)
ax_3d.set_ylim(-5, 25)
ax_3d.set_zlim(-5, 35)
ax_rpy = fig.add_subplot(gs[0, 1])
ax_xyz = fig.add_subplot(gs[1, 1])
ax_spd = fig.add_subplot(gs[2, 1])


line_traj, = ax_3d.plot([], [], [], color='cyan', alpha=0.5)
line_arm1, = ax_3d.plot([], [], [], color='white', linewidth=3)
line_arm2, = ax_3d.plot([], [], [], color='white', linewidth=3)
ax_3d.scatter(*target_pos, color='red', s=100)

lines_rpy = [ax_rpy.plot([], [], c, label=l)[0] for c, l in zip(['r', 'g', 'b'], ['Roll', 'Pitch', 'Yaw'])]
lines_xyz = [ax_xyz.plot([], [], c, label=l)[0] for c, l in zip(['c', 'm', 'y'], ['X', 'Y', 'Z'])]
line_spd, = ax_spd.plot([], [], 'w', label='V (м/с)')

for ax in [ax_rpy, ax_xyz, ax_spd]:
    ax.legend(loc='upper right', fontsize='x-small')
    ax.grid(True, alpha=0.2)
    ax.set_xlim(0, steps * dt)

ax_rpy.set_ylim(-180, 180)
ax_xyz.set_ylim(-5, 40)
ax_spd.set_ylim(0, 5)


ax_slider = plt.axes([0.15, 0.05, 0.5, 0.03])
slider = Slider(ax_slider, 'Кадр', 0, steps - 1, valinit=0, valfmt='%d')
ax_pause = plt.axes([0.7, 0.04, 0.1, 0.05])
btn_pause = Button(ax_pause, 'Пауза/Пуск')
is_paused = False


def update_plot(val):
    idx = int(val)
    line_traj.set_data(pos_all[:idx, 0], pos_all[:idx, 1])
    line_traj.set_3d_properties(pos_all[:idx, 2])

    curr_r = R.from_euler('xyz', rpy_all[idx], degrees=True)
    arms = curr_r.apply(np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])) + pos_all[idx]
    line_arm1.set_data(arms[0:2, 0], arms[0:2, 1])
    line_arm1.set_3d_properties(arms[0:2, 2])
    line_arm2.set_data(arms[2:4, 0], arms[2:4, 1])
    line_arm2.set_3d_properties(arms[2:4, 2])

    for i in range(3):
        lines_rpy[i].set_data(time_all[:idx], rpy_all[:idx, i])
        lines_xyz[i].set_data(time_all[:idx], pos_all[:idx, i])
    line_spd.set_data(time_all[:idx], speed_all[:idx])
    fig.canvas.draw_idle()


slider.on_changed(update_plot)
btn_pause.on_clicked(lambda x: exec("global is_paused; is_paused = not is_paused"))

ani = FuncAnimation(fig, lambda f: slider.set_val(f) if not is_paused else None, frames=steps, interval=50, repeat=True)
plt.subplots_adjust(left=0.05, bottom=0.15, right=0.95, top=0.9, wspace=0.1, hspace=0.5)
plt.show()