import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons, Slider

from ik.arm import fk, jacobian
from ik.transpose import solve_transpose
from ik.pseudoinverse import solve_pseudoinverse
from ik.damped_least_squares import solve_damped_least_squares

LENGTHS = np.array([1.5, 1.2, 0.9])
REACH = LENGTHS.sum()
START = np.array([0.3, 0.8, 0.6])  # starting pose, radians

# Each solver: solver(theta0, target, lengths, lam) -> list of theta arrays,
# one per iteration. Add the team's solvers here as they are written, e.g.
#   from ik.transpose import solve_transpose
#   SOLVERS["Jacobian transpose"] = solve_transpose
SOLVERS = {"Jacobian Transpose" : solve_transpose, "Pseudoinverse" : solve_pseudoinverse,
           "Damped Least Squares" : solve_damped_least_squares}


def joint_positions(theta, lengths):
    t1, t2, t3 = theta
    l1, l2, l3 = lengths
    p1 = np.array([l1 * np.cos(t1), l1 * np.sin(t1)])
    p2 = p1 + [l2 * np.cos(t1 + t2), l2 * np.sin(t1 + t2)]
    p3 = p2 + [l3 * np.cos(t1 + t2 + t3), l3 * np.sin(t1 + t2 + t3)]
    return np.array([[0.0, 0.0], p1, p2, p3])


state = {"theta": START.copy(), "target": np.array([1.5, 1.5]),
         "history": [], "turns": [], "frame": 0}

# ---- layout ----
fig = plt.figure(figsize=(10, 7))
ax = fig.add_axes([0.05, 0.25, 0.6, 0.7])
ax.set_aspect("equal")
ax.set_xlim(-1.2 * REACH, 1.2 * REACH)
ax.set_ylim(-1.2 * REACH, 1.2 * REACH)
ax.add_patch(plt.Circle((0, 0), REACH, fill=False, linestyle="--", color="gray"))
ax.axhline(0, color="lightgray", linewidth=0.8)
ax.set_title("Click to place a target")

(arm_line,) = ax.plot([], [], "-o", linewidth=4, color="slateblue")
(tip_dot,) = ax.plot([], [], "o", markersize=9, color="seagreen")
(target_mark,) = ax.plot([], [], "x", markersize=12, markeredgewidth=2, color="orangered")
stats = fig.text(0.05, 0.06, "", family="monospace", fontsize=10)

names = list(SOLVERS) or ["(no solvers yet)"]
radio = RadioButtons(fig.add_axes([0.70, 0.70, 0.27, 0.22]), names)
lam_slider = Slider(fig.add_axes([0.15, 0.16, 0.45, 0.03]), "Damping λ", 0.0, 1.0, valinit=0.3)
btn_run = Button(fig.add_axes([0.70, 0.58, 0.27, 0.06]), "Run")
btn_reset = Button(fig.add_axes([0.70, 0.50, 0.27, 0.06]), "Reset pose")
btn_far = Button(fig.add_axes([0.70, 0.42, 0.27, 0.06]), "Target out of reach")
btn_straight = Button(fig.add_axes([0.70, 0.34, 0.27, 0.06]), "Straight arm")
btn_near = Button(fig.add_axes([0.70, 0.26, 0.27, 0.06]), "Nearly straight arm")


# ---- drawing ----
def draw(theta, iterations=0, largest_turn=0.0):
    pts = joint_positions(theta, LENGTHS)
    arm_line.set_data(pts[:, 0], pts[:, 1])
    tip_dot.set_data([pts[-1, 0]], [pts[-1, 1]])
    target_mark.set_data([state["target"][0]], [state["target"][1]])

    error = np.linalg.norm(state["target"] - fk(theta, LENGTHS))
    sigma = np.linalg.svd(jacobian(theta, LENGTHS), compute_uv=False)
    stats.set_text(
        f"Iterations: {iterations}    Tip error: {error:.3f}    "
        f"σmax / σmin: {sigma[0]:.2f} / {sigma[1]:.3f}    "
        f"Largest joint turn: {largest_turn:.2f} rad"
    )
    fig.canvas.draw_idle()


# ---- animation: show one iteration per timer tick ----
timer = fig.canvas.new_timer(interval=40)


def next_frame():
    i = state["frame"]
    if i >= len(state["history"]):
        timer.stop()
        return
    state["theta"] = state["history"][i]
    draw(state["theta"], i, max(state["turns"][: i + 1]))
    state["frame"] += 1


timer.add_callback(next_frame)


# ---- callbacks ----
def on_run(event):
    solver = SOLVERS.get(radio.value_selected)
    if solver is None:
        stats.set_text("No solver yet: add one to SOLVERS at the top of dashboard.py")
        fig.canvas.draw_idle()
        return
    if solver is solve_damped_least_squares and lam_slider.val <= 0:
        stats.set_text("Damped least squares needs λ > 0: move the λ slider up")
        fig.canvas.draw_idle()
        return
    history = [state["theta"]] + list(solver(state["theta"], state["target"], LENGTHS, lam_slider.val))
    turns = [0.0] + [np.max(np.abs(history[k] - history[k - 1])) for k in range(1, len(history))]
    state.update(history=history, turns=turns, frame=0)
    timer.start()


def on_reset(event):
    timer.stop()
    state["theta"] = START.copy()
    draw(state["theta"])


def on_far(event):
    state["target"] = 1.3 * REACH * np.array([1.0, 1.0]) / np.sqrt(2)
    draw(state["theta"])


def set_pose(theta):
    # straight or nearly straight start, target (2, 0) inward along the arm (same as the stress tests)
    timer.stop()
    state["theta"] = np.array(theta, dtype=float)
    state["target"] = np.array([2.0, 0.0])
    draw(state["theta"])


def on_straight(event):
    set_pose([0.0, 0.0, 0.0])


def on_near(event):
    set_pose([0.0, 0.01, -0.01])


def on_click(event):
    if event.inaxes is ax and event.xdata is not None:
        state["target"] = np.array([event.xdata, event.ydata])
        draw(state["theta"])


btn_run.on_clicked(on_run)
btn_reset.on_clicked(on_reset)
btn_far.on_clicked(on_far)
btn_straight.on_clicked(on_straight)
btn_near.on_clicked(on_near)
fig.canvas.mpl_connect("button_press_event", on_click)

draw(state["theta"])

if __name__ == "__main__":
    plt.show()