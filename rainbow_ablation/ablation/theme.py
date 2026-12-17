"""The look of the arena: a dark floor, walls lit from their edges, and one vivid colour per robot."""

# arena
FLOOR = (10, 16, 30)              # deep navy
FLOOR_GRID = (17, 26, 46)         # faint cell lines
WALL = (24, 44, 78)               # wall body
WALL_EDGE = (76, 201, 240)        # lit edge where a wall meets the floor
GLOW = (76, 201, 240)             # soft light spilling onto the floor
GLOW_STRENGTH = 0.22

# figure
BACKGROUND = "#070b16"
TEXT = "#e6edf7"
TEXT_DIM = "#8a97ad"
FONT = "DejaVu Sans"

# robots: distinct hues that stay readable on the dark floor
ROBOTS = ["#ff6b6b", "#ffd166", "#06d6a0", "#4cc9f0", "#c77dff", "#ff9f1c", "#f72585", "#90be6d",
          "#80ffdb", "#ffadad", "#bdb2ff", "#fdffb6"]

# states of a robot in a recording
RUNNING, REACHED, CRASHED, TIMED_OUT = 0, 1, 2, 3
STATE_TEXT = {REACHED: "reached", CRASHED: "crashed", TIMED_OUT: "out of time"}
CRASH = "#ff4d6d"

# algorithms: one colour each for charts
ALGORITHM_COLORS = {"DQN": "#4cc9f0", "Rainbow": "#c77dff", "PPO": "#06d6a0", "A2C": "#ffd166", "SAC": "#ff6b6b"}


def robot_color(i):
    return ROBOTS[i % len(ROBOTS)]
