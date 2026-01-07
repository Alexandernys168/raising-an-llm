import matplotlib.pyplot as plt
import matplotlib.lines as mlines

baseline_x = [
    1000,
    2000,
    3000,
    4000,
    5000,
    6000,
    7000,
    8000,
    9000,
    10000,
]

baseline_y = [
    56.3,
    60.02,
    61.74,
    63.13,
    64.22,
    66.16,
    64.89,
    64.84,
    63.63,
    66.29,
]

x2_x2_x2_x = [
    1000,
    2000,
    2500,
    3500,
    4500,
    5000,
    6000,
    7000,
    7500,
    8500,
    9500,
    10000,
]

x2_x2_x2_y = [
    53.40,
    55.14,
    55.76,
    56.32,
    58.21,
    58.85,
    58.77,
    60.49,
    61.67,
    60.31,
    63.10,
    64.10,
]

x2_x2_x2_clone_x = [
    2500,
    5000,
    7500,
]

x2_x2_x2_clone_y = [
    55.76,
    58.85,
    61.67,
]

x4_x2_x = [
    1000,
    1500,
    2000,
    2500,
    3000,
    3333,
    3833,
    4333,
    4833,
    5333,
    5833,
    6333,
    6666,
    7166,
    7666,
    8166,
    8666,
    9166,
    9666,
    9999,
]

x4_x2_y = [
    54.48,
    54.99,
    55.80,
    55.57,
    55.49,
    56.55,
    56.44,
    58.25,
    60.14,
    58.84,
    61.81,
    60.50,
    62.49,
    62.33,
    61.46,
    62.15,
    62.75,
    63.22,
    64.27,
    65.57,
]

x4_x2_clone_x = [
    3333,
    6666,
]

x4_x2_clone_y = [
    56.55,
    62.49,
]

x8_x = [
    1000,
    2000,
    3000,
    4000,
    5000,
    6000,
    7000,
    8000,
    9000,
    10000,
]

x8_y = [
    53.40,
    55.14,
    57.11,
    57.23,
    56.88,
    57.66,
    59.90,
    62.32,
    64.86,
    65.72,
]

x8_clone_x = [
    5000,
]

x8_clone_y = [
    56.88,
]

plt.plot(baseline_x, baseline_y, ",-C0", label="Baseline")
plt.plot(x4_x2_x, x4_x2_y, ",-C1", label="x4_x2")
plt.plot(x4_x2_clone_x, x4_x2_clone_y, "o C1")
plt.plot(x2_x2_x2_x, x2_x2_x2_y, ",-C2", label="x2_x2_x2")
plt.plot(x2_x2_x2_clone_x, x2_x2_x2_clone_y, "^ C2")
plt.plot(x8_x, x8_y, ",-C3", label="x8")
plt.plot(x8_clone_x, x8_clone_y, "s C3")

baseline_legend = mlines.Line2D([], [], color='C0', label='baseline')
x4_x2_legend = mlines.Line2D([], [], color='C1', marker='o', label='x4-x2')
x2_x2_x2_legend = mlines.Line2D([], [], color='C2', marker='^', label='x2-x2-x2')
x8_legend = mlines.Line2D([], [], color='C3', marker='s', label='x8')
plt.legend(loc="best", handles=[baseline_legend, x4_x2_legend, x2_x2_x2_legend, x8_legend])

plt.xlabel("Training steps")
plt.ylabel("BLIMP score")
plt.show()
