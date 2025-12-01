import matplotlib.pyplot as plt

## Training steps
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

## BLIMP score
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

## Training steps
x4_x2_with_fixed_training_steps_x = [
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

## BLIMP score
x4_x2_with_fixed_training_steps_y = [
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

plt.plot(baseline_x, baseline_y, label="Baseline")
plt.plot(x4_x2_with_fixed_training_steps_x, x4_x2_with_fixed_training_steps_y, label="HyperCloned")
plt.axvline(x=3333, color="black", linestyle="--", linewidth=1)
plt.axvline(x=6666, color="black", linestyle="--", linewidth=1)
plt.legend(loc="best")
plt.xlabel("Training steps")
plt.ylabel("BLIMP score")
plt.show()
