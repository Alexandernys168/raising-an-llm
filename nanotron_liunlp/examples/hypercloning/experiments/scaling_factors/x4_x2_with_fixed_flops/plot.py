import matplotlib.pyplot as plt

## TFLOPS
baseline_x = [
    2186.41,
    4372.81,
    6559.22,
    8745.63,
    10932.03,
    13118.44,
    15304.85,
    17491.25,
    19677.66,
    21864.07,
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

## TFLOPS
x4_x2_with_fixed_flops_x = [
    118.72,
    237.44,
    356.16,
    474.88,
    593.6,
    712.32,
    831.04,
    949.76,
    1068.48,
    1187.2,
    1927.08,
    2666.95,
    3406.83,
    4146.7,
    4886.58,
    5626.45,
    6366.33,
    7106.2,
    7846.08,
    8585.95,
    10772.36,
    12958.76,
    15145.17,
    17331.58,
    19517.98,
    21704.39,
]

## BLIMP score
x4_x2_with_fixed_flops_y = [
    54.57,
    56.24,
    57.54,
    58.83,
    59.37,
    59.10,
    59.64,
    58.83,
    59.70,
    59.63,
    58.90,
    60.16,
    61.27,
    62.18,
    63.34,
    64.12,
    63.43,
    63.58,
    62.80,
    63.81,
    63.60,
    65.36,
    64.25,
    65.84,
    66.70,
    67.55,
]

plt.plot(baseline_x, baseline_y, label="Baseline")
plt.plot(x4_x2_with_fixed_flops_x, x4_x2_with_fixed_flops_y, label="HyperCloned")
plt.axvline(x=1187.2, color="black", linestyle="--", linewidth=1)
plt.axvline(x=10772.36, color="black", linestyle="--", linewidth=1)
plt.legend(loc="best")
plt.xlabel("TFLOPS")
plt.ylabel("BLIMP score")
plt.show()
