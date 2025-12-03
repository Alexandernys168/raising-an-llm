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
x8_with_fixed_flops_x = [
    118.72,
    237.44,
    356.16,
    474.88,
    593.60,
    712.32,
    831.04,
    949.76,
    1068.48,
    1187.20,
    3373.61,
    5560.01,
    7746.42,
    9932.83,
    12119.23,
    14305.64,
    16492.05,
    18678.45,
    20864.86,
    23051.27,
]

## BLIMP score
x8_with_fixed_flops_y = [
    53.40,
    55.14,
    57.11,
    57.23,
    56.88,
    56.37,
    57.79,
    57.48,
    57.75,
    57.07,
    57.87,
    60.55,
    62.04,
    64.40,
    64.93,
    65.25,
    65.22,
    64.96,
    65.70,
    65.01,
]

plt.plot(baseline_x, baseline_y, label="Baseline")
plt.plot(x8_with_fixed_flops_x, x8_with_fixed_flops_y, label="HyperCloned")
plt.axvline(x=1187.2, color="black", linestyle="--", linewidth=1)
plt.legend(loc="best")
plt.xlabel("TFLOPS")
plt.ylabel("BLIMP score")
plt.show()
