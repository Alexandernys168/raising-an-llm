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
x2_x2_x2_x2_with_fixed_flops_x = [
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
    1468.81,
    1750.41,
    2032.02,
    2313.62,
    2595.23,
    2876.83,
    3158.44,
    3440.04,
    3721.65,
    4003.26,
    4743.14,
    5483.01,
    6222.89,
    6962.76,
    7702.64,
    8442.51,
    9182.39,
    9922.26,
    10662.14,
    11402.01,
    13588.42,
    15774.82,
    17961.23,
    20147.64,
    22334.04,
]

## BLIMP score
x2_x2_x2_x2_with_fixed_flops_y = [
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
    57.19,
    57.33,
    57.49,
    58.80,
    61.44,
    60.37,
    61.54,
    62.00,
    61.71,
    61.34,
    61.23,
    61.15,
    62.40,
    63.64,
    62.51,
    63.60,
    63.66,
    62.71,
    63.82,
    63.96,
    62.78,
    63.55,
    64.34,
    64.75,
    65.01,
]

plt.plot(baseline_x, baseline_y, label="Baseline")
plt.plot(x2_x2_x2_x2_with_fixed_flops_x, x2_x2_x2_x2_with_fixed_flops_y, label="HyperCloned")
plt.axvline(x=1187.2, color="black", linestyle="--", linewidth=1)
plt.axvline(x=4003.26, color="black", linestyle="--", linewidth=1)
plt.axvline(x=11402.01, color="black", linestyle="--", linewidth=1)
plt.legend(loc="best")
plt.xlabel("TFLOPS")
plt.ylabel("BLIMP score")
plt.show()
