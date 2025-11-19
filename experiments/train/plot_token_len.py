import pandas as pd
import matplotlib.pyplot as plt

# Load CSV
csv_path = "babylm10m_ppl_parity_meta.csv"
df = pd.read_csv(csv_path)

# Parse and clean data
df['token_len_model'] = pd.to_numeric(df['token_len_model'], errors='coerce')
df['ppl'] = pd.to_numeric(df['ppl'], errors='coerce')
df = df.dropna(subset=['token_len_model', 'ppl'])

# Optional: clip outliers in token length
token_cutoff = df['token_len_model'].quantile(0.97)
df_filtered = df[df['token_len_model'] <= token_cutoff]

# Filter out non-positive PPLs (log scale requires > 0)
df_filtered = df_filtered[df_filtered['ppl'] > 0]

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
plt.scatter(df_filtered['token_len_model'], df_filtered['ppl'], alpha=0.4, s=10, color='teal')
# plt.yscale('log')  # Uncomment if you want log scale
plt.title("Perplexity vs Token Length")
plt.xlabel("Token Length (token_len_model)")
plt.ylabel("Perplexity (PPL)")
plt.ylim(1, 200)
#plt.xlim(0, 10)
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.tight_layout()

# Save the plot to file
plt.savefig("scatterplot_full_dataset.png")

# Then show it (optional)
plt.show()

