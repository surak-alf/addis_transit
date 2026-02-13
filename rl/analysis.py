import os
import glob
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

OUTPUT_DIR = "../outputs/metrics"
RESULTS_SUMMARY_PATH = "../outputs/statistical_summary.csv"
LATEX_TABLE_PATH = "../outputs/latex_table.txt"


# ==========================================
# Utility: Load Latest Result File
# ==========================================

def load_latest(pattern):
    files = glob.glob(os.path.join(OUTPUT_DIR, pattern))
    if not files:
        raise FileNotFoundError(f"No files found for pattern: {pattern}")
    latest_file = max(files, key=os.path.getctime)
    print(f"Loaded: {latest_file}")
    return pd.read_csv(latest_file)


# ==========================================
# Statistical Metrics
# ==========================================

def compute_cohens_d(a, b):
    diff = a - b
    return np.mean(diff) / np.std(diff, ddof=1)


def confidence_interval(data, confidence=0.95):
    mean = np.mean(data)
    sem = stats.sem(data)
    h = sem * stats.t.ppf((1 + confidence) / 2., len(data) - 1)
    return mean, h


def paired_t_test(a, b):
    t_stat, p_value = stats.ttest_rel(a, b)
    return t_stat, p_value


# ==========================================
# Boxplot Generator
# ==========================================

def generate_boxplot(dqn, static, rule, metric_index, metric_name):
    plt.figure()
    plt.boxplot([
        dqn[:, metric_index],
        static[:, metric_index],
        rule[:, metric_index]
    ])
    plt.xticks([1, 2, 3], ["DQN", "Static", "Rule-Based"])
    plt.title(metric_name)
    plt.ylabel(metric_name)
    plt.savefig(f"../outputs/{metric_name}_boxplot.png")
    plt.close()


# ==========================================
# Main Analysis
# ==========================================

def main():

    print("\n===== TRC-Level Statistical Analysis =====\n")

    dqn_df = load_latest("evaluation_*.csv")
    static_df = load_latest("Static_Schedule_*.csv")
    rule_df = load_latest("Rule_Based_*.csv")

    # Extract KPI arrays
    dqn = dqn_df.iloc[:, 1:].values
    static = static_df.iloc[:, 1:].values
    rule = rule_df.iloc[:, 1:].values

    metric_names = [
        "TotalReward",
        "AvgWaitTime",
        "TotalCO2",
        "HeadwayDeviation"
    ]

    summary_rows = []

    for i, metric in enumerate(metric_names):

        print(f"\n--- Metric: {metric} ---")

        dqn_vals = dqn[:, i]
        static_vals = static[:, i]
        rule_vals = rule[:, i]

        # Mean ± CI
        dqn_mean, dqn_ci = confidence_interval(dqn_vals)
        static_mean, static_ci = confidence_interval(static_vals)
        rule_mean, rule_ci = confidence_interval(rule_vals)

        # Paired t-tests
        t_stat_s, p_s = paired_t_test(dqn_vals, static_vals)
        t_stat_r, p_r = paired_t_test(dqn_vals, rule_vals)

        # Effect sizes
        d_s = compute_cohens_d(dqn_vals, static_vals)
        d_r = compute_cohens_d(dqn_vals, rule_vals)

        print(f"DQN: {dqn_mean:.3f} ± {dqn_ci:.3f}")
        print(f"Static: {static_mean:.3f} ± {static_ci:.3f}")
        print(f"Rule-Based: {rule_mean:.3f} ± {rule_ci:.3f}")
        print(f"DQN vs Static: p={p_s:.5f}, d={d_s:.3f}")
        print(f"DQN vs Rule: p={p_r:.5f}, d={d_r:.3f}")

        summary_rows.append([
            metric,
            dqn_mean, dqn_ci,
            static_mean, static_ci,
            rule_mean, rule_ci,
            p_s, d_s,
            p_r, d_r
        ])

        generate_boxplot(dqn, static, rule, i, metric)

    # Save summary CSV
    summary_df = pd.DataFrame(summary_rows, columns=[
        "Metric",
        "DQN_Mean", "DQN_CI",
        "Static_Mean", "Static_CI",
        "Rule_Mean", "Rule_CI",
        "p_vs_Static", "d_vs_Static",
        "p_vs_Rule", "d_vs_Rule"
    ])

    summary_df.to_csv(RESULTS_SUMMARY_PATH, index=False)

    print("\nStatistical summary saved to:", RESULTS_SUMMARY_PATH)

    generate_latex_table(summary_df)

    print("\n===== Analysis Complete =====\n")


# ==========================================
# LaTeX Table Generator
# ==========================================

def generate_latex_table(df):

    with open(LATEX_TABLE_PATH, "w") as f:

        f.write("\\begin{table}[h]\n")
        f.write("\\centering\n")
        f.write("\\caption{Performance Comparison}\n")
        f.write("\\begin{tabular}{lccc}\n")
        f.write("\\hline\n")
        f.write("Metric & DQN & Static & Rule-Based \\\\\n")
        f.write("\\hline\n")

        for _, row in df.iterrows():
            f.write(
                f"{row['Metric']} & "
                f"{row['DQN_Mean']:.2f}±{row['DQN_CI']:.2f} & "
                f"{row['Static_Mean']:.2f}±{row['Static_CI']:.2f} & "
                f"{row['Rule_Mean']:.2f}±{row['Rule_CI']:.2f} \\\\\n"
            )

        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")

    print("LaTeX table saved to:", LATEX_TABLE_PATH)


# ==========================================

if __name__ == "__main__":
    main()
