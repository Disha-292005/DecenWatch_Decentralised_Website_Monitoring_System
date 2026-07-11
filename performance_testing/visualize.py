import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def generate_plots():
    os.makedirs("performance_testing/results/plots", exist_ok=True)
    df = pd.read_csv("performance_testing/results/combined_results.csv")
    
    # Use clean, professional style for graphs
    sns.set_theme(style="whitegrid")
    
    # -----------------------------------------------------------------
    # Graph 1: Throughput vs Nodes (lines for 5, 10, 20, 50 websites)
    # Filter for 0% attack rate to keep baseline performance clear
    # -----------------------------------------------------------------
    plt.figure(figsize=(10, 6))
    df_base = df[df["attack_percentage"] == 0]
    for w in [5, 10, 20, 50]:
        sub = df_base[df_base["websites"] == w].sort_values(by="nodes")
        plt.plot(sub["nodes"], sub["throughput_tps"], marker="o", label=f"{w} Websites", linewidth=2)
    plt.title("Throughput (TPS) vs. Number of Nodes (0% Attack)", fontsize=14, fontweight="bold")
    plt.xlabel("Number of Nodes", fontsize=12)
    plt.ylabel("Throughput (TPS)", fontsize=12)
    plt.legend(title="Websites")
    plt.tight_layout()
    plt.savefig("performance_testing/results/plots/throughput_vs_nodes.png", dpi=150)
    plt.close()
    
    # -----------------------------------------------------------------
    # Graph 2: Latency vs Nodes (lines for 5, 10, 20, 50 websites)
    # -----------------------------------------------------------------
    plt.figure(figsize=(10, 6))
    for w in [5, 10, 20, 50]:
        sub = df_base[df_base["websites"] == w].sort_values(by="nodes")
        plt.plot(sub["nodes"], sub["avg_latency_ms"], marker="s", label=f"{w} Websites", linewidth=2)
    plt.title("Average Latency (ms) vs. Number of Nodes (0% Attack)", fontsize=14, fontweight="bold")
    plt.xlabel("Number of Nodes", fontsize=12)
    plt.ylabel("Average Latency (ms)", fontsize=12)
    plt.legend(title="Websites")
    plt.tight_layout()
    plt.savefig("performance_testing/results/plots/latency_vs_nodes.png", dpi=150)
    plt.close()
    
    # -----------------------------------------------------------------
    # Graph 3: Throughput vs Websites (lines for 5, 10, 20, 50 nodes)
    # -----------------------------------------------------------------
    plt.figure(figsize=(10, 6))
    for n in [5, 10, 20, 50]:
        sub = df_base[df_base["nodes"] == n].sort_values(by="websites")
        plt.plot(sub["websites"], sub["throughput_tps"], marker="^", label=f"{n} Nodes", linewidth=2)
    plt.title("Throughput (TPS) vs. Number of Websites (0% Attack)", fontsize=14, fontweight="bold")
    plt.xlabel("Number of Websites", fontsize=12)
    plt.ylabel("Throughput (TPS)", fontsize=12)
    plt.legend(title="Nodes")
    plt.tight_layout()
    plt.savefig("performance_testing/results/plots/throughput_vs_websites.png", dpi=150)
    plt.close()
    
    # -----------------------------------------------------------------
    # Graph 4: Latency vs Websites (lines for 5, 10, 20, 50 nodes)
    # -----------------------------------------------------------------
    plt.figure(figsize=(10, 6))
    for n in [5, 10, 20, 50]:
        sub = df_base[df_base["nodes"] == n].sort_values(by="websites")
        plt.plot(sub["websites"], sub["avg_latency_ms"], marker="d", label=f"{n} Nodes", linewidth=2)
    plt.title("Average Latency (ms) vs. Number of Websites (0% Attack)", fontsize=14, fontweight="bold")
    plt.xlabel("Number of Websites", fontsize=12)
    plt.ylabel("Average Latency (ms)", fontsize=12)
    plt.legend(title="Nodes")
    plt.tight_layout()
    plt.savefig("performance_testing/results/plots/latency_vs_websites.png", dpi=150)
    plt.close()
    
    # -----------------------------------------------------------------
    # Graph 5: Attack Detection Rate vs Attack Percentage (lines for 10, 20, 30, 50 nodes)
    # Filter for a representative website count (e.g. 25 websites)
    # -----------------------------------------------------------------
    plt.figure(figsize=(10, 6))
    df_attack_test = df[df["websites"] == 25]
    for n in [10, 20, 30, 50]:
        sub = df_attack_test[df_attack_test["nodes"] == n].sort_values(by="attack_percentage")
        plt.plot(sub["attack_percentage"], sub["attack_detection_rate"], marker="o", label=f"{n} Nodes", linewidth=2)
    plt.title("Attack Detection Rate (%) vs. Attack Percentage (25 Websites)", fontsize=14, fontweight="bold")
    plt.xlabel("Attack Percentage (%)", fontsize=12)
    plt.ylabel("Detection Rate (%)", fontsize=12)
    plt.ylim(-5, 105)
    plt.legend(title="Nodes")
    plt.tight_layout()
    plt.savefig("performance_testing/results/plots/attack_detection_vs_percentage.png", dpi=150)
    plt.close()
    
    # -----------------------------------------------------------------
    # Graph 6: Scalability Heatmap (Websites vs Nodes, cell: Throughput)
    # -----------------------------------------------------------------
    plt.figure(figsize=(10, 8))
    pivot_df = df_base.pivot(index="nodes", columns="websites", values="throughput_tps")
    sns.heatmap(pivot_df, annot=True, fmt=".1f", cmap="YlGnBu", cbar_kws={'label': 'Throughput (TPS)'})
    plt.title("Scalability Heatmap: Throughput (TPS) (0% Attack)", fontsize=14, fontweight="bold")
    plt.xlabel("Number of Websites", fontsize=12)
    plt.ylabel("Number of Nodes", fontsize=12)
    plt.tight_layout()
    plt.savefig("performance_testing/results/plots/scalability_heatmap.png", dpi=150)
    plt.close()
    
    print("All performance plots generated successfully inside performance_testing/results/plots/")

if __name__ == "__main__":
    generate_plots()
