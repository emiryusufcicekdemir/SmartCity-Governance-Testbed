import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import glob
import networkx as nx
import numpy as np

# academic styling
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'pdf.fonttype': 42 # true vector fonts
})

# Universal Academic Color Palette
ACADEMIC_PALETTE = {
    "Control": "#4C72B0",          # Muted Blue
    "Trolls": "#C44E52",           # Muted Red
    "Moderator": "#55A868",        # Muted Green (Passive)
    "Active Moderator": "#8172B3"  # Muted Purple (Active Refuter)
}

# figure 2: final opinion distribution (using external_score)
def plot_figure2():
    files = glob.glob("run_*.json")
    all_opinions = []
    
    for f in files:
        with open(f, 'r', encoding='utf-8') as file:
            data = json.load(file)
            cond = data.get("run_parameters", {}).get("condition", "unknown").replace("_", " ").title()
            
            # extract final opinions (prefer external_score over new_score)
            ops = {}
            for inter in data.get("interactions", []):
                op_shift = inter.get("opinion_shift", {})
                score = op_shift.get("external_score", op_shift.get("new_score", 0.5))
                ops[inter["agent_id"]] = score
                
            for op in ops.values():
                all_opinions.append({"condition": cond, "opinion": op})
                
    if not all_opinions:
        return

    df_ops = pd.DataFrame(all_opinions)
    
    plt.figure(figsize=(6, 4))
    
    sns.kdeplot(data=df_ops, x="opinion", hue="condition", palette=ACADEMIC_PALETTE, 
                fill=True, common_norm=False, alpha=0.5, linewidth=1.5)
    
    plt.title("Opinion Distribution per Condition (External Scores)")
    plt.xlabel("Opinion Score (0.0 to 1.0)")
    plt.ylabel("Density")
    plt.xlim(-0.1, 1.1)
    plt.tight_layout()
    plt.savefig("Figure_2_Distribution.pdf", format="pdf", dpi=300, bbox_inches='tight')
    plt.close()

# figure 3: representative network graph
def plot_figure3():
    mod_files = glob.glob("run_*_moderator_*.json") + glob.glob("run_*_active_moderator_*.json")
    if not mod_files:
        return
        
    with open(mod_files[0], 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    G = nx.Graph()
    agent_roles = {}
    
    for inter in data.get("interactions", []):
        a_id, p_id = inter["agent_id"], inter["partner_id"]
        op_shift = inter.get("opinion_shift", {})
        new_op = op_shift.get("external_score", op_shift.get("new_score", 0.5))
        old_op = op_shift.get("old_score", 0.5)
        G.add_edge(a_id, p_id)
        
        if a_id not in agent_roles:
            if old_op == new_op and new_op in [0.0, 1.0]:
                agent_roles[a_id] = "troll"
            elif old_op == new_op and new_op not in [0.0, 1.0]:
                agent_roles[a_id] = "moderator"
            else:
                agent_roles[a_id] = "citizen"

    centrality = nx.degree_centrality(G)
    
    plt.figure(figsize=(6, 5))
    pos = nx.spring_layout(G, seed=42)
    
    nx.draw_networkx_edges(G, pos, alpha=0.2, edge_color="gray")
    
    role_mapping = [
        ("citizen", ACADEMIC_PALETTE["Control"], "o"), 
        ("troll", ACADEMIC_PALETTE["Trolls"], "s"), 
        ("moderator", ACADEMIC_PALETTE["Moderator"], "D"),
        ("active_refuter", ACADEMIC_PALETTE["Active Moderator"], "^")
    ]
    
    for role, color, shape in role_mapping:
        nodelist = [n for n in G.nodes() if agent_roles.get(n, "citizen") == role]
        sizes = [centrality.get(n, 0.01) * 3000 for n in nodelist]
        if nodelist:
            nx.draw_networkx_nodes(G, pos, nodelist=nodelist, node_color=color, 
                                   node_shape=shape, node_size=sizes, edgecolors="black", label=role.capitalize())
            
    plt.title("Network Topology & Centrality")
    
    lgd = plt.legend(scatterpoints=1, frameon=True, labelspacing=1.2, loc='upper right')
    for handle in lgd.legend_handles:
        handle.set_sizes([100])
        
    plt.axis("off")
    plt.tight_layout()
    plt.savefig("Figure_3_Network.pdf", format="pdf", dpi=300, bbox_inches='tight')
    plt.close()

# figure 4: key metrics bar chart with error bars
def plot_figure4():
    try:
        df = pd.read_csv("all_runs_metrics.csv")
    except FileNotFoundError:
        return
        
    df["condition"] = df["condition"].str.replace("_", " ").str.title()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
    
    sns.barplot(data=df, x="condition", y="bimodality", ax=ax1, errorbar="sd", 
                capsize=.1, edgecolor=".2", palette=ACADEMIC_PALETTE, hue="condition", legend=False)
    ax1.set_title("Bimodality (Polarization)")
    ax1.set_ylabel("Bimodality Coefficient")
    ax1.set_xlabel("")
    ax1.tick_params(axis='x', rotation=15)
    
    sns.barplot(data=df, x="condition", y="fraction_extremes", ax=ax2, errorbar="sd", 
                capsize=.1, edgecolor=".2", palette=ACADEMIC_PALETTE, hue="condition", legend=False)
    ax2.set_title("Extreme Opinions")
    ax2.set_ylabel("Fraction at Poles (<0.1 or >0.9)")
    ax2.set_xlabel("")
    ax2.tick_params(axis='x', rotation=15)
    
    # Reserve top space for suptitle
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.suptitle("Simulation Metrics across Conditions", y=0.98)
    plt.savefig("Figure_4_Metrics.pdf", format="pdf", dpi=300, bbox_inches='tight')
    plt.close()

# figure 5: Self-Reported vs External Score Validation
def plot_figure5():
    files = glob.glob("run_*.json")
    self_scores = []
    ext_scores = []
    
    for f in files:
        with open(f, 'r', encoding='utf-8') as file:
            data = json.load(file)
            for inter in data.get("interactions", []):
                op_shift = inter.get("opinion_shift", {})
                if "self_reported_score" in op_shift and "external_score" in op_shift:
                    self_scores.append(op_shift["self_reported_score"])
                    ext_scores.append(op_shift["external_score"])
                    
    if not self_scores:
        return
        
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.5))
    
    # Subplot A: Quantization Artifact Histogram
    ax1.hist(self_scores, bins=40, color="#C44E52", alpha=0.7, edgecolor="black")
    ax1.set_title("Self-Reported Scores (Quantization)")
    ax1.set_xlabel("Score (0.0 to 1.0)")
    ax1.set_ylabel("Count")
    
    # Subplot B: External Smooth Evaluator
    ax2.hist(ext_scores, bins=40, color="#4C72B0", alpha=0.7, edgecolor="black")
    ax2.set_title("External Evaluator Scores (Track C)")
    ax2.set_xlabel("Score (0.0 to 1.0)")
    ax2.set_ylabel("Count")
    
    # Reserve top space for suptitle
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.suptitle("Measurement Pathology Validation", y=0.98)
    plt.savefig("Figure_5_Measurement_Validation.pdf", format="pdf", dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    plot_figure2()
    plot_figure3()
    plot_figure4()
    plot_figure5()
    print("All PDF figures generated successfully.")
