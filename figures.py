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
    'pdf.fonttype': 42  # true vector fonts
})

# one grayscale palette shared by every figure (4 conditions now:
# control, trolls, moderator, active_moderator). Keys match the
# `condition.capitalize()` labels used below.
CONDITION_ORDER = ["Control", "Trolls", "Moderator", "Active_moderator"]
GRAY_PALETTE = {
    "Control": "#E8E8E8",
    "Moderator": "#B0B0B0",
    "Active_moderator": "#808080",
    "Trolls": "#303030",
}


def present_order(conditions):
    return [c for c in CONDITION_ORDER if c in set(conditions)]


# Same inclusion rules as metrics_analyzer.py, so figures and tables describe
# exactly the same set of runs.
MIN_INTERACTIONS = 500
KNOWN_TOPICS = {
    "low-emission zones",
    "urban surveillance versus citizen privacy",
    "15-minute cities",
    "public transit versus private vehicle investment",
    "smart-grid dynamic pricing",
}


def load_valid_runs():
    """Complete, in-design runs only (skips unreadable/partial/leftover files)."""
    runs = []
    for f in sorted(glob.glob("run_*.json")):
        try:
            with open(f, 'r', encoding='utf-8') as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, OSError):
            continue
        meta = data.get("run_parameters", {})
        topic = meta.get("topic", "").strip().lower().replace("_", " ")
        if topic not in KNOWN_TOPICS:
            continue
        inters = data.get("interactions", [])
        if len(inters) < MIN_INTERACTIONS:
            continue
        if meta.get("scoring_mode") != "self_report_feedback_v1":
            continue  # legacy log format = earlier design, not comparable
        runs.append(data)
    return runs


def get_new_score(inter):
    """Opinion after the interaction. New backend logs `external_score`
    (the value fed back into the simulation); older files have `new_score`."""
    shift = inter["opinion_shift"]
    if "new_score" in shift:
        return shift["new_score"]
    return shift["external_score"]


# figure 2: final opinion distribution
def plot_figure2():
    all_opinions = []

    for data in load_valid_runs():
        cond = data.get("run_parameters", {}).get("condition", "unknown")
        # extract final opinions
        ops = {}
        for inter in data.get("interactions", []):
            ops[inter["agent_id"]] = get_new_score(inter)
        for op in ops.values():
            all_opinions.append({"condition": cond.capitalize(), "opinion": op})

    df_ops = pd.DataFrame(all_opinions)
    order = present_order(df_ops["condition"])

    plt.figure(figsize=(6, 4))
    sns.kdeplot(data=df_ops, x="opinion", hue="condition", hue_order=order,
                palette=GRAY_PALETTE, fill=True, common_norm=False,
                alpha=0.4, linewidth=1.5)

    plt.title("Opinion Distribution per Condition")
    plt.xlabel("Opinion Score (0.0 to 1.0)")
    plt.ylabel("Density")
    plt.xlim(-0.1, 1.1)
    plt.tight_layout()
    plt.savefig("Figure_2_Distribution.pdf", format="pdf", dpi=300)
    plt.close()


# figure 3: representative network graph
def plot_figure3():
    # find one *moderator* run (passive fact-checkers). Select by the
    # condition stored inside the file, not by file name, so that
    # active_moderator runs are never picked by accident.
    mod_file = None
    for d in load_valid_runs():
        if d.get("run_parameters", {}).get("condition") == "moderator":
            mod_file = d
            break
    if mod_file is None:
        return
    data = mod_file

    G = nx.Graph()
    agent_roles = {}

    # build graph and infer roles
    for inter in data.get("interactions", []):
        a_id, p_id = inter["agent_id"], inter["partner_id"]
        new_op, old_op = get_new_score(inter), inter["opinion_shift"]["old_score"]
        G.add_edge(a_id, p_id)

        # simple role inference based on behaviour in moderator runs
        if a_id not in agent_roles:
            if old_op == new_op and new_op in [0.0, 1.0]:
                agent_roles[a_id] = "troll"
            elif old_op == new_op and new_op not in [0.0, 1.0]:  # fact checkers stay neutral/fixed
                agent_roles[a_id] = "moderator"
            else:
                agent_roles[a_id] = "citizen"

    centrality = nx.degree_centrality(G)

    plt.figure(figsize=(6, 5))
    pos = nx.spring_layout(G, seed=42)

    # draw edges
    nx.draw_networkx_edges(G, pos, alpha=0.2, edge_color="gray")

    # draw nodes by role
    for role, color, shape in [("citizen", "white", "o"), ("troll", "black", "s"), ("moderator", "gray", "D")]:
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
    plt.savefig("Figure_3_Network.pdf", format="pdf", dpi=300)
    plt.close()


# figure 4: key metrics bar chart with error bars
def plot_figure4():
    try:
        df = pd.read_csv("all_runs_metrics.csv")
    except FileNotFoundError:
        return

    df["condition"] = df["condition"].str.capitalize()
    order = present_order(df["condition"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))

    # subplot 1: bimodality
    sns.barplot(data=df, x="condition", y="bimodality", ax=ax1, errorbar="sd",
                capsize=.1, edgecolor=".2", palette=GRAY_PALETTE, hue="condition",
                order=order, hue_order=order, legend=False)
    ax1.set_title("Bimodality (Polarization)")
    ax1.set_ylabel("Bimodality Coefficient")
    ax1.set_xlabel("")
    ax1.tick_params(axis="x", labelrotation=20)

    # subplot 2: fraction of extremes
    sns.barplot(data=df, x="condition", y="fraction_extremes", ax=ax2, errorbar="sd",
                capsize=.1, edgecolor=".2", palette=GRAY_PALETTE, hue="condition",
                order=order, hue_order=order, legend=False)
    ax2.set_title("Extreme Opinions")
    ax2.set_ylabel("Fraction at Poles (<0.1 or >0.9)")
    ax2.set_xlabel("")
    ax2.tick_params(axis="x", labelrotation=20)

    plt.suptitle("Simulation Metrics across Conditions", y=1.05)
    plt.tight_layout()
    plt.savefig("Figure_4_Metrics.pdf", format="pdf", dpi=300)
    plt.close()


if __name__ == "__main__":
    plot_figure2()
    plot_figure3()
    plot_figure4()
    print("pdf figures generated successfully.")
