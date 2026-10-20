import os
import json
import glob
import numpy as np
import pandas as pd
import networkx as nx
import networkx.algorithms.community as nx_comm
import scipy.stats as stats

# 5 urban policy topics
KNOWN_TOPICS = {
    "low-emission zones",
    "urban surveillance versus citizen privacy",
    "15-minute cities",
    "public transit versus private vehicle investment",
    "smart-grid dynamic pricing"
}


def calculate_bimodality(opinions):
    if len(opinions) < 3:
        return 0.0
    skewness = stats.skew(opinions)
    kurtosis = stats.kurtosis(opinions, fisher=False)  # Pearson's kurtosis
    if kurtosis == 0:
        return 0.0
    return (skewness**2 + 1) / kurtosis


def process_run_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    meta = data.get("run_parameters", {})
    interactions = data.get("interactions", [])

    if not interactions:
        print(f"skipping {filepath}: no interactions logged")
        return None

    condition = meta.get("condition", "unknown")
    topic = meta.get("topic", "unknown")
    seed = meta.get("seed", 0)

    normalized_topic = topic.strip().lower().replace("_", " ")
    if normalized_topic not in KNOWN_TOPICS:
        print(f"skipping {filepath}: topic '{topic}' is not part of the experiment design "
              f"(looks like a leftover/manual test run, not a RobustnessCheck batch run)")
        return None

    # Storage for both external and self-reported scores (Track C)
    agent_external_opinions = {}
    agent_self_opinions = {}
    agent_roles = {}
    messages_length = []
    sentiments = []

    # quantization analysis: track self-reported values
    self_reported_scores_list = []
    external_scores_list = []

    # Build interaction graph
    G = nx.Graph()

    for inter in interactions:
        a_id = inter["agent_id"]
        p_id = inter["partner_id"]
        
        # Graceful extraction for external vs self-reported score
        op_shift = inter.get("opinion_shift", {})
        
        # Fallback to old 'new_score' if 'external_score' is missing (for older runs)
        ext_op = op_shift.get("external_score", op_shift.get("new_score", 0.5))
        self_op = op_shift.get("self_reported_score", op_shift.get("new_score", 0.5))
        old_op = op_shift.get("old_score", 0.5)
        
        msg = inter.get("reply_message", "")
        sent = inter.get("sentiment_polarity", 0.0)

        agent_external_opinions[a_id] = ext_op
        agent_self_opinions[a_id] = self_op
        
        self_reported_scores_list.append(self_op)
        external_scores_list.append(ext_op)
        
        messages_length.append(len(msg.split()))
        sentiments.append(sent)

        # Add edge
        G.add_edge(a_id, p_id)

        # Infer troll vs non-troll role
        if a_id not in agent_roles:
            agent_roles[a_id] = "troll" if (old_op == ext_op and ext_op in [0.0, 1.0]) else "non-troll"
        elif old_op != ext_op:
            agent_roles[a_id] = "non-troll"

    # Final external opinions array (primary d.v. for journal)
    final_ext_ops = list(agent_external_opinions.values())
    final_self_ops = list(agent_self_opinions.values())

    # 1. Bimodality & Variance (computed on External Scores)
    bimodality = calculate_bimodality(final_ext_ops)
    variance = np.var(final_ext_ops)

    # 2. Fraction at extremes (<0.1 and >0.9)
    extremes_count = sum(1 for op in final_ext_ops if op < 0.1 or op > 0.9)
    fraction_extremes = extremes_count / len(final_ext_ops) if final_ext_ops else 0.0

    # 3. Track C: Quantization Pathology Measurement
    # Check what proportion of self-reported scores fall exactly on multiples of 0.05
    round_multiples = [round(val, 4) for val in self_reported_scores_list]
    quantized_count = sum(1 for v in round_multiples if abs(v*20 - round(v*20)) < 1e-4)
    quantization_ratio = quantized_count / len(round_multiples) if round_multiples else 0.0

    # 4. Track C: Agreement between Self-Reported and External Measures
    spearman_corr, _ = stats.spearmanr(final_self_ops, final_ext_ops) if len(final_ext_ops) > 2 else (1.0, 0.0)
    if np.isnan(spearman_corr):
        spearman_corr = 0.0
    mean_abs_diff = float(np.mean(np.abs(np.array(final_self_ops) - np.array(final_ext_ops))))

    # 5. Louvain Modularity
    modularity = 0.0
    if len(G.edges) > 0:
        try:
            communities = nx_comm.louvain_communities(G)
            modularity = nx_comm.modularity(G, communities)
        except Exception:
            pass

    # 6. Degree Centrality (Troll vs Non-Troll)
    centrality = nx.degree_centrality(G)
    troll_cents = [c for node, c in centrality.items() if agent_roles.get(node) == "troll"]
    nontroll_cents = [c for node, c in centrality.items() if agent_roles.get(node) == "non-troll"]

    mean_troll_cent = np.mean(troll_cents) if troll_cents else 0.0
    mean_nontroll_cent = np.mean(nontroll_cents) if nontroll_cents else 0.0

    rounds_to_stab = len(interactions)

    return {
        "condition": condition,
        "topic": topic,
        "seed": seed,
        "bimodality": bimodality,
        "variance": variance,
        "fraction_extremes": fraction_extremes,
        "quantization_ratio": quantization_ratio,
        "spearman_self_vs_external": spearman_corr,
        "mean_abs_diff_scores": mean_abs_diff,
        "louvain_modularity": modularity,
        "mean_troll_centrality": mean_troll_cent,
        "mean_nontroll_centrality": mean_nontroll_cent,
        "rounds_to_stabilisation": rounds_to_stab,
        "mean_message_length": np.mean(messages_length),
        "mean_sentiment": np.mean(sentiments)
    }


def main():
    files = glob.glob("run_*.json")
    if not files:
        print("no run files found.")
        return

    results = []
    for f in files:
        res = process_run_file(f)
        if res:
            results.append(res)

    if not results:
        print("no valid runs after filtering.")
        return

    df = pd.DataFrame(results)

    print(f"\n{len(df)} valid runs kept out of {len(files)} files found.")
    print(df.groupby(["condition", "topic"]).size())

    # Save raw data per run
    df.to_csv("all_runs_metrics.csv", index=False)
    print("\nsaved raw metrics to all_runs_metrics.csv")

    # Generate aggregated mean ± sd table
    numeric_cols = df.select_dtypes(include=[np.number]).columns.drop("seed")

    agg_df = df.groupby("condition")[numeric_cols].agg(['mean', 'std'])

    # Format as mean ± sd
    formatted_df = pd.DataFrame()
    for col in numeric_cols:
        formatted_df[col] = agg_df[col].apply(
            lambda x: f"{x['mean']:.3f} ± {x['std']:.3f}" if pd.notnull(x['std']) else f"{x['mean']:.3f} ± 0.000",
            axis=1
        )

    formatted_df.to_csv("aggregated_table_E6.csv")
    print("\n--- aggregated results ---")
    print(formatted_df.T)


if __name__ == "__main__":
    main()
