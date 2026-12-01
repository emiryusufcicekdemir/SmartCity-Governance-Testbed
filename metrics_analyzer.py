import os
import json
import glob
import numpy as np
import pandas as pd
import networkx as nx
import networkx.algorithms.community as nx_comm
import scipy.stats as stats

# Must match the topics used by the RobustnessCheck batch experiment in the
# .gaml model. Any run file whose topic isn't one of these is not part of the
# experiment design (e.g. a leftover manual test run using the GUI default
# "random from list") and is skipped instead of silently entering the stats.
KNOWN_TOPICS = {
    "low-emission zones",
    "urban surveillance versus citizen privacy",
    "15-minute cities",
    "public transit versus private vehicle investment",
    "smart-grid dynamic pricing",
}



# Keep equal to the `until:` threshold in the .gaml (500 in the 400-run batch)
MIN_INTERACTIONS = 500

INCLUDE_LEGACY_FORMAT = False


def get_new_score(inter):
    """Final opinion after an interaction.

    New backend format logs old_score / self_reported_score / external_score
    (external_score is the value that is fed back into the simulation).
    Older run files only have new_score, so fall back to that.
    """
    shift = inter["opinion_shift"]
    if "new_score" in shift:
        return shift["new_score"]
    return shift["external_score"]


def calculate_bimodality(opinions):
    if len(opinions) < 3:
        return 0.0
    skewness = stats.skew(opinions)
    kurtosis = stats.kurtosis(opinions, fisher=False)  # pearson's kurtosis
    if kurtosis == 0:
        return 0.0
    return (skewness**2 + 1) / kurtosis


def process_run_file(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        # e.g. a file the backend is writing at this very moment, or one cut off by a crash
        print(f"skipping {filepath}: unreadable ({type(e).__name__})")
        return None

    meta = data.get("run_parameters", {})
    interactions = data.get("interactions", [])

    if not interactions:
        print(f"skipping {filepath}: no interactions logged")
        return None

    if (not INCLUDE_LEGACY_FORMAT
            and meta.get("scoring_mode") != "self_report_feedback_v1"):
        print(f"skipping {filepath}: legacy log format (earlier design, self-reported scores)")
        return None

    if len(interactions) < MIN_INTERACTIONS:
        print(f"skipping {filepath}: only {len(interactions)} interactions "
              f"(< {MIN_INTERACTIONS}); incomplete/stalled run")
        return None

    condition = meta.get("condition", "unknown")
    topic = meta.get("topic", "unknown")
    seed = meta.get("seed", 0)

    # backend/gaml send topics with underscores instead of spaces
    normalized_topic = topic.strip().lower().replace("_", " ")
    if normalized_topic not in KNOWN_TOPICS:
        print(f"skipping {filepath}: topic '{topic}' is not part of the experiment design "
              f"(looks like a leftover/manual test run, not a RobustnessCheck batch run)")
        return None

    # metrics storage
    agent_opinions = {}
    agent_roles = {}  # infer troll vs non-troll
    messages_length = []
    sentiments = []

    # build interaction graph
    G = nx.Graph()

    for inter in interactions:
        a_id = inter["agent_id"]
        p_id = inter["partner_id"]
        new_op = get_new_score(inter)
        old_op = inter["opinion_shift"]["old_score"]
        msg = inter["reply_message"]
        sent = inter["sentiment_polarity"]

        agent_opinions[a_id] = new_op
        messages_length.append(len(msg.split()))
        sentiments.append(sent)

        # add edge
        G.add_edge(a_id, p_id)

        # infer trolls: if opinion never changes and is extreme, mark as troll
        if a_id not in agent_roles:
            agent_roles[a_id] = "troll" if (old_op == new_op and new_op in [0.0, 1.0]) else "non-troll"
        elif old_op != new_op:
            agent_roles[a_id] = "non-troll"

    # final opinions array
    final_ops = list(agent_opinions.values())

    # 1. bimodality & variance
    bimodality = calculate_bimodality(final_ops)
    variance = np.var(final_ops)

    # 2. fraction at extremes (<0.1 and >0.9)
    extremes_count = sum(1 for op in final_ops if op < 0.1 or op > 0.9)
    fraction_extremes = extremes_count / len(final_ops) if final_ops else 0.0

    # 3. louvain modularity
    modularity = 0.0
    if len(G.edges) > 0:
        try:
            communities = nx_comm.louvain_communities(G)
            modularity = nx_comm.modularity(G, communities)
        except Exception:
            pass

    # 4. degree centrality (troll vs non-troll)
    centrality = nx.degree_centrality(G)
    troll_cents = [c for node, c in centrality.items() if agent_roles.get(node) == "troll"]
    nontroll_cents = [c for node, c in centrality.items() if agent_roles.get(node) == "non-troll"]

    mean_troll_cent = np.mean(troll_cents) if troll_cents else 0.0
    mean_nontroll_cent = np.mean(nontroll_cents) if nontroll_cents else 0.0

    # 5. rounds to stabilisation (approximated by total interactions in batch)
    rounds_to_stab = len(interactions)

    return {
        "condition": condition,
        "topic": topic,
        "seed": seed,
        "bimodality": bimodality,
        "variance": variance,
        "fraction_extremes": fraction_extremes,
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

    # save raw data per run
    df.to_csv("all_runs_metrics.csv", index=False)
    print("\nsaved raw metrics to all_runs_metrics.csv")

    # generate aggregated mean ± sd table
    numeric_cols = df.select_dtypes(include=[np.number]).columns.drop("seed")

    agg_df = df.groupby("condition")[numeric_cols].agg(['mean', 'std'])

    # format as mean ± sd
    formatted_df = pd.DataFrame()
    for col in numeric_cols:
        formatted_df[col] = agg_df[col].apply(
            lambda x: f"{x['mean']:.3f} ± {x['std']:.3f}" if pd.notnull(x['std']) else f"{x['mean']:.3f} ± 0.000",
            axis=1
        )

    formatted_df.to_csv("aggregated_table_E6.csv")
    print("\n--- aggregated results  ---")
    print(formatted_df.T)


if __name__ == "__main__":
    main()
