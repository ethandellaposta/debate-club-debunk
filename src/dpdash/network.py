from __future__ import annotations
import re
import pandas as pd
import networkx as nx

MENTION_RE = re.compile(r"@([A-Za-z0-9_]{2,32})")

def build_interaction_graph(messages: pd.DataFrame) -> nx.Graph:
    g = nx.Graph()
    if "author_name" not in messages.columns:
        return g

    id_to_author = {}
    if "message_id" in messages.columns:
        id_to_author = dict(zip(messages["message_id"], messages["author_name"]))

    for _, row in messages.iterrows():
        a = row.get("author_name")
        if not isinstance(a, str) or not a:
            continue
        g.add_node(a)

        rid = row.get("reply_message_id")
        if pd.notna(rid) and rid in id_to_author:
            b = id_to_author[rid]
            if isinstance(b, str) and b and b != a:
                w = g.get_edge_data(a, b, default={}).get("weight", 0)
                g.add_edge(a, b, weight=w+1)

        txt = row.get("content")
        if isinstance(txt, str) and txt:
            for m in MENTION_RE.findall(txt):
                b = m
                if b != a:
                    g.add_node(b)
                    w = g.get_edge_data(a, b, default={}).get("weight", 0)
                    g.add_edge(a, b, weight=w+0.5)
    return g

def graph_metrics(messages: pd.DataFrame) -> pd.DataFrame:
    g = build_interaction_graph(messages)
    authors = sorted(list(g.nodes()))
    if not authors:
        return pd.DataFrame(columns=["author","betweenness","community","cluster"])

    bt = nx.betweenness_centrality(g, weight="weight", normalized=True)
    try:
        comms = list(nx.algorithms.community.greedy_modularity_communities(g, weight="weight"))
    except Exception:
        comms = [set(authors)]

    author_to_comm = {}
    for i, c in enumerate(comms):
        for a in c:
            author_to_comm[a] = i

    return pd.DataFrame({
        "author": authors,
        "betweenness": [float(bt.get(a, 0.0)) for a in authors],
        "community": [int(author_to_comm.get(a, 0)) for a in authors],
        "cluster": [int(author_to_comm.get(a, 0)) for a in authors],
    })
