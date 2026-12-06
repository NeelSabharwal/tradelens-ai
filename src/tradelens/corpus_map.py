"""Build and display a two-dimensional map of authorized passages."""

import numpy as np
from matplotlib.figure import Figure

from tradelens import ask


def build_map(chunks_df, embeddings, cfg):
    columns = ["chunk_id", "doc_id", "title", "source"]
    mask = chunks_df["doc_id"].map(ask.chunk_is_authorized).to_numpy(dtype=bool)
    mapped = chunks_df.loc[mask, columns].copy()
    settings = cfg["corpus_map"]
    count = len(mapped)
    if count <= 2:
        # UMAP needs at least two neighbours per point.
        coordinates = np.zeros((count, 2), dtype=np.float64)
        if count == 2:
            coordinates[:, 0] = [-0.5, 0.5]
    else:
        import umap

        reducer = umap.UMAP(
            n_components=2,
            random_state=settings["seed"],
            n_neighbors=min(settings["n_neighbors"], count - 1),
            min_dist=settings["min_dist"],
            metric=settings["metric"],
            **({"init": "random"} if count == 3 else {}),
        )
        coordinates = reducer.fit_transform(embeddings[mask]).astype(np.float64)
    mapped[["x", "y"]] = coordinates
    return mapped.sort_values("chunk_id", ignore_index=True)


def place_query(map_df, hits) -> tuple[float, float] | None:
    coordinates = map_df.set_index("chunk_id")[["x", "y"]]
    mapped_hits = [hit for hit in hits if hit["chunk_id"] in coordinates.index]
    if not mapped_hits:
        return None

    points = coordinates.loc[[hit["chunk_id"] for hit in mapped_hits]].to_numpy()
    scores = np.array([hit["score"] for hit in mapped_hits])
    # Zero total weight has no weighted mean. Use equal weight in that case.
    position = np.average(points, axis=0, weights=scores if scores.sum() != 0 else None)
    return float(position[0]), float(position[1])


def map_figure(map_df, hits) -> Figure:
    figure = Figure(figsize=(7, 5), layout="constrained")
    ax = figure.subplots()
    for source, chunks in map_df.groupby("source"):
        ax.scatter(chunks["x"], chunks["y"], s=10, alpha=0.65, label=source)
    neighbours = map_df.loc[map_df["chunk_id"].isin(hit["chunk_id"] for hit in hits)]
    if not neighbours.empty:
        ax.scatter(neighbours["x"], neighbours["y"], s=60, facecolors="none", edgecolors="black", label="Retrieved")
    position = place_query(map_df, hits)
    if position is not None:
        ax.scatter(*position, marker="*", s=155, color="black", label="Query")
    if not map_df.empty:
        ax.legend()
    ax.set(xlabel="UMAP 1", ylabel="UMAP 2")
    figure.supxlabel("query placed at the score-weighted mean of its retrieved passages", fontsize=9)
    return figure
