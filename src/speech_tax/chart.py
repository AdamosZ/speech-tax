from __future__ import annotations

from pathlib import Path

import pandas as pd


def chart(res: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    d = res[res.metric == "wer"]
    order = list(dict.fromkeys(d.model))
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    x = np.arange(len(order))
    w = 0.38
    for i, (lang, color, name) in enumerate([("en", "#2a6fdb", "English"), ("fr", "#e0782b", "French")]):
        s = d[d.what == lang].set_index("model").reindex(order)
        bars = ax.bar(x + (i - 0.5) * w, s.value * 100, w, color=color, label=name,
                      yerr=[(s.value - s.ci_lo) * 100, (s.ci_hi - s.value) * 100],
                      error_kw={"elinewidth": 0.8, "ecolor": "#333"})
        ax.bar_label(bars, labels=[f"{v * 100:.1f}" for v in s.value], padding=3, fontsize=8)
    labels = d.drop_duplicates("model").set_index("model")
    ax.set_xticks(x, [f"{labels.label[m].replace('Whisper ', '')}\n({labels.params[m]})" for m in order])
    ax.set_ylabel("Word error rate (%, 95% CI)")
    ax.set_title("Whisper, same sentences read aloud in English and French (FLEURS)", loc="left", fontsize=11)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)
