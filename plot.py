# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import csv
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

with open("summary.csv") as stream:
    rates = {(r["model"], r["arm"]): float(r["normalized_usd_per_100_reader_success"]) for r in csv.DictReader(stream)}

models = ["haiku", "sonnet", "opus", "sol"]
fig, ax = plt.subplots(figsize=(8.6, 4.65), dpi=160)
fig.subplots_adjust(left=.19, right=.89, top=.75, bottom=.13)
for offset, name, label, color in [(-.16, "full_receipts", "Full archive", "#526884"), (.16, "dokimi", "Dokimi selected notes", "#007F70")]:
    for i, model in enumerate(models):
        v = rates[(model, name)]
        ax.barh(i+offset, v, height=.27, color=color, label=label if i==0 else None)
        ax.text(v+.06, i+offset, f"${v:.2f}", va="center", fontsize=10)
ax.set_yticks(range(4), ["Haiku 5.5", "Sonnet 5.5", "Opus 5.5", "GPT-6.2 Sol"])
ax.invert_yaxis()
ax.set_xlim(0,6.5)
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f"${x:g}"))
ax.set_axisbelow(True)
ax.grid(axis="x",color="#dce3e7", linewidth=.7)
for spine in ax.spines.values(): spine.set_visible(False)
ax.tick_params(length=0, pad=8)
fig.text(.055,.955,"Cost per 100 correct follow-up answers",fontweight="bold",fontsize=18,va="top")
fig.text(.055,.874,"Both configurations remember owner decisions. Fixed token prices, no cache discounts.",fontsize=10)
ax.legend(loc="lower left",bbox_to_anchor=(-.19,1.01),ncol=2,frameon=False)
fig.text(.055,.025,"Four synthetic histories per model. Costs include review, retries and the follow-up question.",fontsize=9,color="#3c4752")
fig.savefig("review-cost.png",facecolor="white")
