"""Print honest accuracy numbers and draw the decision boundary."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.inspection import DecisionBoundaryDisplay  # noqa: E402

from model import accuracy, load, train  # noqa: E402

if __name__ == "__main__":
    print("Accuracy over 200 test folds (mean, spread)")
    for name, features in {"CGPA and IQ": ["cgpa", "iq"], "CGPA only": ["cgpa"], "IQ only": ["iq"]}.items():
        mean, spread = accuracy(features)
        print(f"  {name:<12} {mean:.1%}  ±{spread:.1%}")

    x, y = load()
    model = train()
    effect = {name: round(float(c), 2) for name, c in zip(x.columns, model[-1].coef_[0])}
    print(f"\nEffect of each input after scaling: {effect}")

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    DecisionBoundaryDisplay.from_estimator(
        model, x, response_method="predict_proba", class_of_interest=1, plot_method="pcolormesh", cmap="RdYlBu", alpha=0.45, ax=ax, vmin=0, vmax=1
    )
    for value, label, color, marker in [(1, "Placed", "#1f4e9c", "o"), (0, "Not placed", "#b3261e", "X")]:
        ax.scatter(x.cgpa[y == value], x.iq[y == value], c=color, marker=marker, edgecolors="white", label=label)
    ax.set(xlabel="CGPA", ylabel="IQ")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig("docs/decision_boundary.png", dpi=150)
    print("Saved docs/decision_boundary.png")
