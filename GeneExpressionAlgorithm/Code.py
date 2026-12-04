import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Generate synthetic microarray dataset
rng = np.random.default_rng(0)

class_sizes = (20, 45, 70)
y = np.concatenate([np.full(n, c) for c, n in enumerate(class_sizes)])

X = rng.normal(0, 1, (len(y), 2000))

for g in range(40):
    X[:, g] += 0.9 * y * rng.choice([-1, 1])

# LorenzGini gene selection
def lorenz_gini_scores(X, y):
    _, yi = np.unique(y, return_inverse=True)
    K = yi.max() + 1

    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    bins = (
        (X > mu - sd).astype(int)
        + (X > mu)
        + (X > mu + sd)
    )

    scores = np.zeros(X.shape[1])
    trapz = getattr(np, "trapezoid", None) or np.trapz

    for j in range(X.shape[1]):
        table = np.bincount(
            bins[:, j] * K + yi,
            minlength=4 * K
        ).reshape(4, K).astype(float)

        d = table.sum()
        counts = table.sum(axis=0)
        order = np.argsort(counts, kind="stable")

        if d == 0:
            continue

        c = counts[order] / d
        eq = np.r_[0.0, np.cumsum(c)]
        eq_area = trapz(eq, np.linspace(0, 1, K + 1))

        sizes = table.sum(axis=1)
        keep = sizes > 0
        t, sz = table[keep], sizes[keep]

        if len(sz) < 2:
            continue

        p = t / sz[:, None]

        L = np.hstack([
            np.zeros((len(t), 1)),
            np.cumsum(p[:, order], axis=1)
        ])

        G = trapz(
            np.abs(L - eq),
            np.linspace(0, 1, K + 1),
            axis=1
        ) / eq_area

        sim = 1 - 0.5 * np.abs(p[1:] - p[:-1]).sum(axis=1)

        delta = np.zeros(len(sz))
        delta[:-1] += sim
        delta[1:] += sim
        delta /= np.r_[1, 2 * np.ones(len(sz) - 2), 1]

        score = np.sum(sz / d * delta * G)
        split = 1 - np.sum((sz / d) ** 2)

        scores[j] = score / split if split > 1e-12 else 0

    return scores


# Baseline gene selection using ANOVA F-statistic
def anova_f_scores(X, y):
    classes = np.unique(y)
    n = len(y)
    K = len(classes)

    gm = X.mean(axis=0)

    ssb = sum(
        (y == c).sum() * (X[y == c].mean(axis=0) - gm) ** 2
        for c in classes
    )

    ssw = sum(
        ((X[y == c] - X[y == c].mean(axis=0)) ** 2).sum(axis=0)
        for c in classes
    )

    return (ssb / (K - 1)) / (ssw / (n - K) + 1e-12)


# Methods and classifiers
methods = {
    "LorenzGini": lorenz_gini_scores,
    "Baseline (ANOVA F)": anova_f_scores
}

classifiers = {
    "Naive Bayes": lambda: GaussianNB(),
    "Decision Tree": lambda: DecisionTreeClassifier(random_state=0),
    "SVM (Poly)": lambda: make_pipeline(
        StandardScaler(),
        SVC(kernel="poly", degree=3)
    )
}

gene_counts = [10, 20, 30, 50, 100]

results = {
    method: {
        clf: {k: [] for k in gene_counts}
        for clf in classifiers
    }
    for method in methods
}

# Repeated 5-fold cross-validation
cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=1
)

for train_idx, test_idx in cv.split(X, y):

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    for method, scorer in methods.items():

        scores = scorer(X_train, y_train)
        ranking = np.argsort(scores)[::-1]

        for k in gene_counts:

            selected = ranking[:k]

            for clf_name, clf_factory in classifiers.items():

                clf = clf_factory()

                clf.fit(X_train[:, selected], y_train)

                accuracy = clf.score(
                    X_test[:, selected],
                    y_test
                )

                results[method][clf_name][k].append(accuracy)


# Plot LorenzGini vs Baseline
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

x = np.arange(len(gene_counts))
width = 0.36

for ax, clf_name in zip(axes, classifiers):

    lorenz_values = [
        np.mean(results["LorenzGini"][clf_name][k]) * 100
        for k in gene_counts
    ]

    baseline_values = [
        np.mean(results["Baseline (ANOVA F)"][clf_name][k]) * 100
        for k in gene_counts
    ]

    ax.bar(
        x - width / 2,
        lorenz_values,
        width,
        label="LorenzGini"
    )

    ax.bar(
        x + width / 2,
        baseline_values,
        width,
        label="Baseline (ANOVA F)"
    )

    ax.set_title(clf_name)
    ax.set_xticks(x)
    ax.set_xticklabels(gene_counts)
    ax.set_xlabel("Number of selected genes")
    ax.grid(axis="y", alpha=0.25)

axes[0].set_ylabel("Mean classification accuracy (%)")
axes[0].legend(frameon=False)

fig.suptitle("LorenzGini vs Baseline Gene Selection")
plt.tight_layout()

plt.savefig(
    "LorenzGini_Baseline_Comparison.png",
    dpi=220,
    bbox_inches="tight"
)

plt.show()