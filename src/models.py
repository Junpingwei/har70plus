from itertools import product
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from data import cfg, labels


grids = {
    "LR": [dict(C=c) for c in cfg["C"]],
    "DT": [dict(max_depth=d) for d in cfg["tree_depth"]],
    "RF": [dict(max_depth=d, min_samples_leaf=n)
           for d,n in product(cfg["forest_depth"], cfg["forest_leaf"])],
    "MLP": [dict(hidden_layer_sizes=(h,), alpha=a)
            for h,a in product(cfg["hidden"], cfg["alpha"])]
}


def fit_predict(name, params, x, y, xt):
    seed = cfg["seed"]
    if name in ("LR", "MLP"):
        scaler = StandardScaler().fit(x)
        x = scaler.transform(x)
        xt = scaler.transform(xt)
    if name == "LR":
        model = LogisticRegression(solver="lbfgs", max_iter=3000, tol=1e-6, **params)
    elif name == "DT":
        model = DecisionTreeClassifier(min_samples_leaf=5, random_state=seed, **params)
    elif name == "RF":
        model = RandomForestClassifier(n_estimators=cfg["trees"], n_jobs=1,
                                       random_state=seed, **params)
    else:
        model = MLPClassifier(random_state=np.random.RandomState(seed),
                              solver="adam", learning_rate_init=cfg["learning_rate"],
                              batch_size=cfg["batch_size"], early_stopping=False, **params)
    if name == "MLP":
        for _ in range(cfg["epochs"]):
            model.partial_fit(x, y, classes=labels)
        assert np.isfinite(model.loss_curve_).all()
    else:
        model.fit(x,y)
    if name == "LR":
        assert model.n_iter_.max() < model.max_iter
    return model.predict(xt), model.predict(x)
