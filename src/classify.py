"""
Final classifier over the selected features, with a confidence gate.

Kept deliberately small: a sklearn MLP so this stage runs on a laptop and
needs no GPU. Swap for a torch head later if you add attention-based MIL.
"""

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


class TumorClassifier:
    def __init__(self, mask, hidden=256, dropout=0.3, epochs=30, lr=1e-3, seed=0):
        self.mask = mask.astype(bool)
        self.scaler = StandardScaler()
        self.model = MLPClassifier(
            hidden_layer_sizes=(hidden,),
            alpha=dropout,              # L2 stands in for dropout here
            max_iter=epochs * 20,
            learning_rate_init=lr,
            random_state=seed,
            early_stopping=True,
            n_iter_no_change=10,
        )

    def fit(self, X, y):
        Xs = self.scaler.fit_transform(X[:, self.mask])
        self.model.fit(Xs, y)
        return self

    @property
    def classes_(self):
        """Label for each column of predict_proba, in column order."""
        return self.model.classes_

    def predict_proba(self, X):
        return self.model.predict_proba(self.scaler.transform(X[:, self.mask]))

    def predict(self, X, threshold=None):
        """
        Returns (labels, confidences, uncertain_flags).

        A prediction whose top probability falls below the threshold is
        flagged rather than guessed - that case goes to a pathologist.

        argmax gives the COLUMN index, not the label. Those coincide only
        when every class appears in training and the labels are 0..n-1;
        with any class absent, every prediction past the gap is shifted by
        one and the confusion matrix looks subtly, silently wrong.
        """
        proba = self.predict_proba(X)
        labels = self.model.classes_[np.argmax(proba, axis=1)]
        conf = proba.max(axis=1)
        uncertain = conf < threshold if threshold is not None else np.zeros(len(X), bool)
        return labels, conf, uncertain