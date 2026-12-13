"""LEAR din epftoolbox, compatibil cu versiunile noi de NumPy.

epftoolbox scrie fiecare predictie orara asa: `Yp[h] = self.models[h].predict(X)`.
predict() din scikit-learn intoarce un vector cu un element, iar NumPy-ul nou
refuza sa-l puna intr-o celula scalara ("only 0-dimensional arrays can be
converted to Python scalars"). Aici modelele orare intorc direct numarul.
"""

import numpy as np
from epftoolbox.models import LEAR


def _scalar_predict(original_predict):
    def predict(X):
        return np.asarray(original_predict(X)).ravel()[0]

    return predict


class CompatibleLEAR(LEAR):
    def predict(self, X):
        for h in range(24):
            model = self.models[h]
            if not getattr(model, "_returns_scalar", False):
                model.predict = _scalar_predict(model.predict)
                model._returns_scalar = True
        return super().predict(X)
