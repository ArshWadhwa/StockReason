import numpy as np
from ..common.data_loader import forward, trailing

H = 21


def targets(panel):
    delivery = panel.matrix("delivery_pct")
    delivery[(delivery <= 0) | (delivery > 100)] = np.nan
    return panel.vector(forward(delivery, H)), panel.vector(trailing(delivery, 20))
