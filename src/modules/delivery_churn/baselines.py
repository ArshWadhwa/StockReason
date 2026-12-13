import numpy as np


def probabilities(labels, state, fit, test):
    values = np.array([(labels[fit & (state == k)].sum()+1)/((fit & (state == k)).sum()+2)
                       for k in (0, 1)])
    return {"calibrated_persistence": values[state[test].astype(int)]}
