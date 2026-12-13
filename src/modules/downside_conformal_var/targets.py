from ..common.market import endpoint

H = 21


def targets(panel):
    return panel.vector(endpoint(panel, H))
