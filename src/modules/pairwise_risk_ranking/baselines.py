from ..common.har_rv import fit_har
from ..common.market import trailing_vol


def forecasts(panel, har_x, y, fit):
    return {"vol20": trailing_vol(panel, 20), "vol60": trailing_vol(panel, 60),
            "har_rv": fit_har(har_x, y, fit)}
