from ..common.market import regression_moments, returns

H = 60


def targets(panel):
    stock, market = returns(panel), panel.market()
    _, future = regression_moments(stock, market, H, future=True)
    _, current = regression_moments(stock, market, H)
    return panel.vector(future), panel.vector(current)
