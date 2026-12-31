import numpy as np
import pandas as pd
from portafolio.statistics.returns import calculate_returns


def test_simple_and_log_returns():
    prices = pd.DataFrame({"A": [100.0, 110.0, 121.0]})
    simple = calculate_returns(prices, "simple")
    log = calculate_returns(prices, "log")
    assert np.isclose(simple.iloc[0, 0], 0.10)
    assert np.isclose(log.iloc[0, 0], np.log(1.1))
