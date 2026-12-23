"""Plot theme shared by gd_ccpp.py and gd_ccpp.pt.py.
Only language-neutral values belong here; titles and labels stay in each script.
"""

# Colour of each CCPP variable.
VARIABLE_COLORS = {"AT": "#e09b00",   # yellow
                   "V": "#e4572e",    # reddish orange
                   "AP": "#9467bd",   # medium purple
                   "RH": "#257de0",   # blue
                   "PE": "#008a17"}   # green

# Series, in order of appearance.
SERIES_COLORS = ["#257de0", "#e4572e", "#008a17", "#9467bd", "#e09b00", "#666666"]

# Gradient descent algorithms.
ALGORITHM_COLORS = {"GD": "#257de0", "Mini-batch": "#008a17", "SGD": "#e4572e"}

# Correlation matrix: -1, 0 and +1.
CORRELATION_COLORS = ["#f52b2b",   # -1: red
                      "#fffa96",   #  0: light yellow
                      "#008a17"]   # +1: green
