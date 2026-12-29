import pandas as pd

games = pd.read_csv("games.csv")
home = games[games["MATCHUP"].str.contains("vs.", regex=False)]

win_rate = (home["WL"] == "W").groupby(home["SEASON"]).mean()
print(win_rate.round(3))

import matplotlib.pyplot as plt

win_rate.plot(marker="o", title="NBA home win rate by season")
plt.ylabel("Share of games won by home team")
plt.xticks(range(len(win_rate)), win_rate.index, rotation=45)
plt.tight_layout()
plt.savefig("home_win_rate.png")
plt.show()