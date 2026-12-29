"""NBA win predictor.
Install: pip install nba_api pandas scikit-learn
Run:     python nba_win_model.py
"""
import os
import time

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2015, 2026)]  # 2015-16 to 2025-26
TEST_SEASONS = SEASONS[-2:]
CACHE = "games.csv"
FEATURES = ["diff_win_rate", "diff_point_margin", "diff_rest"]


def download():
    """One row per team per game. Saved to disk so you only download once."""
    if os.path.exists(CACHE):
        return pd.read_csv(CACHE, dtype={"GAME_ID": str})
    from nba_api.stats.endpoints import leaguegamelog
    frames = []
    for season in SEASONS:
        print("Downloading", season)
        df = leaguegamelog.LeagueGameLog(season=season, timeout=60).get_data_frames()[0]
        df["SEASON"] = season
        frames.append(df)
        time.sleep(1)  # be polite to the server
    games = pd.concat(frames, ignore_index=True)
    games.to_csv(CACHE, index=False)
    return games


def add_features(games):
    """Each feature uses only games played BEFORE the current one."""
    g = games.copy()
    g["GAME_DATE"] = pd.to_datetime(g["GAME_DATE"])
    g = g.sort_values(["TEAM_ID", "GAME_DATE"])
    g["win"] = (g["WL"] == "W").astype(int)
    g["home"] = g["MATCHUP"].str.contains("vs.", regex=False)

    team = g.groupby(["TEAM_ID", "SEASON"])
    for source, name in [("win", "win_rate"), ("PLUS_MINUS", "point_margin")]:
        # shift(1) hides the current game from its own features
        g[name] = team[source].transform(lambda s: s.shift(1).rolling(10, min_periods=5).mean())
    g["rest"] = team["GAME_DATE"].diff().dt.days.clip(upper=5)
    return g


def make_matchups(g):
    """One row per game: home team minus away team."""
    cols = ["GAME_ID", "GAME_DATE", "SEASON", "win", "win_rate", "point_margin", "rest"]
    home = g[g["home"]][cols]
    away = g[~g["home"]][["GAME_ID", "win_rate", "point_margin", "rest"]]
    m = home.merge(away, on="GAME_ID", suffixes=("_home", "_away"))
    for name in ["win_rate", "point_margin", "rest"]:
        m["diff_" + name] = m[name + "_home"] - m[name + "_away"]
    return m.dropna(subset=FEATURES).sort_values("GAME_DATE")


def main():
    data = make_matchups(add_features(download()))
    train = data[~data["SEASON"].isin(TEST_SEASONS)]
    test = data[data["SEASON"].isin(TEST_SEASONS)]

    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(train[FEATURES], train["win"])
    prob = model.predict_proba(test[FEATURES])[:, 1]

    print(f"\nTrain games: {len(train)}   Test games: {len(test)}")
    print(f"Baseline (home always wins): {test['win'].mean():.3f}")
    print(f"Model accuracy:              {accuracy_score(test['win'], prob > 0.5):.3f}")
    print(f"Model log loss:              {log_loss(test['win'], prob):.3f}")
    print(dict(zip(FEATURES, model[-1].coef_[0].round(3))))


if __name__ == "__main__":
    main()
