# NBA Game Win Predictor

Predicts whether the home team will win an NBA game, using only information available before tip-off.

## Data
NBA regular season games from 2015-16 to 2025-26, downloaded with `nba_api`.

## Method
- **Features** (home team minus away team): win rate and average point margin over the last 10 games, and days of rest
- **Model:** logistic regression
- **Testing:** trained on 2015-16 to 2023-24, tested on 2024-25 and 2025-26

## Results (2,294 test games)
| Approach | Accuracy |
|---|---|
| Always pick the home team | 55.1% |
| Logistic regression | 65.1% |

Model log loss: 0.616

## Finding
Home teams won about 58-59% of games from 2015-16 to 2018-19, and about 54-55% in most seasons since.

![Home win rate by season](home_win_rate.png)

## Limitations
- Does not account for injuries or player line-ups
- Recent form does not consider how strong the opponents were
- Each team's first few games of a season are skipped

## How to run
```
pip install nba_api pandas scikit-learn matplotlib
python nba_win_model.py
python explore.py
```
