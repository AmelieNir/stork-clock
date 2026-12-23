import sys
import json
import numpy as np
import pandas as pd

# usage: python3 prep_storks.py <argos csv> storks.json
source, output = sys.argv[1], sys.argv[2]

# settings (a "bird-year" is one stork in one season, 1 July to 30 June)
MIN_FIXES = 40         # need at least this many GPS/Argos fixes
MAX_GAP_DAYS = 45      # drop bird-years with a longer gap between fixes
MIN_TRIP_KM = 1000     # must get at least this far from the summer site
SUMMER_DAYS = 45       # the first 45 days of the season define the summer site
WEST_EAST_LON = 15     # farthest autumn point west of 15 degrees E = western route

# read only the columns we need, with shorter names
names = {"timestamp": "time", "location-long": "lon", "location-lat": "lat",
         "visible": "visible", "individual-local-identifier": "bird"}
df = pd.read_csv(source, usecols=names).rename(columns=names)
df = df[df.visible & df.lat.notna()].copy()          # drop fixes the tracker marked as outliers

# season year (starts 1 July) and day of the season (0 = 1 July)
df["time"] = pd.to_datetime(df.time)
df["season"] = df.time.dt.year - (df.time.dt.month < 7)
df["day"] = (df.time - pd.to_datetime(df.season.astype(str) + "-07-01")).dt.total_seconds() / 86400

birds = []
for (bird, season), g in df.groupby(["bird", "season"]):
    g = g.sort_values("day")
    summer = g[g.day <= SUMMER_DAYS]
    if len(g) < MIN_FIXES or g.day.min() > 120 or g.day.max() < 250:
        continue                                      # too few fixes or the season is not covered
    if len(summer) < 3 or summer.lat.median() < 30:
        continue                                      # no clear summer site
    if g.day.diff().max() > MAX_GAP_DAYS:
        continue                                      # tracker went quiet for too long

    # distance in km from the summer site (haversine formula)
    lat0, lon0 = np.radians(summer.lat.median()), np.radians(summer.lon.median())
    lat, lon = np.radians(g.lat), np.radians(g.lon)
    h = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat0) * np.cos(lat) * np.sin((lon - lon0) / 2) ** 2
    g["km"] = 2 * 6371 * np.arcsin(np.sqrt(h))
    if g.km.max() < MIN_TRIP_KM:
        continue                                      # never really left

    # resample to one point every 3 days
    days = np.arange(0, 366, 3)
    days = days[(days >= g.day.min()) & (days <= g.day.max())]
    km = np.interp(days, g.day, g.km)
    lons = np.interp(days, g.day, g.lon)
    lats = np.interp(days, g.day, g.lat)

    left = days[km > 300]                             # first day more than 300 km from the summer site
    if len(left) == 0:
        continue
    autumn = g[g.day < 250]
    far_lon = autumn.loc[autumn.km.idxmax(), "lon"]   # where it was farthest from home in autumn

    birds.append({
        "id": str(bird),
        "year": int(season),
        "route": "west" if far_lon < WEST_EAST_LON else "east",
        "dep": float(left[0]),
        "maxKm": int(round(g.km.max())),
        "ref": [round(summer.lon.median(), 3), round(summer.lat.median(), 3)],
        "series": [[int(d), int(round(k))] for d, k in zip(days, km)],
        "path": [[round(x, 2), round(y, 2)] for x, y in zip(lons, lats)],
    })

with open(output, "w") as f:
    json.dump({"birds": birds}, f, separators=(",", ":"))

print("bird-years kept:", len(birds))
print("distinct birds:", len({b["id"] for b in birds}))
print("routes:", pd.Series([b["route"] for b in birds]).value_counts().to_dict())