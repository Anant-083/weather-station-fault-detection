"""Look for a neighbour station and show what happens at each step.

Run from the project root:
    python src/find_station.py
"""

import re

import numpy as np
import pandas as pd

from strongest import BASE, CACHE, HOME, HOME_ID, fetch, hourly_from


def stations(text):
    """Works whether the station name comes before or after the coordinates."""
    found = []
    for line in text.splitlines():
        match = re.match(r'\s*"?([A-Z]{2}[A-Z0-9\-]{9})(?![A-Z0-9\-])(.*)', line)
        if not match or match[1] == HOME_ID:
            continue
        numbers = re.findall(r"-?\d+\.\d+", match[2])
        if len(numbers) < 2:
            continue
        lat, lon = float(numbers[0]), float(numbers[1])
        km = 111 * np.hypot(lat - HOME[0], (lon - HOME[1]) * np.cos(np.radians(HOME[0])))
        if km <= 300:
            found.append((km, match[1]))
    return sorted(found)


def main():
    text = fetch(f"{BASE}/doc/ghcnh-station-list.csv")
    print("First lines of the list:", *text.splitlines()[:3], sep="\n")
    near = stations(text)
    print(f"\n{len(near)} stations within 300 km")
    for km, station in near[:40]:
        try:
            years = [hourly_from(fetch(f"{BASE}/access/by-year/{y}/psv/GHCNh_{station}_{y}.psv"))
                     for y in (2023, 2024, 2025)]
        except Exception as error:
            print(f"{station} {km:.0f} km: {error}")
            continue
        counts = [int(part["temperature"].count()) for part in years]
        print(f"{station} {km:.0f} km: temperature hours per year {counts}")
        if min(counts) >= 4000:
            pd.concat(years).to_csv(CACHE)
            print("\nSaved. Now run: python src/strongest.py")
            return
    print("\nNo station has 4000 hours in every year")


if __name__ == "__main__":
    main()
