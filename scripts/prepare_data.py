from pathlib import Path
from urllib.request import urlopen


def download_season(season: str) -> None:
    url = f"https://www.football-data.co.uk/mmz4281/{season}/E0.csv"

    project_dir = Path(__file__).resolve().parents[1]
    raw_dir = project_dir / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    destination = raw_dir / f"E0_{season}.csv"

    with urlopen(url, timeout=30) as response:
        csv_bytes = response.read()

    destination.write_bytes(csv_bytes)
    print(f"Saved {len(csv_bytes):,} bytes to {destination}")


def main():
    seasons = ['2122', '2223', '2324', '2425', '2526', '2627']

    for season in seasons:
        download_season(season)

if __name__ == "__main__":
    main()