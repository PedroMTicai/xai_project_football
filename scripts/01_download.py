"""Step 1 - download (and cache) the shot events of every selected StatsBomb Open Data match.

Re-running is safe: already cached matches are skipped.
Usage: python scripts/01_download.py [--shard K/N]
  --shard K/N  only download matches whose position in the list is K modulo N, so N processes
               can download disjoint subsets in parallel (e.g. 0/4, 1/4, 2/4, 3/4).
"""
import argparse
import logging
import warnings

from statsbombpy import sb

from xgxai.config import DATA_RAW
from xgxai.data import download_shots, select_matches

warnings.filterwarnings("ignore")  # statsbombpy warns that no API credentials are set
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", default="0/1", help="K/N: download every N-th match from K")
    k, n = (int(v) for v in parser.parse_args().shard.split("/"))

    matches = select_matches(sb.competitions(), lambda c, s: sb.matches(competition_id=c, season_id=s))
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    if k == 0:
        matches.to_parquet(DATA_RAW / "matches.parquet", index=False)
        print(matches.groupby(["competition", "season"]).size().to_string())
    logging.info("%d matches selected (shard %d/%d)", len(matches), k, n)

    shots_dir = DATA_RAW / "shots"
    ids = matches["match_id"].iloc[k::n]
    done = download_shots(ids, shots_dir, lambda m: sb.events(match_id=m))
    cached = len(list(shots_dir.glob("*.parquet")))
    logging.info("downloaded %d new matches; %d/%d cached", len(done), cached, len(matches))


if __name__ == "__main__":
    main()
