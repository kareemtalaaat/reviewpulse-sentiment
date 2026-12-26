from pathlib import Path
from urllib.request import urlretrieve


URL = ("https://raw.githubusercontent.com/mohamedadaly/LABR/"
       "7f8a53f6dd24ccff533d6ffd6d88f0159897eeeb/data/reviews.tsv")


def main():
    path = Path("data/raw/labr-reviews.tsv")
    path.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(URL, path)
    print("Downloaded", path)


if __name__ == "__main__":
    main()
