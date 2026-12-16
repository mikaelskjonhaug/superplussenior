import argparse
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from data_cleaning.clean_511 import clean_month
from data_cleaning.build_dataset import (
    TRANSIT_CACHE_VERSION,
    TRACT_MONTHLY_DIR,
    month_range,
)


ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / '.env'
ARCHIVE_DIR = ROOT / 'data/raw/511_history'
MAX_ARCHIVE_BYTES = 6 * 1024**3
DOWNLOAD_TIMEOUT_SECONDS = 90
DOWNLOAD_ATTEMPTS = 3


def read_api_key():
    for line in ENV_FILE.read_text().splitlines():
        if line.startswith('TRANSIT_511_API_KEY='):
            return line.split('=', 1)[1].strip().strip('\'"')
    raise ValueError('TRANSIT_511_API_KEY is missing from .env')


def download_month(month):
    query = urllib.parse.urlencode({
        'api_key': read_api_key(),
        'operator_id': 'RG',
        'historic': f'{month}-so',
    })
    url = 'https://api.511.org/transit/datafeeds?' + query
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    archive = ARCHIVE_DIR / f'regional_gtfs_{month}.zip'
    partial = archive.with_suffix('.zip.part')
    if archive.is_file():
        print(f'Using existing {archive.name}')
        return archive
    print(f'Downloading 511 archive for {month}')
    try:
        for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
            try:
                with urllib.request.urlopen(
                    url, timeout=DOWNLOAD_TIMEOUT_SECONDS
                ) as response, partial.open('wb') as output:
                    downloaded = 0
                    chunk = response.read(1024 * 1024)
                    while chunk:
                        downloaded += len(chunk)
                        if downloaded > MAX_ARCHIVE_BYTES:
                            raise ValueError('511 archive exceeded the 6 GB safety limit')
                        output.write(chunk)
                        chunk = response.read(1024 * 1024)
                break
            except OSError:
                partial.unlink(missing_ok=True)
                if attempt == DOWNLOAD_ATTEMPTS:
                    raise
                print(f'Retrying {month} after download attempt {attempt}')
    except (Exception, KeyboardInterrupt):
        partial.unlink(missing_ok=True)
        raise
    partial.replace(archive)
    print(f'Downloaded {archive.name}: {archive.stat().st_size / 1024**3:.2f} GB')
    return archive


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('start_month')
    parser.add_argument('end_month', nargs='?')
    parser.add_argument('--keep-archive', action='store_true')
    args = parser.parse_args()

    end_month = args.end_month or args.start_month
    for month in month_range(args.start_month, end_month):
        checkpoint = TRACT_MONTHLY_DIR / f'transit_{month}.csv'
        if checkpoint.is_file():
            saved = pd.read_csv(checkpoint, nrows=1)
            if (
                'cache_version' in saved
                and saved['cache_version'].iloc[0] == TRANSIT_CACHE_VERSION
            ):
                print(f'Skipping {month}: checkpoint already exists')
                continue
            print(f'Rebuilding {month}: cleaning definition changed')
        archive = download_month(month)
        try:
            clean_month(archive, month)
        finally:
            if not args.keep_archive and archive.exists():
                archive.unlink()
                print(f'Deleted {archive.name}')


if __name__ == '__main__':
    main()
