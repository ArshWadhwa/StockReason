"""Bounded, unauthenticated reads of the authorized StockReason sources."""
from datetime import date, datetime
from zoneinfo import ZoneInfo
from urllib.error import HTTPError, URLError
from hashlib import sha256
import json
import re
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

HF = 'https://huggingface.co'
DATASET = 'tejhq/indian-markets'
STATUS = 'https://api.tejhq.dev/v1/status'
INDEX = 'https://raw.githubusercontent.com/aswinv90/indian-market-historical-data/main/data/INDICES/'
INDEX_FILES = ('NIFTY_50.parquet', 'INDIA_VIX.parquet')
CDN_HOSTS = frozenset({'us.aws.cdn.hf.co'})
REVISION = re.compile(r'^[0-9a-f]{40}$')
MAX_DOWNLOAD = 120 * 1024 * 1024


def market_paths(year):
    return (
        f'nse/year={year}/nse_{year}.parquet',
        f'prices_adjusted/nse_{year}.parquet',
        f'delivery/nse/year={year}/nse_{year}.parquet',
        f'actions/nse_{year}.parquet',
        'symbol_history/nse.parquet',
    )


class SourceError(Exception):
    """A required upstream source cannot supply verified bytes."""


class Redirects(HTTPRedirectHandler):
    def __init__(self, allow_dataset_cdn):
        self.allow_dataset_cdn = allow_dataset_cdn

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        dest = urlsplit(newurl)
        if (
            not self.allow_dataset_cdn
            or dest.scheme != 'https'
            or dest.netloc not in CDN_HOSTS
            or not dest.query
        ):
            raise SourceError('An upstream redirected outside the authorized download route.')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class PublicSources:
    def __init__(self, pause=2.0):
        self.pause = pause
        self.last = 0.0

    def _open(self, url, allow_dataset_cdn=False):
        time.sleep(max(0, self.pause - (time.monotonic() - self.last)))
        self.last = time.monotonic()
        opener = build_opener(Redirects(allow_dataset_cdn))
        request = Request(url, headers={'User-Agent': 'StockReason research refresh (public end-of-day data)'})
        for attempt in range(3):
            try:
                return opener.open(request, timeout=35)
            except HTTPError as exc:
                if exc.code not in {500, 502, 503, 504} or attempt == 2:
                    raise SourceError(f'Provider returned HTTP {exc.code}.') from None
            except (URLError, TimeoutError):
                if attempt == 2:
                    raise SourceError('Provider unreachable after three attempts.') from None
            time.sleep(2 ** (attempt + 1))
            self.last = time.monotonic()

    def _json(self, url):
        with self._open(url) as response:
            data = response.read(2 * 1024 * 1024 + 1)
        if len(data) > 2 * 1024 * 1024:
            raise SourceError('Unexpected upstream metadata size.')
        return json.loads(data)

    def discover(self):
        status = self._json(STATUS)
        info = self._json(f'{HF}/api/datasets/{DATASET}')
        latest = date.fromisoformat(status['trading_date'])
        if status.get('stage') != 'derived' or latest > datetime.now(ZoneInfo('Asia/Kolkata')).date():
            raise SourceError('Provider has not confirmed a completed session.')
        revision = info['sha']
        if not REVISION.fullmatch(revision) or info.get('id') != DATASET:
            raise SourceError('Upstream dataset metadata did not identify the requested repository and revision.')
        files = self._json(f'{HF}/api/datasets/{DATASET}/tree/{revision}?recursive=true')
        return {'status': status, 'date': latest, 'revision': revision, 'commit_time': info['lastModified'],
                'files': {item['path']:item for item in files if item.get('type')=='file'}}

    def _file(self, url, dest, expected=None, allow_dataset_cdn=False):
        dest.parent.mkdir(parents=True, exist_ok=True)
        limit = expected['size'] if expected else MAX_DOWNLOAD
        if limit <= 0 or limit > MAX_DOWNLOAD:
            raise SourceError(f'Invalid size for {dest.name}.')
        size = 0
        digest = sha256()
        temporary = dest.with_suffix(dest.suffix+'.part')
        try:
            with self._open(url, allow_dataset_cdn) as response, temporary.open('xb') as stream:
                while block := response.read(1024 * 1024):
                    size += len(block)
                    if size > limit:
                        raise SourceError(f'Response exceeded expected size for {dest.name}.')
                    stream.write(block)
                    digest.update(block)
            sha = digest.hexdigest()
            if expected and (sha != expected['lfs']['oid'] or size != expected['size']):
                raise SourceError(f'Revision-pinned byte check failed for {dest.name}.')
            # A run directory is new. Use a no-clobber link before removing the temporary file.
            dest.hardlink_to(temporary)
            return {'source':url, 'sha256':sha, 'size':size}
        finally:
            temporary.unlink(missing_ok=True)

    def stage(self, discovered, destination, first_year):
        result = {}
        years = range(first_year, discovered['date'].year+1)
        files = sorted({name for year in years for name in market_paths(year)})
        for name in files:
            expected = discovered['files'].get(name)
            if not expected or 'lfs' not in expected:
                raise SourceError(f'Missing published LFS metadata for {name}.')
            url = f'{HF}/datasets/{DATASET}/resolve/{discovered["revision"]}/{name}'
            result[name] = self._file(url,destination/name,expected,allow_dataset_cdn=True)
        for name in INDEX_FILES:
            path=f'indices/{name}'
            result[path]=self._file(INDEX+name,destination/path)
        return result
