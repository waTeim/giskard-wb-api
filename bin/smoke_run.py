#!/usr/bin/env python3
"""Create and start a small A10 smoke run through the API, for watching state
transitions in the UI: draft -> submitting -> queued -> running -> succeeded.

Credentials are a Keycloak client with service accounts enabled, taken from
GISKARD_CLIENT_ID / GISKARD_CLIENT_SECRET or prompted for. Standard library only.

    bin/smoke_run.py                 # create, pause 20 s as a draft, start
    bin/smoke_run.py --no-start      # leave it as a draft
    bin/smoke_run.py --watch         # also print each state change until it ends
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

TERMINAL = {'succeeded', 'failed', 'stopped', 'aborted'}


def request(method: str, url: str, *, token: str | None = None, body: dict | None = None, form: dict | None = None):
    headers = {}
    data = None
    if token:
        headers['authorization'] = f'Bearer {token}'
    if body is not None:
        headers['content-type'] = 'application/json'
        data = json.dumps(body).encode()
    elif form is not None:
        headers['content-type'] = 'application/x-www-form-urlencoded'
        data = urllib.parse.urlencode(form).encode()
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as res:
            return json.loads(res.read() or b'null')
    except urllib.error.HTTPError as err:
        text = err.read().decode(errors='replace')
        sys.exit(f'{method} {url} -> HTTP {err.code}: {text}')
    except urllib.error.URLError as err:
        sys.exit(f'{method} {url} failed: {err.reason}')


def get_token(issuer: str, client_id: str, client_secret: str) -> tuple[str, float]:
    res = request(
        'POST',
        f'{issuer.rstrip("/")}/protocol/openid-connect/token',
        form={'grant_type': 'client_credentials', 'client_id': client_id, 'client_secret': client_secret},
    )
    return res['access_token'], time.time() + res.get('expires_in', 300)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--api', default=os.environ.get('GISKARD_API', 'https://giskard-wb-api.wat.im'))
    p.add_argument('--issuer', default=os.environ.get('GISKARD_ISSUER', 'https://keycloak.wat.im/realms/dworks'))
    p.add_argument('--gpu', default='A10')
    p.add_argument('--sleep', type=int, default=300, help='seconds the smoke trainer runs (default 300)')
    p.add_argument('--draft-pause', type=int, default=20, help='seconds to leave it as a draft before starting')
    p.add_argument('--destination', default='r2:giskard-results/scratch/', help='results location id')
    p.add_argument('--no-start', action='store_true', help='create the draft only')
    p.add_argument('--watch', action='store_true', help='poll and print state changes until the run ends')
    args = p.parse_args()

    client_id = os.environ.get('GISKARD_CLIENT_ID') or input('Client ID: ')
    client_secret = os.environ.get('GISKARD_CLIENT_SECRET') or getpass.getpass('Client secret: ')
    creds = (args.issuer, client_id, client_secret)
    token, expires = get_token(*creds)
    print(f'got access token for client {client_id}')

    def api(method: str, path: str, body: dict | None = None):
        nonlocal token, expires
        if time.time() > expires - 30:  # Keycloak tokens last ~5 min; refresh ahead
            token, expires = get_token(*creds)
        return request(method, args.api.rstrip('/') + path, token=token, body=body)

    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    run = api(
        'POST',
        '/api/runs',
        {
            'name': f'smoke {args.gpu} {stamp}',
            'trainer': {
                'store': 'minio',
                'bucket': 'giskard-artifacts',
                'key': 'wheels/smoke/giskard_smoke-0.0.1-py3-none-any.whl',
                'entrypoint': 'giskard_smoke',
            },
            'dataset': {'store': 'minio', 'bucket': 'datasets', 'prefix': 't31/'},
            'config': {'format': 'json', 'value': {'sleep_seconds': args.sleep, 'note': 'UI transition test'}},
            'compute': {'gpuType': args.gpu, 'gpuCount': 1, 'maxRuntimeMinutes': 20},
            'destination': args.destination,
        },
    )
    run_id = run['id']
    print(f'created run {run_id} ({run["name"]})')
    print(f'  results: {run["results"]["location"]} -> {run["results"]["prefix"]}')
    if args.no_start:
        print('left as a draft (--no-start)')
        return

    print(f'starting in {args.draft_pause} s (watch it as a draft in the UI)')
    time.sleep(args.draft_pause)
    run = api('POST', f'/api/runs/{run_id}/start')
    ex = run['execution']
    print(f'{time.strftime("%H:%M:%S")} {ex["state"]}: {ex.get("message", "")}')
    if not args.watch:
        print(f'expect: submitting -> queued (provisioning, a few minutes) -> running (~{args.sleep} s) -> succeeded')
        return

    last = (ex['state'], ex.get('message'))
    while ex['state'] not in TERMINAL:
        time.sleep(10)
        ex = api('GET', f'/api/runs/{run_id}')['execution']
        now = (ex['state'], ex.get('message'))
        if now != last:
            print(f'{time.strftime("%H:%M:%S")} {ex["state"]}: {ex.get("message", "")}')
            last = now


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
