#!/usr/bin/env python3
"""Get an API access token from Keycloak with the client credentials grant.

The client needs service accounts enabled. Its ID and secret come from
GISKARD_CLIENT_ID / GISKARD_CLIENT_SECRET, or are prompted for (the secret
without echo). The token is written (mode 0600) to --out, or to a new,
randomly named token-*.jwt in the current directory, whose path is printed.
`--out -` prints the token itself.

    bin/get_token.py                     # -> ./token-k3j9x2.jwt
    bin/get_token.py --out /path/to/token
    TOKEN=$(bin/get_token.py --out -)
"""

from __future__ import annotations

import argparse
import base64
import getpass
import json
import os
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--issuer', default=os.environ.get('GISKARD_ISSUER', 'https://keycloak.wat.im/realms/dworks'))
    p.add_argument('--out', help="file to write the token to; '-' prints it (default: ./token-*.jwt)")
    args = p.parse_args()

    client_id = os.environ.get('GISKARD_CLIENT_ID') or input('Client ID: ')
    client_secret = os.environ.get('GISKARD_CLIENT_SECRET') or getpass.getpass('Client secret: ')

    req = urllib.request.Request(
        f'{args.issuer.rstrip("/")}/protocol/openid-connect/token',
        data=urllib.parse.urlencode(
            {'grant_type': 'client_credentials', 'client_id': client_id, 'client_secret': client_secret}
        ).encode(),
        headers={'content-type': 'application/x-www-form-urlencoded'},
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as res:
            body = json.load(res)
    except urllib.error.HTTPError as err:
        sys.exit(f'token request failed: HTTP {err.code}: {err.read().decode(errors="replace")}')
    except urllib.error.URLError as err:
        sys.exit(f'token request failed: {err.reason}')

    token = body['access_token']
    claims = json.loads(base64.urlsafe_b64decode(token.split('.')[1] + '=='))
    print(
        f'token for {claims.get("preferred_username", claims.get("sub"))}, aud={claims.get("aud")}, '
        f'expires in {body.get("expires_in")} s',
        file=sys.stderr,
    )

    if args.out == '-':
        print(token)
        return
    if args.out:
        fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        path = args.out
    else:
        fd, path = tempfile.mkstemp(prefix='token-', suffix='.jwt', dir='.')  # created 0600
    with os.fdopen(fd, 'w') as f:
        f.write(token + '\n')
    print(path if args.out else os.path.relpath(path))


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
