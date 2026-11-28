#!/usr/bin/env python3
"""Creates or updates the Kubernetes Secrets giskard-wb-api uses.

    bin/create_secret.py lambda [KEY]        Lambda.ai API key for the SkyPilot API server
    bin/create_secret.py store NAME          S3 credentials for one storage (e.g. r2)

lambda: the Secret skypilot.lambdaCredentials.lambdaSecretName (default
lambda-credentials) with key api_key. The key is read from --from-file PATH, the
KEY argument ("-" reads stdin), stdin when it is not a terminal, or a prompt.

    bin/create_secret.py lambda --from-file lambda-api.key
    pass show lambda | bin/create_secret.py lambda

store: one Secret per store (default <NAME>-credentials) with keys access_key and
secret_key, or job_access_key and job_secret_key with --job. Mount it with
secrets.stores.<NAME>.existingSecret in values.yaml. The keys are read from
--from-env-file PATH (a file of KEY=VALUE lines, e.g. AWS_ACCESS_KEY_ID /
AWS_SECRET_ACCESS_KEY; environment variables are not read), two lines on stdin
(access key, then secret key), or prompts. --verify BUCKET --endpoint URL checks the keys
against the bucket before storing them.

    bin/create_secret.py store r2 --from-env-file r2.env \\
        --endpoint https://<account-id>.r2.cloudflarestorage.com --verify giskard-datasets

Keys are never taken as arguments (they would end up in shell history and `ps`).
An existing Secret is left alone unless --force is given; then it is updated in
place: only the keys written are changed, other keys and metadata are kept (so
--job --force can add job keys to the same Secret). Without
-n, the Secret goes to the kubeconfig context's namespace ("default" if the context
sets none), like kubectl. Requires `pip install kubernetes` (or `pip install -e
'.[deploy]'`); --verify also needs boto3.
"""

import argparse
import base64
import getpass
import re
import sys

from kubernetes import client, config
from kubernetes.client.rest import ApiException

IN_CLUSTER_NAMESPACE = '/var/run/secrets/kubernetes.io/serviceaccount/namespace'
STORE_NAME_RE = re.compile(r'^[a-z][a-z0-9_]{0,31}$')
# Accepted names in --from-env-file (case-insensitive), in order of preference.
ACCESS_KEY_NAMES = ('AWS_ACCESS_KEY_ID', 'ACCESS_KEY_ID', 'ACCESS_KEY', 'R2_ACCESS_KEY_ID')
SECRET_KEY_NAMES = ('AWS_SECRET_ACCESS_KEY', 'SECRET_ACCESS_KEY', 'SECRET_KEY', 'R2_SECRET_ACCESS_KEY')


def fail(msg: str) -> None:
    sys.exit(f'error: {msg}')


def check_token(what: str, value: str) -> str:
    value = value.strip()
    if not value:
        fail(f'the {what} is empty')
    if any(c.isspace() for c in value):
        fail(f'the {what} contains whitespace; expected a single token')
    return value


def read_file(path: str) -> str:
    try:
        with open(path, encoding='utf-8') as f:
            return f.read()
    except OSError as err:
        fail(f'cannot read {path}: {err.strerror}')
        raise  # unreachable


# --- lambda ---------------------------------------------------------------------------------


def read_lambda_key(args: argparse.Namespace) -> dict[str, str]:
    if args.from_file and args.key:
        fail('give the key either as an argument or with --from-file, not both')
    if args.from_file:
        key = read_file(args.from_file)
    elif args.key == '-' or (args.key is None and not sys.stdin.isatty()):
        key = sys.stdin.read()
    elif args.key is not None:
        key = args.key
    else:
        key = getpass.getpass('Lambda.ai API key: ')
    return {args.secret_key: check_token('API key', key)}


# --- store ----------------------------------------------------------------------------------


def parse_env_file(text: str) -> dict[str, str]:
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        name, sep, value = line.removeprefix('export ').partition('=')
        if sep:
            values[name.strip().upper()] = value.strip().strip('\'"')
    return values


def pick(values: dict[str, str], names: tuple[str, ...], what: str, source: str) -> str:
    for name in names:
        if values.get(name):
            return values[name]
    fail(f'no {what} in {source}; expected one of {", ".join(names)}')
    raise  # unreachable


def read_store_keys(args: argparse.Namespace) -> tuple[str, str]:
    if args.from_env_file:
        values = parse_env_file(read_file(args.from_env_file))
        source = args.from_env_file
    elif not sys.stdin.isatty():
        lines = [line for line in sys.stdin.read().splitlines() if line.strip()]
        if len(lines) != 2:
            fail('stdin must hold two lines: the access key, then the secret key')
        return check_token('access key', lines[0]), check_token('secret key', lines[1])
    else:
        access = input(f'{args.store} access key ID: ')
        secret = getpass.getpass(f'{args.store} secret access key: ')
        return check_token('access key', access), check_token('secret key', secret)
    access = pick(values, ACCESS_KEY_NAMES, 'access key', source)
    secret = pick(values, SECRET_KEY_NAMES, 'secret key', source)
    return check_token('access key', access), check_token('secret key', secret)


def verify(args: argparse.Namespace, access: str, secret: str) -> None:
    try:
        import boto3
        from botocore.config import Config
        from botocore.exceptions import BotoCoreError, ClientError
    except ImportError:
        fail('--verify needs boto3 (pip install boto3)')
    s3 = boto3.client(
        's3',
        endpoint_url=args.endpoint,
        region_name=args.region,
        aws_access_key_id=access,
        aws_secret_access_key=secret,
        config=Config(s3={'addressing_style': 'path'}, retries={'max_attempts': 2}, connect_timeout=10),
    )
    try:
        s3.list_objects_v2(Bucket=args.verify, MaxKeys=1)
    except ClientError as err:
        code = err.response.get('Error', {}).get('Code', '?')
        fail(f'the keys cannot list bucket {args.verify} at {args.endpoint}: {code}; Secret not changed')
    except BotoCoreError as err:
        fail(f'cannot reach {args.endpoint}: {err}; Secret not changed')
    print(f'Verified: the keys can list bucket {args.verify}', file=sys.stderr)


def store_data(args: argparse.Namespace) -> dict[str, str]:
    if not STORE_NAME_RE.match(args.store):
        fail(f'store name {args.store!r} must match {STORE_NAME_RE.pattern} (as in config.stores)')
    if args.verify and not args.endpoint:
        fail('--verify needs --endpoint')
    access, secret = read_store_keys(args)
    if args.verify:
        verify(args, access, secret)
    prefix = 'job_' if args.job else ''
    return {f'{prefix}access_key': access, f'{prefix}secret_key': secret}


# --- Kubernetes -----------------------------------------------------------------------------


def load_kube_config(context: str | None) -> str:
    """Loads kubeconfig (or the in-cluster config); returns the context's namespace."""
    try:
        config.load_kube_config(context=context)
    except config.ConfigException:
        if context:
            raise
        config.load_incluster_config()
        with open(IN_CLUSTER_NAMESPACE, encoding='utf-8') as f:
            return f.read().strip()
    contexts, active = config.list_kube_config_contexts()
    if context:
        active = next(c for c in contexts if c['name'] == context)
    return active.get('context', {}).get('namespace') or 'default'


def write_secret(args: argparse.Namespace, values: dict[str, str]) -> str:
    """Creates the Secret, or patches the given keys into an existing one. Returns the namespace."""
    try:
        context_namespace = load_kube_config(args.context)
    except config.ConfigException as err:
        fail(f'no Kubernetes configuration: {err}')
    namespace = args.namespace or context_namespace
    where = f'{namespace}/{args.name}'
    keys = ', '.join(values)
    data = {k: base64.b64encode(v.encode()).decode() for k, v in values.items()}
    api = client.CoreV1Api()
    body = client.V1Secret(metadata=client.V1ObjectMeta(name=args.name), type='Opaque', data=data)
    try:
        api.create_namespaced_secret(namespace, body)
        print(f'Created Secret {where} (keys {keys})')
        return namespace
    except ApiException as err:
        if err.status != 409:
            fail(f'cannot create Secret {where}: {err.status} {err.reason}')
    if not args.force:
        fail(f'Secret {where} already exists; use --force to update it')
    try:
        api.patch_namespaced_secret(args.name, namespace, {'data': data})
    except ApiException as err:
        fail(f'cannot update Secret {where}: {err.status} {err.reason}')
    print(f'Updated Secret {where} (keys {keys}; other keys unchanged)')
    return namespace


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split('\n\n')[0], epilog='Run "%(prog)s lambda -h" or "%(prog)s store -h" for details.'
    )
    common = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    common.add_argument('-n', '--namespace', help="default: the kubeconfig context's namespace")
    common.add_argument('--context', help='kubeconfig context (default: the current one)')
    common.add_argument(
        '-f', '--force', action='store_true', help='update the Secret if it exists (default: fail if it exists)'
    )
    sub = parser.add_subparsers(dest='kind', required=True, metavar='{lambda,store}')

    lam = sub.add_parser('lambda', parents=[common], help='Lambda.ai API key for the SkyPilot API server', allow_abbrev=False)
    lam.add_argument('key', nargs='?', help='the API key, or "-" to read it from stdin')
    lam.add_argument('--from-file', metavar='PATH', help='read the API key from a file')
    lam.add_argument('--name', default='lambda-credentials', help='Secret name (default: %(default)s)')
    lam.add_argument('--secret-key', default='api_key', help='key within the Secret (default: %(default)s)')

    st = sub.add_parser('store', parents=[common], help='S3 credentials for one storage (secrets.stores.<NAME>)', allow_abbrev=False)
    st.add_argument('store', metavar='NAME', help='store name, as in config.stores (or minio)')
    st.add_argument('--name', help='Secret name (default: NAME-credentials)')
    st.add_argument('--job', action='store_true', help='write job_access_key/job_secret_key (the key training jobs get)')
    st.add_argument('--from-env-file', metavar='PATH', help='read the keys from KEY=VALUE lines')
    st.add_argument('--verify', metavar='BUCKET', help='check the keys can list BUCKET first (needs --endpoint)')
    st.add_argument('--endpoint', metavar='URL', help='S3 endpoint for --verify')
    st.add_argument('--region', default='us-east-1', help='region for --verify (default: %(default)s)')

    args = parser.parse_args(argv)
    if args.kind == 'lambda':
        write_secret(args, read_lambda_key(args))
        print('If the SkyPilot API server is already running, restart it to be sure it uses the new key.', file=sys.stderr)
        return
    args.name = args.name or f'{args.store.replace("_", "-")}-credentials'
    write_secret(args, store_data(args))
    print(f'In values.yaml:\n  secrets:\n    stores:\n      {args.store}:\n        existingSecret: {args.name}', file=sys.stderr)
    if args.job:
        print(
            '        keys: {access_key: access_key, secret_key: secret_key,\n'
            '               job_access_key: job_access_key, job_secret_key: job_secret_key}',
            file=sys.stderr,
        )


if __name__ == '__main__':
    main()
