import subprocess

import pytest

from giskard_wb_api.skypilot.task import FILEOPS_CLIENT, FILEOPS_SERVER, RUN_SCRIPT, S3_HELPER, SETUP_SCRIPT, build_task

from .conftest import make_config

config = make_config({'skypilot': {'region': 'us-east-1'}})

run = {
    'id': 'run-1',
    'trainer': {'bucket': 'giskard-artifacts', 'key': 'wheels/$(touch pwned)-1.0-py3-none-any.whl', 'entrypoint': 'trainer'},
    'dataset': {'bucket': 'giskard-datasets', 'key': 'a/`id`.csv'},
    'compute': {'gpuType': 'A10', 'gpuCount': 1},
    'results': {'bucket': 'giskard-results', 'prefix': 'runs/run-1/outputs/'},
}


def test_keeps_the_scripts_constant_and_passes_run_values_only_as_environment_variables():
    _name, task = build_task(config, run, [{'bucket': 'giskard-artifacts', 'key': 'configs/c.yaml'}])
    assert task['setup'] == SETUP_SCRIPT
    assert task['run'] == RUN_SCRIPT
    assert task['resources'] == {'infra': 'lambda/us-east-1', 'accelerators': 'A10:1', 'disk_size': 256}
    assert task['envs'] | {
        'GISKARD_TRAINER_KEY': 'wheels/$(touch pwned)-1.0-py3-none-any.whl',
        'GISKARD_DATASET_KIND': 'object',
        'GISKARD_CONFIG_COUNT': '1',
        'GISKARD_CONFIG_1_FILE': '1-c.yaml',
        'GISKARD_MAX_RUNTIME_SECONDS': str(600 * 60),
    } == task['envs']


@pytest.mark.parametrize('script', [SETUP_SCRIPT, RUN_SCRIPT], ids=['setup', 'run'])
def test_produces_syntactically_valid_bash(script):
    subprocess.run(['bash', '-n'], input=script, text=True, check=True)


def test_passes_only_the_stores_a_run_uses_with_their_bandwidth_caps():
    multi = make_config(
        {
            'minio': {'job_max_mbps': 400},
            'stores': {
                'r2': {'endpoint': 'https://acct.r2.cloudflarestorage.com', 'region': 'auto', 'access_key': 'a', 'secret_key': 's'},
                'unused': {'endpoint': 'https://unused.example.com', 'access_key': 'u', 'secret_key': 'u-secret'},
            },
        }
    )
    r2_run = {**run, 'dataset': {'store': 'r2', 'bucket': 'giskard-datasets', 'prefix': 't40/'}}
    _name, task = build_task(multi, r2_run, [{'store': 'minio', 'bucket': 'giskard-artifacts', 'key': 'configs/c.json'}])
    envs = task['envs']
    assert envs['GISKARD_DATASET_STORE'] == 'r2'
    assert envs['GISKARD_TRAINER_STORE'] == envs['GISKARD_RESULTS_STORE'] == 'minio'  # no store recorded = default
    assert envs['GISKARD_S3_MINIO_MAX_BYTES_PER_SECOND'] == str(400_000_000 // 8)
    assert 'GISKARD_S3_R2_MAX_BYTES_PER_SECOND' not in envs
    assert not any('UNUSED' in k for k in [*envs, *task['secrets']])
    assert task['secrets']['GISKARD_S3_R2_SECRET_KEY'] == 's'


def test_the_storage_helper_is_valid_python():
    compile(S3_HELPER, 's3.py', 'exec')


def test_passes_configs_in_order_with_their_own_stores():
    multi = make_config(
        {'stores': {'r2': {'endpoint': 'https://acct.r2.cloudflarestorage.com', 'region': 'auto', 'access_key': 'a', 'secret_key': 's'}}}
    )
    configs = [
        {'store': 'minio', 'bucket': 'giskard-artifacts', 'key': 'configs/baseline.yaml'},
        {'store': 'r2', 'bucket': 'giskard-results', 'key': 'runs/run-1/inputs/config-2.yaml'},
        {'bucket': 'giskard-artifacts', 'key': 'configs/odd name$(x).json'},
    ]
    _name, task = build_task(multi, run, configs)
    envs = task['envs']
    assert envs['GISKARD_CONFIG_COUNT'] == '3'
    assert [envs[f'GISKARD_CONFIG_{i}_FILE'] for i in (1, 2, 3)] == ['1-baseline.yaml', '2-config-2.yaml', '3-odd_name__x_.json']
    assert [envs[f'GISKARD_CONFIG_{i}_STORE'] for i in (1, 2, 3)] == ['minio', 'r2', 'minio']
    assert envs['GISKARD_CONFIG_2_KEY'] == 'runs/run-1/inputs/config-2.yaml'
    # A store used only by a config still gets its endpoint and keys.
    assert envs['GISKARD_S3_R2_ENDPOINT'] == 'https://acct.r2.cloudflarestorage.com'
    assert task['secrets']['GISKARD_S3_R2_ACCESS_KEY'] == 'a'


def test_run_script_passes_each_config_as_a_repeated_flag(tmp_path):
    """Runs the config loop of the job script with a stub helper and trainer."""
    loop = RUN_SCRIPT[RUN_SCRIPT.index('mkdir -p "$W/configs"'):RUN_SCRIPT.index('PID=$!')]
    loop = loop.replace(' &\n', '\n')
    script = f'''set -uo pipefail
W={tmp_path}; S3={tmp_path}/s3.py
python() {{ if [ "$1" = "$S3" ]; then echo "get $3:$4/$5 -> $6" >> {tmp_path}/gets; touch "$6"; else shift 2; echo "$*" > {tmp_path}/argv; echo "${{GISKARD_RESULTS_STORE-unset}}" > {tmp_path}/results_store; fi; }}
TRAINER_ARGS=(--dataset "$GISKARD_DATASET_DIR")
{loop}'''
    env = {
        'PATH': '/usr/bin:/bin', 'GISKARD_ENTRYPOINT': 'giskard_trainer', 'GISKARD_RESULTS_STORE': 'r2', 'GISKARD_DATASET_DIR': 'D', 'GISKARD_OUTPUT_DIR': 'O',
        'GISKARD_ASSET_COUNT': '1',
        'GISKARD_ASSET_1_STORE': 'minio', 'GISKARD_ASSET_1_BUCKET': 'b1', 'GISKARD_ASSET_1_KEY': 'k/regime-map.json', 'GISKARD_ASSET_1_FILE': 'regime-map.json',
        'GISKARD_CONFIG_COUNT': '2',
        'GISKARD_CONFIG_1_STORE': 'minio', 'GISKARD_CONFIG_1_BUCKET': 'b1', 'GISKARD_CONFIG_1_KEY': 'k/base.yaml', 'GISKARD_CONFIG_1_FILE': '1-base.yaml',
        'GISKARD_CONFIG_2_STORE': 'r2', 'GISKARD_CONFIG_2_BUCKET': 'b2', 'GISKARD_CONFIG_2_KEY': 'k/exp.yaml', 'GISKARD_CONFIG_2_FILE': '2-exp.yaml',
    }
    subprocess.run(['bash', '-c', script], env=env, check=True)
    assert (tmp_path / 'argv').read_text().split() == [
        '--dataset', 'D', '--config', f'{tmp_path}/configs/1-base.yaml', '--config', f'{tmp_path}/configs/2-exp.yaml', '--output', 'O'
    ]
    # giskard_trainer 0.7.1+ would take a non-empty value as its --results-store.
    assert (tmp_path / 'results_store').read_text() == '\n'
    assert (tmp_path / 'gets').read_text().splitlines() == [
        f'get minio:b1/k/regime-map.json -> {tmp_path}/configs/regime-map.json',
        f'get minio:b1/k/base.yaml -> {tmp_path}/configs/1-base.yaml', f'get r2:b2/k/exp.yaml -> {tmp_path}/configs/2-exp.yaml'
    ]


@pytest.mark.parametrize(
    ('requires', 'expected'),
    [(None, 'system'), ('>=3.8', 'system'), ('>=99', '>=99'), ('>=3.11,<3.12', '3.11'), ('>=3.13', '3.13')],
)
def test_setup_picks_the_trainer_python_from_the_wheel_metadata(tmp_path, requires, expected):
    import platform
    import re
    import sys
    import zipfile

    pick = re.search(r"<<'GISKARD_PICK_PYTHON'\n(.*?)\nGISKARD_PICK_PYTHON", SETUP_SCRIPT, re.S).group(1)
    wheel = tmp_path / 't-1-py3-none-any.whl'
    with zipfile.ZipFile(wheel, 'w') as z:
        z.writestr('t-1.dist-info/METADATA', 'Metadata-Version: 2.1\nName: t\n' + (f'Requires-Python: {requires}\n' if requires else ''))
    out = subprocess.run([sys.executable, '-c', pick, str(wheel)], capture_output=True, text=True, check=True).stdout.strip()
    if expected.startswith('3.') and platform.python_version().startswith(expected):
        expected = 'system'  # the test interpreter itself satisfies it
    assert out == expected


def test_passes_assets_under_their_own_names():
    _name, task = build_task(
        config, run, [{'bucket': 'giskard-artifacts', 'key': 'configs/c.yaml'}],
        [{'store': 'minio', 'bucket': 'giskard-artifacts', 'key': 'configs/regime-map-40a.json'}],
    )
    envs = task['envs']
    assert envs['GISKARD_ASSET_COUNT'] == '1'
    assert envs['GISKARD_ASSET_1_FILE'] == 'regime-map-40a.json'
    assert envs['GISKARD_ASSET_1_KEY'] == 'configs/regime-map-40a.json'
    assert build_task(config, run, [{'bucket': 'giskard-artifacts', 'key': 'configs/c.yaml'}])[1]['envs']['GISKARD_ASSET_COUNT'] == '0'


def test_passes_trainer_pins_and_torch_backend():
    _, task = build_task(config, run, [{'bucket': 'giskard-artifacts', 'key': 'configs/c.yaml'}])
    assert task['envs']['GISKARD_TORCH_BACKEND'] == 'auto'
    assert task['envs']['GISKARD_TRAINER_REQUIREMENTS'] == ''
    pinned = make_config({'skypilot': {'trainer_requirements': ['torch==2.13.0', 'numpy>=2,<3'], 'torch_backend': 'cu129'}})
    _, task = build_task(pinned, run, [{'bucket': 'giskard-artifacts', 'key': 'configs/c.yaml'}])
    assert task['envs']['GISKARD_TORCH_BACKEND'] == 'cu129'
    assert task['envs']['GISKARD_TRAINER_REQUIREMENTS'] == 'torch==2.13.0;numpy>=2,<3'


@pytest.mark.parametrize('pins, expected', [('', ['boto3>=1.36', 'W']), ('torch==2.13.0;numpy>=2,<3', ['boto3>=1.36', 'W', 'torch==2.13.0', 'numpy>=2,<3'])])
def test_setup_installs_the_wheel_with_the_pins(tmp_path, pins, expected):
    start = SETUP_SCRIPT.index('EXTRA=()')
    end = SETUP_SCRIPT.index('\n', SETUP_SCRIPT.index('"${INSTALL[@]}"', start))
    snippet = SETUP_SCRIPT[start:end]
    script = 'set -euo pipefail\nWHEEL=W\ninstall() { printf "%s\\n" "$@"; }\nINSTALL=(install)\n' + snippet
    out = subprocess.run(['bash', '-c', script], env={'GISKARD_TRAINER_REQUIREMENTS': pins, 'PATH': '/usr/bin:/bin'},
                         capture_output=True, text=True, check=True).stdout.splitlines()
    assert [line for line in out if not line.startswith('[giskard]')] == expected


FAKE_HELPER = r'''
import sys
op, *args = sys.argv[2:]
if op == "echo":
    print(" ".join(args))
elif op == "cat":
    sys.stdout.buffer.write(sys.stdin.buffer.read())
elif op == "fail":
    print("to stderr", file=sys.stderr)
    sys.exit(3)
elif op == "message":
    sys.exit("helper refused")
elif op == "raise":
    raise RuntimeError("boom")
'''


def _file_ops(tmp_path, socket_path):
    import sys

    helper = tmp_path / 's3.py'
    helper.write_text(FAKE_HELPER)
    client = tmp_path / 'client.py'
    client.write_text(FILEOPS_CLIENT)

    def call(*args, stdin=b''):
        return subprocess.run(
            [sys.executable, '-I', '-S', str(client), str(socket_path), sys.executable, str(helper), *args],
            input=stdin, capture_output=True, timeout=30,
        )

    return helper, call


def _results(call):
    big = bytes(range(256)) * 40_000  # 10 MB through the caller's own pipes
    return [
        call('echo', 'a b', 'c'), call('cat', stdin=big), call('fail'), call('message'), call('raise'),
    ], big


def _check(results, big):
    echo, cat, fail, message, boom = results
    assert (echo.returncode, echo.stdout) == (0, b'a b c\n')
    assert cat.returncode == 0 and cat.stdout == big
    assert (fail.returncode, fail.stdout, fail.stderr) == (3, b'', b'to stderr\n')
    assert (message.returncode, message.stderr) == (1, b'helper refused\n')
    assert boom.returncode == 1 and b'RuntimeError: boom' in boom.stderr


def test_the_file_ops_server_runs_each_call_on_the_callers_streams(tmp_path):
    import sys
    import time

    sock = tmp_path / 'file-ops.sock'
    helper, call = _file_ops(tmp_path, sock)
    server_file = tmp_path / 'server.py'
    server_file.write_text(FILEOPS_SERVER)
    server = subprocess.Popen([sys.executable, str(server_file), str(helper), str(sock)], stderr=subprocess.PIPE)
    try:
        deadline = time.time() + 30
        while not sock.exists():
            assert server.poll() is None and time.time() < deadline, server.stderr.read()
            time.sleep(0.05)
        results, big = _results(call)
        _check(results, big)
        assert server.poll() is None  # still serving after a failing call
    finally:
        server.kill()


def test_the_file_ops_client_runs_the_helper_itself_without_a_server(tmp_path):
    _helper, call = _file_ops(tmp_path, tmp_path / 'absent.sock')
    results, big = _results(call)
    _check(results, big)
