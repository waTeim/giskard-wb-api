from pathlib import Path

import pytest
import yaml

from giskard_wb_api.config import GpuOption, StorageLocation, load_config, parse_config
from giskard_wb_api.server import main

from .conftest import TEST_CONFIG, make_config, merged

EXAMPLE = Path(__file__).parent.parent / 'config.yaml.example'


def write_config(tmp_path, doc) -> Path:
    path = tmp_path / 'config.yaml'
    path.write_text(doc if isinstance(doc, str) else yaml.safe_dump(doc, sort_keys=False))
    return path


def without_credentials() -> dict:
    minio = {k: v for k, v in TEST_CONFIG['minio'].items() if not k.endswith('_key')}
    return {**TEST_CONFIG, 'minio': minio}


def test_loads_a_yaml_file_and_applies_defaults(tmp_path):
    doc = merged(
        TEST_CONFIG,
        {
            'server': {'port': 9090},
            'oidc': {'require_at_jwt_type': True},
            'storage': {'allowed_dataset_locations': ['giskard-datasets/public', 's3://giskard-datasets/team/']},
            'skypilot': {'api_server_endpoint': 'http://skypilot.skypilot.svc:80'},
        },
    )
    config = load_config(write_config(tmp_path, doc))
    assert config.port == 9090
    assert config.host == '0.0.0.0'
    assert config.oidc.require_at_jwt_type is True
    assert config.oidc.algorithms == ('RS256', 'PS256', 'ES256')
    assert config.allowed_dataset_locations == (
        StorageLocation('giskard-datasets', 'public/', 'minio'),
        StorageLocation('giskard-datasets', 'team/', 'minio'),
    )
    assert config.gpus == (GpuOption('H100', (1, 8)), GpuOption('A10', (1,)))
    assert config.sky.api_server_endpoint == 'http://skypilot.skypilot.svc:80'
    assert config.sky.threads == 8
    # Job credentials and endpoints fall back to the server's.
    assert config.store('minio').job_secret_key == 'server-secret-key-value'
    assert config.store('minio').job_endpoint == 'https://minio.example.com'


def test_reads_credentials_from_files_in_secrets_dir(tmp_path):
    secrets = tmp_path / 'secrets'
    secrets.mkdir()
    (secrets / 'minio.access_key').write_text('file-access-key\n')
    (secrets / 'minio.secret_key').write_text('file-secret-key\n')
    (secrets / 'skypilot.service_account_token').write_text('sky_token')
    # Kubernetes Secret volumes also contain ..data and timestamped directories.
    (secrets / '..data').mkdir()
    config = load_config(write_config(tmp_path, {**without_credentials(), 'secrets_dir': 'secrets'}))
    assert config.store('minio').access_key == 'file-access-key'
    assert config.store('minio').secret_key == 'file-secret-key'
    assert config.store('minio').job_access_key == 'file-access-key'
    assert config.sky.service_account_token == 'sky_token'


def test_rejects_a_credential_given_both_inline_and_as_a_file(tmp_path):
    secrets = tmp_path / 'secrets'
    secrets.mkdir()
    (secrets / 'minio.secret_key').write_text('file-secret-key')
    with pytest.raises(ValueError, match='minio.secret_key is set both'):
        load_config(write_config(tmp_path, {**TEST_CONFIG, 'secrets_dir': str(secrets)}))


def test_rejects_a_missing_secrets_dir(tmp_path):
    with pytest.raises(ValueError, match='not a directory'):
        load_config(write_config(tmp_path, {**TEST_CONFIG, 'secrets_dir': 'nope'}))


def test_reports_every_missing_required_setting():
    with pytest.raises(ValueError) as err:
        make_config({'oidc': {'issuer': ''}, 'minio': {'secret_key': None}, 'storage': {'allowed_trainer_locations': []}})
    message = str(err.value)
    assert 'oidc.issuer' in message
    assert 'minio.secret_key: Field required' in message
    assert 'storage.allowed_trainer_locations' in message


def test_rejects_unknown_keys_so_typos_fail_at_startup():
    with pytest.raises(ValueError, match=r'oidc\.audiance: Extra inputs are not permitted'):
        make_config({'oidc': {'audiance': ['giskard']}})


@pytest.mark.parametrize(
    'override, message',
    [
        ({'server': {'port': 'eighty'}}, 'server.port'),
        ({'runs': {'gpus': {'H100': [0]}}}, 'Invalid GPU counts'),
        ({'runs': {'gpus': {'H100': []}}}, 'Invalid GPU counts'),
        ({'runs': {'gpus': None}}, 'runs.gpus: Field required'),
        ({'storage': {'results_location': 'Bad_Bucket/runs'}}, 'Invalid bucket'),
        ({'minio': {'force_path_style': 'maybe'}}, 'minio.force_path_style'),
        ({'skypilot': {'threads': 0}}, 'skypilot.threads'),
        ({'runs': {'stop_grace_seconds': -1}}, 'runs.stop_grace_seconds'),
        ({'skypilot': {'trainer_requirements': ['--index-url=https://evil']}}, 'Invalid trainer requirement'),
        ({'skypilot': {'trainer_requirements': ['torch @ https://x/t.whl']}}, 'Invalid trainer requirement'),
        ({'skypilot': {'trainer_requirements': ['torch==2.13; python_version>"3"']}}, 'Invalid trainer requirement'),
        ({'skypilot': {'torch_backend': 'cu129 --extra'}}, 'skypilot.torch_backend'),
    ],
)
def test_rejects_invalid_values(override, message):
    with pytest.raises(ValueError, match=message):
        make_config(override)


def test_rejects_unreadable_files(tmp_path):
    with pytest.raises(ValueError, match='mapping'):
        load_config(write_config(tmp_path, '- a\n- b\n'))
    with pytest.raises(ValueError, match='Cannot read'):
        load_config(tmp_path / 'missing.yaml')


def test_the_example_config_is_valid():
    config = load_config(EXAMPLE)
    assert config.store('minio').secret_key


def test_the_command_line_reports_a_bad_config(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(['--config', str(tmp_path / 'missing.yaml')])
    assert exit_info.value.code == 2
    assert 'Cannot read config file' in capsys.readouterr().err


R2_STORE = {'endpoint': 'https://acct.r2.cloudflarestorage.com', 'region': 'auto', 'access_key': 'r2-a', 'secret_key': 'r2-s'}


def test_named_stores_and_store_prefixed_locations():
    config = make_config(
        {
            'stores': {'r2': {**R2_STORE, 'job_max_mbps': 400}},
            'storage': {
                'allowed_dataset_locations': ['giskard-datasets', 'r2:giskard-datasets/expanded', 'r2:s3://other'],
                'results_location': 'r2:giskard-results/runs',
            },
        }
    )
    assert set(config.stores) == {'minio', 'r2'}
    # With the minio section and other stores, minio stays the default.
    assert config.default_store == 'minio'
    assert config.allowed_trainer_locations == (StorageLocation('giskard-artifacts', 'wheels/', 'minio'),)
    assert config.allowed_dataset_locations == (
        StorageLocation('giskard-datasets', '', 'minio'),
        StorageLocation('giskard-datasets', 'expanded/', 'r2'),
        StorageLocation('other', '', 'r2'),
    )
    assert config.results == StorageLocation('giskard-results', 'runs/', 'r2')
    r2 = config.store('r2')
    assert (r2.public_endpoint, r2.job_endpoint, r2.job_secret_key, r2.job_max_mbps) == (
        R2_STORE['endpoint'], R2_STORE['endpoint'], 'r2-s', 400
    )
    assert config.store('minio').job_max_mbps is None
    assert 'r2-s' in config.credentials() and 'server-secret-key-value' in config.credentials()


def test_works_without_the_minio_section():
    doc = {k: v for k, v in TEST_CONFIG.items() if k != 'minio'}
    config = parse_config({**doc, 'stores': {'r2': R2_STORE}})
    assert config.default_store == 'r2'
    assert config.results.store == 'r2'


@pytest.mark.parametrize(
    'override, message',
    [
        ({'stores': {'minio': R2_STORE}}, 'stores.minio: conflicts with the minio section'),
        ({'stores': {'R2': R2_STORE}}, 'Invalid store name'),
        ({'stores': {'r2': {**R2_STORE, 'job_max_mbps': 0}}}, 'stores.r2.job_max_mbps'),
        ({'storage': {'results_location': 'r2:giskard-results/runs'}}, 'unknown store "r2"'),
        ({'storage': {'default_store': 'r2'}}, 'storage.default_store: unknown store'),
    ],
)
def test_rejects_invalid_store_settings(override, message):
    with pytest.raises(ValueError, match=message):
        make_config(override)


def test_needs_a_default_store_when_several_stores_and_no_minio():
    doc = {k: v for k, v in TEST_CONFIG.items() if k != 'minio'}
    stores = {'r2': R2_STORE, 'b2': {**R2_STORE, 'region': 'us-west-004'}}
    with pytest.raises(ValueError, match='default_store: required'):
        parse_config({**doc, 'stores': stores})
    assert parse_config({**doc, 'stores': stores, 'storage': {**doc['storage'], 'default_store': 'b2'}}).default_store == 'b2'
    with pytest.raises(ValueError, match='a minio section or at least one entry in stores is required'):
        parse_config(doc)


def test_reads_named_store_credentials_from_secrets_dir(tmp_path):
    secrets = tmp_path / 'secrets'
    secrets.mkdir()
    (secrets / 'stores.r2.access_key').write_text('file-r2-access\n')
    (secrets / 'stores.r2.secret_key').write_text('file-r2-secret\n')
    (secrets / 'stores.r2.unrelated').write_text('ignored')
    r2 = {k: v for k, v in R2_STORE.items() if not k.endswith('_key')}
    config = load_config(write_config(tmp_path, {**TEST_CONFIG, 'stores': {'r2': r2}, 'secrets_dir': 'secrets'}))
    assert config.store('r2').access_key == 'file-r2-access'
    assert config.store('r2').job_secret_key == 'file-r2-secret'
    with pytest.raises(ValueError, match='stores.r2.access_key is set both'):
        load_config(write_config(tmp_path, {**TEST_CONFIG, 'stores': {'r2': R2_STORE}, 'secrets_dir': 'secrets'}))


def test_accepts_trainer_pins_and_a_fixed_torch_backend():
    config = make_config({'skypilot': {'trainer_requirements': ['torch==2.13.0', 'numpy>=2,<3'], 'torch_backend': 'cu129'}})
    assert config.sky.trainer_requirements == ('torch==2.13.0', 'numpy>=2,<3')
    assert config.sky.torch_backend == 'cu129'
    assert make_config().sky.trainer_requirements == ()
    assert make_config().sky.torch_backend == 'auto'
