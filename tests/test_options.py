import pytest

from .conftest import auth, make_config, make_context, valid_run

pytestmark = pytest.mark.anyio

LABELED = {
    'minio': {'label': 'On-prem MinIO'},
    'stores': {
        'r2': {
            'endpoint': 'https://acct.r2.cloudflarestorage.com',
            'region': 'auto',
            'access_key': 'r2-access',
            'secret_key': 'r2-secret',
        }
    },
    'storage': {
        'allowed_dataset_locations': [
            'giskard-datasets',
            {'location': 'r2:giskard-datasets/expanded', 'label': 'Expanded (R2)', 'description': 'T40 caches'},
        ],
        'results_location': [
            {'location': 'r2:giskard-results/runs', 'label': 'Run outputs'},
            {'location': 'giskard-results/scratch', 'label': 'Scratch (MinIO)'},
        ],
    },
    'runs': {'gpus': {'H100': [1, 8], 'A10': {'counts': [1], 'label': 'NVIDIA A10 24 GB'}}},
}


@pytest.fixture
async def ctx():
    context = make_context(LABELED)
    yield context
    await context.close()


async def test_lists_configured_options_with_labels(ctx):
    res = await ctx.client.get('/api/options', headers=auth())
    assert res.status_code == 200, res.text
    body = res.json()
    assert body['gpus'] == [
        {'type': 'H100', 'label': 'H100', 'counts': [1, 8]},
        {'type': 'A10', 'label': 'NVIDIA A10 24 GB', 'counts': [1]},
    ]
    assert body['stores'] == [
        {'name': 'minio', 'label': 'On-prem MinIO', 'default': True},
        {'name': 'r2', 'label': 'r2', 'default': False},
    ]
    assert body['datasetLocations'] == [
        {'id': 'minio:giskard-datasets/', 'label': 'minio:giskard-datasets/', 'store': 'minio', 'bucket': 'giskard-datasets', 'prefix': ''},
        {
            'id': 'r2:giskard-datasets/expanded/',
            'label': 'Expanded (R2)',
            'description': 'T40 caches',
            'store': 'r2',
            'bucket': 'giskard-datasets',
            'prefix': 'expanded/',
        },
    ]
    assert body['trainerLocations'][0]['id'] == 'minio:giskard-artifacts/wheels/'
    assert body['configLocations'][0]['bucket'] == 'giskard-artifacts'
    assert body['resultsLocations'] == [
        {'id': 'r2:giskard-results/runs/', 'label': 'Run outputs', 'store': 'r2', 'bucket': 'giskard-results', 'prefix': 'runs/', 'default': True},
        {
            'id': 'minio:giskard-results/scratch/',
            'label': 'Scratch (MinIO)',
            'store': 'minio',
            'bucket': 'giskard-results',
            'prefix': 'scratch/',
            'default': False,
        },
    ]
    assert body['limits'] == {'maxRuntimeMinutes': 600, 'maxInlineConfigBytes': 262144, 'maxConfigs': 8, 'maxAssets': 16}
    assert body['defaults'] == {'entrypoint': 'giskard_trainer'}
    # Nothing about endpoints or credentials.
    assert 'secret' not in res.text and 'endpoint' not in res.text and 'r2-access' not in res.text


async def test_options_require_authentication(ctx):
    assert (await ctx.client.get('/api/options')).status_code == 401


async def test_a_labeled_location_still_validates_run_references(ctx):
    ctx.storage.add('giskard-datasets', 'expanded/a.npy', store='r2')
    body = {**valid_run(), 'dataset': {'store': 'r2', 'bucket': 'giskard-datasets', 'prefix': 'expanded/'}}
    res = await ctx.client.post('/api/runs', headers=auth(), json=body)
    assert res.status_code == 201, res.text


@pytest.mark.parametrize(
    'overrides, message',
    [
        ({'storage': {'allowed_dataset_locations': ['giskard-datasets', 'giskard-datasets/']}}, 'listed more than once'),
        ({'storage': {'allowed_dataset_locations': [{'label': 'no location'}]}}, 'location'),
        ({'storage': {'allowed_dataset_locations': [{'location': 'giskard-datasets', 'label': ''}]}}, 'label'),
        ({'runs': {'gpus': {'A10': {'counts': [], 'label': 'x'}}}}, 'Invalid GPU counts'),
        ({'minio': {'label': 'x' * 200}}, 'minio.label'),
    ],
    ids=['duplicate-location', 'missing-location', 'empty-label', 'gpu-without-counts', 'long-store-label'],
)
def test_rejects_invalid_labels_in_the_config_file(overrides, message):
    with pytest.raises(ValueError) as err:
        make_config(overrides)
    assert message in str(err.value)


# --- destinations


async def create(ctx, **overrides):
    return await ctx.client.post('/api/runs', headers=auth(), json={**valid_run(), **overrides})


async def test_a_run_writes_to_the_default_destination_unless_it_picks_one(ctx):
    default = (await create(ctx)).json()
    assert default['results']['location'] == 'r2:giskard-results/runs/'
    assert default['results']['store'] == 'r2'

    res = await create(ctx, destination='minio:giskard-results/scratch/')
    assert res.status_code == 201, res.text
    run = res.json()
    assert 'destination' not in run
    assert run['results'] == {
        'location': 'minio:giskard-results/scratch/',
        'store': 'minio',
        'bucket': 'giskard-results',
        'prefix': f'scratch/{run["id"]}/outputs/',
    }

    # Staged inputs and the job's output location follow the destination.
    await ctx.client.post(f'/api/runs/{run["id"]}/start', headers=auth())
    await ctx.service.idle()
    envs = ctx.sky.launches[0][1]['envs']
    assert envs['GISKARD_RESULTS_BUCKET'] == 'giskard-results'
    assert envs['GISKARD_CONFIG_1_KEY'] == f'scratch/{run["id"]}/inputs/config.json'
    assert f'minio:giskard-results/scratch/{run["id"]}/inputs/config.json' in ctx.storage.objects


async def test_patch_can_change_the_destination_of_a_draft(ctx):
    run = (await create(ctx)).json()
    res = await ctx.client.patch(f'/api/runs/{run["id"]}', headers=auth(), json={'destination': 'minio:giskard-results/scratch/'})
    assert res.status_code == 200, res.text
    assert res.json()['results']['prefix'] == f'scratch/{run["id"]}/outputs/'
    assert 'destination' not in ctx.store.get(run['id'])


async def test_rejects_an_unknown_destination(ctx):
    res = await create(ctx, destination='minio:elsewhere/')
    assert res.status_code == 422
    assert res.json()['details'] == [
        'destination must be one of: r2:giskard-results/runs/, minio:giskard-results/scratch/'
    ]


# --- browsing


@pytest.fixture
async def files(ctx):
    for key in ['wheels/a-1.0-py3-none-any.whl', 'wheels/b-2.0-py3-none-any.whl', 'wheels/old/c-0.1-py3-none-any.whl']:
        ctx.storage.add('giskard-artifacts', key)
    ctx.storage.add('giskard-artifacts', 'elsewhere/secret.whl')
    for key in ['expanded/t40/a.npy', 'expanded/t40/b.npy', 'expanded/t80/a.npy', 'expanded/README']:
        ctx.storage.add('giskard-datasets', key, store='r2')
    return ctx


async def browse(ctx, **params):
    return await ctx.client.get('/api/browse', headers=auth(), params=params)


async def test_browses_one_level_of_a_location(files):
    res = await browse(files, kind='trainer', location='minio:giskard-artifacts/wheels/')
    assert res.status_code == 200, res.text
    body = res.json()
    assert body['prefix'] == 'wheels/' and body['store'] == 'minio' and body['bucket'] == 'giskard-artifacts'
    assert body['folders'] == [{'name': 'old', 'path': 'old/', 'prefix': 'wheels/old/'}]
    assert [o['key'] for o in body['objects']] == [
        'wheels/a-1.0-py3-none-any.whl',
        'wheels/b-2.0-py3-none-any.whl',
        'wheels/trainer-1.0.0-py3-none-any.whl',  # added by the test harness
    ]
    assert body['objects'][0]['name'] == 'a-1.0-py3-none-any.whl' and body['objects'][0]['size'] == 1
    assert 'nextCursor' not in body

    sub = (await browse(files, kind='trainer', location='minio:giskard-artifacts/wheels/', path='old/')).json()
    assert [o['key'] for o in sub['objects']] == ['wheels/old/c-0.1-py3-none-any.whl']


async def test_browsing_a_dataset_location_yields_usable_prefixes(files):
    body = (await browse(files, kind='dataset', location='r2:giskard-datasets/expanded/')).json()
    assert [f['prefix'] for f in body['folders']] == ['expanded/t40/', 'expanded/t80/']
    assert [o['name'] for o in body['objects']] == ['README']


async def test_browsing_pages_with_a_cursor(files):
    first = (await browse(files, kind='dataset', location='r2:giskard-datasets/expanded/', limit=2)).json()
    assert len(first['folders']) + len(first['objects']) == 2
    rest = (
        await browse(files, kind='dataset', location='r2:giskard-datasets/expanded/', limit=2, cursor=first['nextCursor'])
    ).json()
    assert [o['name'] for o in rest['objects']] + [f['name'] for f in rest['folders']] == ['t80']
    assert 'nextCursor' not in rest


@pytest.mark.parametrize(
    'params, status',
    [
        ({'kind': 'trainer', 'location': 'minio:giskard-artifacts/'}, 404),
        ({'kind': 'dataset', 'location': 'minio:giskard-artifacts/wheels/'}, 404),
        ({'kind': 'trainer', 'location': 'minio:giskard-artifacts/wheels/', 'path': '../elsewhere/'}, 400),
        ({'kind': 'trainer', 'location': 'minio:giskard-artifacts/wheels/', 'path': 'old'}, 400),
        ({'kind': 'results', 'location': 'r2:giskard-results/runs/'}, 400),
        ({'kind': 'trainer', 'location': 'minio:giskard-artifacts/wheels/', 'limit': '0'}, 400),
    ],
    ids=['not-an-approved-location', 'location-of-another-kind', 'path-traversal', 'path-without-slash', 'unknown-kind', 'bad-limit'],
)
async def test_browsing_stays_inside_approved_locations(files, params, status):
    assert (await browse(files, **params)).status_code == status


async def test_browsing_reports_storage_failures(files):
    files.storage.fail_lists = True
    res = await browse(files, kind='trainer', location='minio:giskard-artifacts/wheels/')
    assert res.status_code == 502
    assert res.json()['error'] == 'storage_unavailable'


async def test_browsing_requires_authentication(files):
    res = await files.client.get('/api/browse', params={'kind': 'trainer', 'location': 'minio:giskard-artifacts/wheels/'})
    assert res.status_code == 401
