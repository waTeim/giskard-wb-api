import json

import pytest

from giskard_wb_api.runs import workspace as ws
from giskard_wb_api.skypilot.client import SkyJob

from .conftest import auth, valid_run

pytestmark = pytest.mark.anyio

HEADERS = auth()
WHEEL = 'wheels/giskard_trainer-0.7.1-py3-none-any.whl'
OLD_WHEEL = 'wheels/giskard_trainer-0.6.1-py3-none-any.whl'
FP = 'a86c' * 16
ENV = {'torch': '2.13.0', 'numpy': '2.1.0', 'backend': 'cuda', 'cuda': '12.9'}


async def call(ctx, method, url, payload=None):
    return await ctx.client.request(method, url, headers=HEADERS, json=payload)


async def create(ctx, wheel=WHEEL, **overrides):
    ctx.storage.add('giskard-artifacts', wheel)
    ctx.storage.add('giskard-datasets', 'reviews/trainer-artifacts.json', '{}')
    body = {
        **valid_run(),
        'trainer': {'bucket': 'giskard-artifacts', 'key': wheel, 'entrypoint': 'giskard_trainer'},
        'config': {'format': 'yaml', 'value': 'branches:\n  jepa:\n    epochs: 4\n'},
        **overrides,
    }
    res = await call(ctx, 'POST', '/api/runs', body)
    assert res.status_code == 201, res.text
    return res.json()


async def start(ctx, run):
    assert (await call(ctx, 'POST', f'/api/runs/{run["id"]}/start')).status_code == 202, run
    await ctx.service.idle()
    return ctx.store.get(run['id']), ctx.sky.launches[-1][1]['envs']


async def finish(ctx, run, status='SUCCEEDED'):
    job = ctx.store.get(run['id'])['execution']['skyJobId']
    ctx.sky.jobs[job] = SkyJob(job, status=status, end_at=1_800_000_000)
    await ctx.service.refresh_runs([run['id']])
    await ctx.service.idle()
    return ctx.store.get(run['id'])


def checkpoints(label, epochs, *, freeze=None):
    folder = f'branches/{label}_jepa_k6.refresh_checkpoints/'
    names = [f'jepa.resume_epoch_{e:04d}.ckpt' for e in epochs] + ['jepa.resume.latest.ckpt']
    if freeze:
        names.append(f'jepa.taxonomy_selected_epoch_{freeze:04d}.ckpt')
    return [folder + n for n in names]


def publish(ctx, run, files, *, clade=None, parent=None, depth=0, caches=None, lineages=()):
    """Writes the provenance.json the trainer publishes; `files` maps path -> origin run
    id (None for the base dataset)."""
    entries = {
        path: {'size': 10, 'sha256': '0' * 64,
               'from': {'run': origin} if origin else {'base': 'minio:giskard-datasets/reviews'}}
        for path, origin in files.items()
    }
    provenance = {
        'version': 1, 'runId': run['id'], 'clade': clade or run['id'], 'parent': parent, 'depth': depth,
        'datasetFingerprint': FP, 'base': 'minio:giskard-datasets/reviews',
        'cache': f'minio:giskard-results/cache/{FP}', 'results': 'minio:giskard-results',
        'files': entries, 'environment': ENV, 'anchorEnvironment': ENV, 'exitCode': 0,
        'caches': caches or {'source': 'trainer', 'hit': ['stage_a.1.h5'], 'built': []},
        'uploaded': {'runArtifact': {'objects': len(files), 'bytes': 10 * len(files)}},
        'lineages': list(lineages),
    }
    ctx.storage.add('giskard-results', f'runs/{run["id"]}/outputs/provenance.json', json.dumps(provenance))


def resolved(label, run_name, *, epochs=200, min_moving=66, max_moving=166):
    return {'artifact_label': label, 'num_branches': 6, 'epochs': epochs,
            'prototype_stabilization': {'min_moving_epochs': min_moving, 'max_moving_epochs': max_moving}}


def add_run_file(ctx, run_id, path, body='x'):
    ctx.storage.add('giskard-results', f'runs/{run_id}/outputs/dataset/{path}', body)


async def test_runs_new_trainers_on_sealed_datasets_incrementally(ctx):
    run, envs = await start(ctx, await create(ctx))
    assert run['workspace'] == {
        'mode': 'incremental',
        'base': 'minio:giskard-datasets/reviews',
        'cache': 'minio:giskard-results/cache/minio/giskard-datasets/reviews',
        'results': 'minio:giskard-results',
    }
    assert envs['GISKARD_WORKSPACE_MODE'] == 'incremental'
    assert (envs['GISKARD_BASE_STORE_ID'], envs['GISKARD_CACHE_STORE_ID'], envs['GISKARD_RESULTS_STORE_ID']) == (
        'minio:giskard-datasets/reviews', 'minio:giskard-results/cache/minio/giskard-datasets/reviews',
        'minio:giskard-results',
    )
    assert 'GISKARD_PARENT_RUN_ID' not in envs
    assert 'GISKARD_PUBLISH_CACHES_EARLY' not in envs  # 0.7.1 has no --publish-caches-early


async def test_trainers_from_0_7_2_publish_caches_early(ctx):
    run, envs = await start(ctx, await create(ctx, wheel='wheels/giskard_trainer-0.7.2-py3-none-any.whl'))
    assert run['workspace']['mode'] == 'incremental' and run['workspace']['publishCachesEarly'] is True
    assert envs['GISKARD_PUBLISH_CACHES_EARLY'] == '1'


@pytest.mark.parametrize(
    ('wheel', 'dataset', 'reason'),
    [
        (OLD_WHEEL, None, 'the trainer is not giskard_trainer 0.7.1 or newer'),
        (WHEEL, {'bucket': 'giskard-datasets', 'key': 'reviews/train.parquet'}, 'the dataset is a single object'),
        (WHEEL, {'bucket': 'giskard-datasets', 'prefix': 'other/'}, 'the dataset has no trainer-artifacts.json'),
    ],
)
async def test_keeps_the_full_workspace_otherwise(ctx, wheel, dataset, reason):
    ctx.storage.add('giskard-datasets', 'other/vroot.h5')
    run, envs = await start(ctx, await create(ctx, wheel, **({'dataset': dataset} if dataset else {})))
    assert run['workspace'] == {'mode': 'full', 'reason': reason}
    assert envs['GISKARD_WORKSPACE_MODE'] == 'full'
    assert 'GISKARD_BASE_STORE_ID' not in envs


async def test_records_the_publication_and_writes_the_clade_record(ctx):
    run, _ = await start(ctx, await create(ctx))
    lineage = {'label': 'j40', 'freezeEpoch': 8, 'val_align': 0.0119, 'taxonomyLineageStatus': 'pass'}
    publish(ctx, run, {'vroot.h5': None, 'branches/b.pt': run['id']}, lineages=[lineage])
    run = await finish(ctx, run)
    pub = run['publication']
    assert (pub['state'], pub['clade'], pub['parent'], pub['depth']) == ('published', run['id'], None, 0)
    assert pub['caches'] == {'hit': ['stage_a.1.h5'], 'built': []}
    assert pub['lineages'] == [lineage]

    record = json.loads(ctx.storage.objects[f'minio:giskard-results/clades/{run["id"]}/clade.json'])
    assert record['id'] == run['id'] and record['datasetFingerprint'] == FP
    assert record['cachesUsed'] == ['stage_a.1.h5']
    assert record['environment'] == ENV
    assert [(m['runId'], m['mode'], m['depth']) for m in record['members']] == [(run['id'], 'anchor', 0)]
    res = await call(ctx, 'GET', f'/api/runs/{run["id"]}/clade')
    assert res.status_code == 200 and res.json() == record


async def test_records_a_run_that_published_nothing(ctx):
    run, _ = await start(ctx, await create(ctx))
    run = await finish(ctx, run, 'FAILED')
    assert run['publication']['state'] == 'missing'
    assert (await call(ctx, 'GET', f'/api/runs/{run["id"]}/clade')).status_code == 404


async def test_retries_the_publication_while_storage_is_down(ctx):
    run, _ = await start(ctx, await create(ctx))
    publish(ctx, run, {'vroot.h5': None})
    real = ctx.storage.get_text

    async def down(*args):
        raise RuntimeError('storage down')

    ctx.storage.get_text = down
    run = await finish(ctx, run)
    assert 'publication' not in run
    ctx.storage.get_text = real
    await ctx.service.reconcile()
    await ctx.service.idle()
    assert ctx.store.get(run['id'])['publication']['state'] == 'published'


async def incremental_parent(ctx):
    """A finished anchor run (epochs 1-2 of j40) and its finished fork (epochs 3-7 of
    j40_plus5), each publishing only its own files."""
    anchor, _ = await start(ctx, await create(ctx))
    a = anchor['id']
    files = {'vroot.h5': None, 'runs/p40/branch/resolved_jepa_config.json': a}
    files |= {p: a for p in checkpoints('j40', (1, 2))}
    add_run_file(ctx, a, 'runs/p40/branch/resolved_jepa_config.json', json.dumps(resolved('j40', 'p40', epochs=4, min_moving=2, max_moving=3)))
    publish(ctx, anchor, files)
    await finish(ctx, anchor)

    res = await call(ctx, 'POST', f'/api/runs/{a}/extend', {'mode': 'fork', 'fromEpoch': 2, 'moreEpochs': 5})
    assert res.status_code == 201, res.text
    fork = res.json()
    assert fork['dataset'] == anchor['dataset']
    fork, envs = await start(ctx, fork)
    assert fork['workspace']['parentRun'] == a and envs['GISKARD_PARENT_RUN_ID'] == a
    f = fork['id']
    own = {'runs/p40_plus5/branch/resolved_jepa_config.json': f} | {p: f for p in checkpoints('j40_plus5', range(3, 9), freeze=8)}
    add_run_file(ctx, f, 'runs/p40_plus5/branch/resolved_jepa_config.json',
                 json.dumps(resolved('j40_plus5', 'p40_plus5', epochs=9, min_moving=8, max_moving=9)))
    publish(ctx, fork, files | own, clade=a, parent=a, depth=1, caches={'hit': ['stage_a.1.h5'], 'built': ['stage_b.2.json']})
    await finish(ctx, fork)
    return anchor, ctx.store.get(f)


async def test_extends_an_incremental_run_from_its_provenance(ctx):
    anchor, fork = await incremental_parent(ctx)
    res = await call(ctx, 'GET', f'/api/runs/{fork["id"]}/checkpoints')
    assert res.status_code == 200, res.text
    view = res.json()
    assert view['workspace'] == 'incremental'
    # The fork's own history comes first, so a client offers it by default.
    assert [(l['artifactLabel'], l['own']) for l in view['lineages']] == [('j40_plus5', True), ('j40', False)]
    lineages = {l['artifactLabel']: l for l in view['lineages']}
    # The anchor's history is listed too, though only the anchor's outputs hold its files.
    assert [c['epoch'] for c in lineages['j40']['checkpoints']] == [1, 2]
    assert lineages['j40_plus5']['freezeEpoch'] == 8
    assert [c['epoch'] for c in lineages['j40_plus5']['checkpoints'] if c['forkable']] == [3, 4, 5, 6, 7]

    res = await call(ctx, 'POST', f'/api/runs/{fork["id"]}/extend', {'mode': 'continue'})
    assert res.status_code == 201, res.text
    child, envs = await start(ctx, res.json())
    assert child['workspace']['parentRun'] == fork['id']

    record = json.loads(ctx.storage.objects[f'minio:giskard-results/clades/{anchor["id"]}/clade.json'])
    assert [(m['runId'], m['mode'], m['parent']) for m in record['members']] == [
        (anchor['id'], 'anchor', None), (fork['id'], 'fork', anchor['id'])
    ]
    assert record['members'][1]['fromEpoch'] == 2
    assert record['cachesUsed'] == ['stage_a.1.h5', 'stage_b.2.json']
    assert (await call(ctx, 'GET', f'/api/runs/{fork["id"]}/clade')).json() == record


async def test_children_keep_their_parents_cache_store(ctx):
    """Runs from before per-base cache stores used `<root>cache`; their provenance names it,
    so their children must keep it rather than move to the base's own store."""
    anchor, _ = await start(ctx, await create(ctx))
    a = anchor['id']

    def legacy(r):
        r['workspace']['cache'] = 'minio:giskard-results/cache'
        return r

    ctx.store.update(a, legacy)
    config = 'runs/p40/branch/resolved_jepa_config.json'
    add_run_file(ctx, a, config, json.dumps(resolved('j40', 'p40', epochs=4, min_moving=2, max_moving=3)))
    publish(ctx, anchor, {'vroot.h5': None, config: a} | {p: a for p in checkpoints('j40', (1, 2))})
    await finish(ctx, anchor)
    res = await call(ctx, 'POST', f'/api/runs/{a}/extend', {'mode': 'fork', 'fromEpoch': 2, 'moreEpochs': 5})
    assert res.status_code == 201, res.text
    fork, envs = await start(ctx, res.json())
    assert fork['workspace']['cache'] == envs['GISKARD_CACHE_STORE_ID'] == 'minio:giskard-results/cache'


async def test_children_of_incremental_runs_must_be_incremental(ctx):
    anchor, _fork = await incremental_parent(ctx)
    ctx.storage.add('giskard-artifacts', OLD_WHEEL)
    old = {'bucket': 'giskard-artifacts', 'key': OLD_WHEEL, 'entrypoint': 'giskard_trainer'}
    res = await call(ctx, 'POST', f'/api/runs/{anchor["id"]}/extend', {'mode': 'continue', 'trainer': old})
    assert res.status_code == 422
    assert 'needs giskard_trainer 0.7.1 or newer' in res.json()['details'][0]

    # A child whose trainer was changed after it was created fails at submission.
    res = await call(ctx, 'POST', f'/api/runs/{anchor["id"]}/extend', {'mode': 'continue'})
    child = res.json()
    assert (await call(ctx, 'PATCH', f'/api/runs/{child["id"]}', {'trainer': old})).status_code == 200
    run, _ = await start(ctx, child)
    assert run['execution']['state'] == 'failed'
    assert 'its parent run published its outputs incrementally' in run['execution']['lastError']


async def test_an_unpublished_incremental_run_cannot_be_extended(ctx):
    run, _ = await start(ctx, await create(ctx))
    await finish(ctx, run, 'FAILED')
    res = await call(ctx, 'POST', f'/api/runs/{run["id"]}/extend', {'mode': 'continue'})
    assert res.status_code == 409
    assert res.json()['message'] == 'The run did not publish its outputs completely'


def test_store_ids_round_trip():
    assert ws.store_id('r2', 'giskard-results', '') == 'r2:giskard-results'
    assert ws.store_id('r2', 'giskard-datasets', 't40-823fc8d5/') == 'r2:giskard-datasets/t40-823fc8d5'
    assert ws.parse_store_id('r2:giskard-results/cache/abc') == ('r2', 'giskard-results', 'cache/abc/')
    assert ws.parse_store_id('r2:giskard-results') == ('r2', 'giskard-results', '')
    with pytest.raises(ValueError):
        ws.parse_store_id('giskard-results')
    provenance = {'results': 'r2:giskard-results', 'files': {
        'a': {'from': {'run': 'R'}}, 'b': {'from': {'base': 'r2:dsx/t40'}},
        'context_cache/c': {'from': {'cache': 'r2:giskard-results/cache/fp'}}, 'd': {'from': {'x': 'y'}}}}
    assert ws.resolve(provenance, 'a') == ('r2', 'giskard-results', 'runs/R/outputs/dataset/a')
    assert ws.resolve(provenance, 'b') == ('r2', 'dsx', 't40/b')
    assert ws.resolve(provenance, 'context_cache/c') == ('r2', 'giskard-results', 'cache/fp/context_cache/c')
    assert ws.resolve(provenance, 'd') is None and ws.resolve(provenance, 'missing') is None
