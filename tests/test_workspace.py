import json
import tarfile
import io
import hashlib

import pytest

from giskard_wb_api.runs import bundle as bdl
from giskard_wb_api.runs import workspace as ws
from giskard_wb_api.skypilot.client import SkyJob

from .conftest import auth, make_context, valid_run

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


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


async def archived_fork(ctx, *, lineages=(), checkpoints=()):
    """incremental_parent's fork, republished the 0.9.0 way: its checkpoints in a window
    archive, its brancher and small lineage files loose, plus a base file and caches. Every
    object holds real bytes matching the recorded sizes and digests."""
    anchor, fork = await incremental_parent(ctx)
    f = fork['id']
    key = f'minio:giskard-results/runs/{f}/outputs/provenance.json'
    prov = json.loads(ctx.storage.objects[key])
    files = prov['files']
    window = 'branches/j40_plus5_jepa_k6.refresh_checkpoints/window_0003-0008.tar'
    members, blob = {}, b'H' * 512
    ckdir = 'branches/j40_plus5_jepa_k6.refresh_checkpoints/'
    for path in [p for p in list(files) if p.startswith(ckdir)] + [ckdir + c for c in checkpoints]:
        files.pop(path, None)
        data = f'state of {path}'.encode()
        members[path] = {'size': len(data), 'sha256': _sha(data), 'offset': len(blob)}
        blob += data + b'\0' * 7
    ctx.storage.objects[f'minio:giskard-results/runs/{f}/outputs/dataset/{window}'] = blob
    files[window] = {'size': len(blob), 'sha256': _sha(blob), 'from': {'run': f}, 'members': members}
    prov['archiveMembers'] = {p: window for p in members}

    def loose(path, origin, where):
        data = f'bytes of {path}'.encode()
        files[path] = {'size': len(data), 'sha256': _sha(data), 'from': origin}
        ctx.storage.objects[where + path] = data

    run_dataset = f'minio:giskard-results/runs/{f}/outputs/dataset/'
    for path in ('branches/j40_plus5_jepa_k6.brancher.pt', 'branches/j40_plus5_jepa_k6.split_manifest.json',
                 'branches/j40_plus5_jepa_k6.brancher.pt.trainer/metrics.jsonl'):
        loose(path, {'run': f}, run_dataset)
    for path in ('meta.json', 'vroot.h5'):
        loose(path, {'base': 'minio:giskard-datasets/reviews'}, 'minio:giskard-datasets/reviews/')
    for name in ('stage_a.1.h5', 'stage_x.9.h5'):
        loose(f'context_cache/{name}', {'cache': prov['cache']}, f'{prov["cache"]}/')
    prov['lineages'] = list(lineages) or [{'label': 'j40_plus5', 'verification': 'pass'}]
    ctx.storage.objects[key] = json.dumps(prov)
    return fork, window


def bundle_tar(ctx, name):
    data = ctx.storage.objects[f'minio:giskard-results/bundles/{name}']
    assert data[:2] == b'\x1f\x8b'  # gzip
    tar = tarfile.open(fileobj=io.BytesIO(data), mode='r:gz')
    return {m.name: tar.extractfile(m).read() for m in tar.getmembers()}


async def test_builds_a_model_bundle_as_one_tar_in_the_bundle_location(ctx):
    fork, window = await archived_fork(ctx)
    res = await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles')
    assert res.status_code == 202, res.text
    record = res.json()
    name = f'j40_plus5.{fork["id"][:8]}.tar.gz'
    assert (record['name'], record['state'], record['lineage']) == (name, 'building', 'j40_plus5_jepa_k6')
    assert record['object'] == {'store': 'minio', 'bucket': 'giskard-results', 'key': f'bundles/{name}'}
    await ctx.service.idle()

    view = (await call(ctx, 'GET', f'/api/runs/{fork["id"]}/bundles')).json()
    (ready,) = view['bundles']
    assert ready['state'] == 'ready' and ready['verification'] == 'pass' and ready['files'] == 3
    assert ready['url'].startswith(f'https://minio.example.com/giskard-results/bundles/{name}?')
    members = bundle_tar(ctx, name)
    assert ready['size'] == len(ctx.storage.objects[f'minio:giskard-results/bundles/{name}'])
    # The model and its small files at their dataset paths, then the bundle's description.
    assert list(members) == ['branches/j40_plus5_jepa_k6.brancher.pt', 'branches/j40_plus5_jepa_k6.brancher.pt.trainer/metrics.jsonl',
                             'branches/j40_plus5_jepa_k6.split_manifest.json', f'bundles/j40_plus5.{fork["id"][:8]}.json']
    assert members['branches/j40_plus5_jepa_k6.brancher.pt'] == b'bytes of branches/j40_plus5_jepa_k6.brancher.pt'
    manifest = json.loads(members[f'bundles/j40_plus5.{fork["id"][:8]}.json'])
    assert manifest['trainingName'] == 'p40_plus5' and 'prototype_change_history' in manifest['reportCommand']

    # Asking again doesn't rebuild.
    assert (await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles')).json()['requestedAt'] == record['requestedAt']


async def test_a_history_bundle_cuts_checkpoints_out_of_their_window_archive(ctx):
    fork, window = await archived_fork(ctx)
    res = await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles', {'history': 'all', 'dataset': True, 'caches': True})
    name = res.json()['name']
    assert name == f'j40_plus5.{fork["id"][:8]}.history.dataset.caches.tar.gz'
    await ctx.service.idle()
    members = bundle_tar(ctx, name)
    ckpt = 'branches/j40_plus5_jepa_k6.refresh_checkpoints/jepa.resume_epoch_0003.ckpt'
    assert members[ckpt] == f'state of {ckpt}'.encode()
    assert 'meta.json' in members and 'context_cache/stage_a.1.h5' in members
    # Only the caches the run used.
    assert 'context_cache/stage_x.9.h5' not in members


async def test_a_file_that_does_not_match_its_digest_fails_the_bundle(ctx):
    fork, window = await archived_fork(ctx)
    ctx.storage.objects[f'minio:giskard-results/runs/{fork["id"]}/outputs/dataset/branches/j40_plus5_jepa_k6.brancher.pt'] = b'tampered'
    name = (await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles')).json()['name']
    await ctx.service.idle()
    (failed,) = (await call(ctx, 'GET', f'/api/runs/{fork["id"]}/bundles')).json()['bundles']
    assert failed['state'] == 'failed' and 'brancher.pt' in failed['error'] and 'url' not in failed
    assert f'minio:giskard-results/bundles/{name}' not in ctx.storage.objects
    # A failed bundle can be requested again.
    assert (await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles')).json()['state'] == 'building'


async def test_bundles_each_verified_lineage_once_the_publication_is_recorded(ctx):
    summary = 'branches/j40_plus5_jepa_k6.brancher_summary.json'
    fork, _ = await archived_fork(ctx, lineages=[{'label': 'j40_plus5', 'verification': 'pass', 'summary': summary}])

    def unrecorded(r):
        del r['publication']
        return r

    ctx.store.update(fork['id'], unrecorded)
    await ctx.service.reconcile()
    await ctx.service.idle()
    (bundle,) = ctx.store.get(fork['id'])['bundles']
    assert (bundle['lineage'], bundle['state']) == ('j40_plus5_jepa_k6', 'ready')


async def test_bundle_requests_are_checked(ctx):
    fork, _ = await archived_fork(ctx)
    res = await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles', {'lineage': 'j40_jepa_k6'})
    assert res.status_code == 409 and 'no branches/j40_jepa_k6.brancher.pt' in res.json()['message']
    assert (await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles', {'lineage': 'nope'})).status_code == 404
    assert (await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles', {'history': 'some'})).status_code in (400, 422)


async def test_bundles_are_off_without_a_bundle_location():
    ctx = make_context({'storage': {'bundle_locations': []}})
    try:
        fork, _ = await archived_fork(ctx)
        res = await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles')
        assert res.status_code == 409 and res.json()['error'] == 'bundles_disabled'
        assert (await call(ctx, 'GET', f'/api/runs/{fork["id"]}/bundles')).json()['enabled'] is False
    finally:
        await ctx.close()


async def test_bundles_go_to_the_chosen_bundle_location():
    ctx = make_context({'storage': {'bundle_locations': [
        'giskard-results/bundles', {'location': 'giskard-results/shared/', 'label': 'Shared'},
    ]}})
    try:
        options = (await call(ctx, 'GET', '/api/options')).json()
        assert [(l['id'], l['default']) for l in options['bundleLocations']] == [
            ('minio:giskard-results/bundles/', True), ('minio:giskard-results/shared/', False),
        ]
        fork, _ = await archived_fork(ctx)
        default = (await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles')).json()
        shared = await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles', {'location': 'minio:giskard-results/shared/'})
        assert shared.status_code == 202, shared.text
        # The same bundle in another location is a separate object, built separately.
        assert shared.json()['name'] == default['name'] and shared.json()['state'] == 'building'
        assert shared.json()['object']['key'] == f'shared/{default["name"]}'
        assert shared.json()['location'] == 'minio:giskard-results/shared/'
        await ctx.service.idle()
        ready = (await call(ctx, 'GET', f'/api/runs/{fork["id"]}/bundles')).json()['bundles']
        assert sorted(b['location'] for b in ready if b['state'] == 'ready') == [
            'minio:giskard-results/bundles/', 'minio:giskard-results/shared/',
        ]
        bad = await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles', {'location': 'minio:elsewhere/'})
        assert bad.status_code == 422 and 'location must be one of' in bad.text
    finally:
        await ctx.close()


def test_sampled_history_keeps_the_last_resume_checkpoint_before_each_refresh():
    d = 'branches/s.refresh_checkpoints/'
    files = {d + f'jepa.resume_epoch_{e:04d}.ckpt' for e in range(28, 48)}
    files |= {d + f'jepa.pre_refresh_epoch_{e:04d}.ckpt' for e in (30, 35)} | {d + 'refresh/epoch_0040/post_refresh/centroids.npy'}
    files |= {d + 'jepa.post_refresh_epoch_0045.ckpt', d + 'jepa.post_refresh_baseline_epoch_0047.ckpt', 'branches/other.refresh_checkpoints/jepa.resume_epoch_0033.ckpt'}
    # Refreshes at 30, 35, 40 and 45: the last ordinary epoch of each interval, nothing
    # before the first refresh or after the last.
    assert bdl.sampled_history(files, 's') == {34: d + 'jepa.resume_epoch_0034.ckpt', 39: d + 'jepa.resume_epoch_0039.ckpt',
                                                 44: d + 'jepa.resume_epoch_0044.ckpt'}


SAMPLED = ('jepa.pre_refresh_epoch_0003.ckpt', 'jepa.resume_epoch_0004.ckpt', 'jepa.resume_epoch_0005.ckpt',
           'jepa.post_refresh_epoch_0006.ckpt', 'jepa.resume_epoch_0007.ckpt', 'jepa.pre_refresh_epoch_0008.ckpt')


async def test_a_sampled_history_bundle_holds_one_checkpoint_per_refresh_interval(ctx):
    fork, _ = await archived_fork(ctx, checkpoints=SAMPLED)
    choices = (await call(ctx, 'GET', f'/api/runs/{fork["id"]}/bundles/choices')).json()
    (lineage,) = choices['lineages']
    history = lineage['options']['history']
    assert history['sampled']['epochs'] == [5, 7]
    assert history['none']['files'] < history['sampled']['files'] == history['none']['files'] + 2 < history['all']['files']
    assert lineage['options']['dataset']['files'] == 2 and lineage['options']['caches']['files'] == 1

    res = await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles', {'history': 'sampled'})
    assert res.status_code == 202, res.text
    record = res.json()
    assert record['name'] == f'j40_plus5.{fork["id"][:8]}.sampled-history.tar.gz' and record['historyEpochs'] == [5, 7]
    await ctx.service.idle()
    members = bundle_tar(ctx, record['name'])
    ckpts = sorted(m.rsplit('/', 1)[1] for m in members if m.endswith('.ckpt'))
    assert ckpts == ['jepa.resume_epoch_0005.ckpt', 'jepa.resume_epoch_0007.ckpt']
    assert json.loads(members[f'bundles/j40_plus5.{fork["id"][:8]}.sampled-history.json'])['historyEpochs'] == [5, 7]


async def test_a_sampled_history_needs_two_states(ctx):
    fork, _ = await archived_fork(ctx)
    choices = (await call(ctx, 'GET', f'/api/runs/{fork["id"]}/bundles/choices')).json()
    assert choices['lineages'][0]['options']['history']['sampled']['available'] is False
    res = await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles', {'history': 'sampled'})
    assert res.status_code == 409 and 'at least two' in res.json()['message']


def give_ancestor_checkpoints(ctx, fork, names):
    """Real bytes for checkpoints of the anchor's j40 lineage, which the fork's provenance
    lists as the anchor's files."""
    a = fork['extension']['parentRunId']
    key = f'minio:giskard-results/runs/{fork["id"]}/outputs/provenance.json'
    prov = json.loads(ctx.storage.objects[key])
    for n in names:
        path = f'branches/j40_jepa_k6.refresh_checkpoints/{n}'
        data = f'state of {path}'.encode()
        prov['files'][path] = {'size': len(data), 'sha256': _sha(data), 'from': {'run': a}}
        ctx.storage.objects[f'minio:giskard-results/runs/{a}/outputs/dataset/{path}'] = data
    ctx.storage.objects[key] = json.dumps(prov)


async def test_an_ancestors_bundle_reaches_back_to_the_clade_anchor(ctx):
    # j40 (the anchor's lineage) refreshed at 1; the fork, j40_plus5 from epoch 2, at 3, 6 and 8.
    fork, _ = await archived_fork(ctx, checkpoints=SAMPLED)
    give_ancestor_checkpoints(ctx, fork, ['jepa.pre_refresh_epoch_0001.ckpt', 'jepa.resume_epoch_0001.ckpt',
                                          'jepa.resume_epoch_0002.ckpt'])
    (lineage,) = (await call(ctx, 'GET', f'/api/runs/{fork["id"]}/bundles/choices')).json()['lineages']
    reach = lineage['options']['ancestors']
    assert reach['path'] == [{'lineage': 'j40_jepa_k6', 'throughEpoch': 2}]
    # One timeline across the fork: the interval 1-3 ends in the anchor's epoch 2.
    assert reach['sampled']['epochs'] == [2, 5, 7]
    assert reach['all']['files'] > lineage['options']['history']['all']['files']

    res = await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles', {'history': 'sampled', 'ancestors': True})
    assert res.status_code == 202, res.text
    record = res.json()
    assert record['name'] == f'j40_plus5.{fork["id"][:8]}.sampled-history.ancestors.tar.gz'
    assert record['ancestry'] == [{'lineage': 'j40_jepa_k6', 'throughEpoch': 2}] and record['historyEpochs'] == [2, 5, 7]
    await ctx.service.idle()
    members = bundle_tar(ctx, record['name'])
    # The anchor's checkpoint sits with the fork's, where the report discovers them.
    moved = 'branches/j40_plus5_jepa_k6.refresh_checkpoints/jepa.resume_epoch_0002.ckpt'
    assert members[moved] == b'state of branches/j40_jepa_k6.refresh_checkpoints/jepa.resume_epoch_0002.ckpt'
    assert not any(m.startswith('branches/j40_jepa_k6.') for m in members)
    manifest = json.loads(members[f'bundles/{record["name"].removesuffix(".tar.gz")}.json'])
    (entry,) = [f for f in manifest['files'] if f['path'] == moved]
    assert entry['source'] == 'branches/j40_jepa_k6.refresh_checkpoints/jepa.resume_epoch_0002.ckpt'

    # All history: every numbered ancestor checkpoint through the fork epoch.
    res = await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles', {'history': 'all', 'ancestors': True})
    await ctx.service.idle()
    members = bundle_tar(ctx, res.json()['name'])
    names = {m.rsplit('/', 1)[1] for m in members if m.endswith('.ckpt')}
    assert {'jepa.pre_refresh_epoch_0001.ckpt', 'jepa.resume_epoch_0001.ckpt', 'jepa.resume_epoch_0002.ckpt'} <= names


async def test_ancestors_needs_a_history_and_an_ancestor(ctx):
    fork, _ = await archived_fork(ctx)
    res = await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles', {'ancestors': True})
    assert res.status_code == 422 and 'needs a history' in res.text
    res = await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles', {'history': 'all', 'ancestors': True, 'lineage': 'j40_jepa_k6'})
    assert res.status_code == 409


def test_sampling_picks_within_each_refresh_interval():
    d = 'branches/s.refresh_checkpoints/'
    files = {d + f'jepa.resume_epoch_{e:04d}.ckpt' for e in range(28, 48)}
    files |= {d + f'jepa.pre_refresh_epoch_{e:04d}.ckpt' for e in (30, 35, 40, 45)}

    def picked(**kw):
        metrics = kw.pop('metrics', None)
        return sorted(bdl.sampled_history(files, 's', (), bdl.Sampling(**kw), metrics))

    assert picked() == [34, 39, 44]
    # One epoch away from both refreshes.
    assert picked(margin=1) == [33, 38, 43]
    # A margin that leaves nothing eligible falls back to the whole interval.
    assert picked(margin=9) == [34, 39, 44]
    drawn = picked(pick='random', seed=7)
    assert drawn == picked(pick='random', seed=7)
    assert all(start < e < start + 5 for start, e in zip((30, 35, 40), drawn))
    assert {tuple(picked(pick='random', seed=s)) for s in range(20)} != {tuple(drawn)}
    assert all(start + 1 < e < start + 4 for start, e in zip((30, 35, 40), picked(pick='random', seed=3, margin=1)))
    # The (lower) median of the interval's metric values; an interval without values falls back to the last.
    metrics = {31: 4.0, 32: 1.0, 33: 2.0, 34: 3.0, 36: 0.1, 37: 0.3, 38: 0.2, 39: 0.4}
    assert picked(pick='median', metrics=metrics) == [33, 38, 44]

    assert bdl.Sampling().tag() == '' and bdl.Sampling('median', 1).tag() == '-median-m1'
    assert bdl.Sampling('random', 0, 7).tag() == '-random7'
    assert bdl.Sampling('median', metric='val_loss').tag() == '-median.val_loss'


def give_epoch_metrics(ctx, fork, values):
    """A jepa_metrics.jsonl for the fork's training run (p40_plus5)."""
    f = fork['id']
    key = f'minio:giskard-results/runs/{f}/outputs/provenance.json'
    prov = json.loads(ctx.storage.objects[key])
    path = 'runs/p40_plus5/branch/jepa_metrics.jsonl'
    data = ''.join(json.dumps({'epoch': e, 'val_alignment_loss': v, 'loss': 1}) + '\n' for e, v in values.items()).encode()
    prov['files'][path] = {'size': len(data), 'sha256': _sha(data), 'from': {'run': f}}
    ctx.storage.objects[f'minio:giskard-results/runs/{f}/outputs/dataset/{path}'] = data
    ctx.storage.objects[key] = json.dumps(prov)


async def test_a_sampled_history_can_pick_the_median_epoch(ctx):
    fork, _ = await archived_fork(ctx, checkpoints=SAMPLED)  # refreshes 3, 6, 8; resume 4, 5, 7
    give_epoch_metrics(ctx, fork, {4: 0.5, 5: 1.0, 7: 9.0})
    res = await call(ctx, 'GET', f'/api/runs/{fork["id"]}/bundles/choices?pick=median')
    assert res.status_code == 200, res.text
    (lineage,) = res.json()['lineages']
    sampled = lineage['options']['history']['sampled']
    assert (sampled['epochs'], sampled['metricValues']) == ([4, 7], [0.5, 9.0])
    assert lineage['options']['sampling'] == {'pick': 'median', 'margin': 0, 'metric': 'val_alignment_loss'}

    res = await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles', {'history': 'sampled', 'sampling': {'pick': 'median'}})
    assert res.status_code == 202, res.text
    record = res.json()
    assert record['name'] == f'j40_plus5.{fork["id"][:8]}.sampled-history-median.tar.gz'
    assert record['historyEpochs'] == [4, 7]
    assert record['options']['sampling'] == {'pick': 'median', 'margin': 0, 'metric': 'val_alignment_loss'}
    await ctx.service.idle()
    members = bundle_tar(ctx, record['name'])
    assert sorted(m.rsplit('_', 1)[1] for m in members if m.endswith('.ckpt')) == ['0004.ckpt', '0007.ckpt']
    # The default sample is a different bundle.
    other = (await call(ctx, 'POST', f'/api/runs/{fork["id"]}/bundles', {'history': 'sampled'})).json()
    assert other['name'] != record['name'] and other['historyEpochs'] == [5, 7]


async def test_bundle_sampling_is_checked(ctx):
    fork, _ = await archived_fork(ctx, checkpoints=SAMPLED)
    url = f'/api/runs/{fork["id"]}/bundles'
    res = await call(ctx, 'POST', url, {'history': 'all', 'sampling': {'pick': 'random'}})
    assert res.status_code == 422 and 'only to history: sampled' in res.text
    res = await call(ctx, 'POST', url, {'history': 'sampled', 'sampling': {'pick': 'median'}})
    assert res.status_code == 422 and 'val_alignment_loss' in res.text  # no jepa_metrics.jsonl
    assert (await call(ctx, 'POST', url, {'history': 'sampled', 'sampling': {'pick': 'best'}})).status_code in (400, 422)
    assert (await call(ctx, 'GET', url + '/choices?margin=-1')).status_code in (400, 422)
