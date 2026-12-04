import hashlib
import json

import pytest

from .conftest import auth, make_context
from .test_workspace import checkpoints, resolved

pytestmark = pytest.mark.anyio

HEADERS = auth()
WHEEL = 'wheels/giskard_trainer-0.8.0-py3-none-any.whl'
ENV = {'torch': '2.9.0', 'numpy': '2.3.0', 'backend': 'mps', 'cuda': None}
FP = 'a86c' * 16
BASE = {'vroot.h5': 'vroot', 'meta.json': '{}', 'context_cache/stage_a.1.h5': 'cache-a'}


def sha(body: str) -> str:
    return hashlib.sha256(body.encode()).hexdigest()


def inventory(files: dict[str, str]) -> str:
    return json.dumps({'version': 1, 'dataset_fingerprint': FP,
                       'files': {p: {'size': len(b.encode()), 'sha256': sha(b)} for p, b in files.items()}})


async def call(ctx, method, url, payload=None):
    return await ctx.client.request(method, url, headers=HEADERS, json=payload)


def stage(ctx, folder, files):
    for path, body in files.items():
        ctx.storage.add('giskard-staging', folder + path, body)


def seal_base(ctx, prefix='t41-e71f442c/', files=BASE):
    for path, body in files.items():
        ctx.storage.add('giskard-datasets', prefix + path, body)
    ctx.storage.add('giskard-datasets', prefix + 'trainer-artifacts.json', inventory(files))


def run_files(label='j41a', run_name='p41a', epochs=(1, 2, 3), body='ckpt'):
    files = {p: f'{body}:{p}' for p in checkpoints(label, epochs)}
    files[f'runs/{run_name}/branch/resolved_jepa_config.json'] = json.dumps(
        {**resolved(label, run_name, epochs=15, min_moving=4, max_moving=12), 'regime_map_path': '/Users/me/giskard/regime.json'})
    files[f'branches/{label}_jepa_k6.brancher_summary.json'] = json.dumps(
        {'resolved_jepa_config': {'artifact_label': label}, 'training_metrics': {'val_alignment_loss': 0.02},
         'artifact_manifest': {'freeze_trigger_epoch': 3}})
    return files


async def created(ctx, body, status=201):
    res = await call(ctx, 'POST', '/api/imports', body)
    assert res.status_code == status, res.text
    if status != 201:
        return res.json()
    await ctx.imports.idle()
    return (await call(ctx, 'GET', f'/api/imports/{res.json()["id"]}')).json()


async def committed(ctx, item):
    res = await call(ctx, 'POST', f'/api/imports/{item["id"]}/commit')
    assert res.status_code == 202, res.text
    await ctx.imports.idle()
    await ctx.service.idle()
    return (await call(ctx, 'GET', f'/api/imports/{item["id"]}')).json()


def run_import(**overrides):
    return {
        'kind': 'run', 'name': 't41 p41a (mac, 15 epochs)', 'staging': {'prefix': 't41-p41a/'},
        'dataset': {'bucket': 'giskard-datasets', 'prefix': 't41-e71f442c/'},
        'trainer': {'bucket': 'giskard-artifacts', 'key': WHEEL},
        'config': {'format': 'yaml', 'value': 'branches:\n  jepa:\n    epochs: 15\n'},
        'compute': {'gpuType': 'A10', 'gpuCount': 1},
        **overrides,
    }


async def imported_anchor(ctx):
    ctx.storage.add('giskard-artifacts', WHEEL)
    seal_base(ctx)
    stage(ctx, 't41-p41a/', {**run_files(), 'environment.json': json.dumps(ENV), 'branches/.DS_Store': 'x'})
    item = await created(ctx, run_import())
    assert item['state'] == 'ready', item['check']
    item = await committed(ctx, item)
    assert item['state'] == 'completed', item
    return item, ctx.store.get(item['result']['runId'])


# ------------------------------------------------------------------ datasets


async def test_imports_a_sealed_dataset_as_a_new_base_named_by_its_inventory(ctx):
    files = {**BASE, 'source/vroot.h5': 'source'}
    stage(ctx, 't41/', {**files, 'trainer-artifacts.json': inventory(files), '.DS_Store': 'x'})
    item = await created(ctx, {'kind': 'dataset', 'name': 't41', 'staging': {'prefix': 't41/'}})
    assert item['state'] == 'ready', item['check']
    id8 = sha(inventory(files))[:8]
    assert item['check']['destination'] == f'minio:giskard-datasets/t41-{id8}'
    assert item['check']['fingerprint'] == FP
    assert item['check']['transfer'] == {'files': 5, 'bytes': sum(len(b) for b in files.values()) + len(inventory(files))}
    assert {f['path']: f['action'] for f in item['check']['files']}['.DS_Store'] == 'ignore'
    assert 'plan' not in item

    item = await committed(ctx, item)
    assert item['state'] == 'completed'
    assert item['result'] == {'dataset': {'store': 'minio', 'bucket': 'giskard-datasets', 'prefix': f't41-{id8}/'}}
    assert ctx.storage.copies[-1].endswith(f't41-{id8}/trainer-artifacts.json')  # the inventory goes last
    assert ctx.storage.objects[f'minio:giskard-datasets/t41-{id8}/source/vroot.h5'] == 'source'
    assert 'minio:giskard-staging/t41/vroot.h5' in ctx.storage.objects  # staged copies are kept
    assert item['transfer']['doneFiles'] == 5


async def test_rejects_a_dataset_that_differs_from_its_inventory(ctx):
    stage(ctx, 't41/', {'vroot.h5': 'changed!', 'extra.bin': 'x', 'trainer-artifacts.json': inventory(BASE)})
    item = await created(ctx, {'kind': 'dataset', 'name': 't41', 'staging': {'prefix': 't41/'}})
    assert item['state'] == 'rejected'
    problems = '\n'.join(item['check']['problems'])
    assert 'meta.json: listed in trainer-artifacts.json but not staged' in problems
    assert 'vroot.h5: staged size 8' in problems
    assert 'extra.bin: staged but not listed' in problems
    assert (await call(ctx, 'POST', f'/api/imports/{item["id"]}/commit')).status_code == 409


async def test_a_dataset_import_never_overwrites_an_existing_base(ctx):
    stage(ctx, 't41/', {**BASE, 'trainer-artifacts.json': inventory(BASE)})
    ctx.storage.add('giskard-datasets', f't41-{sha(inventory(BASE))[:8]}/vroot.h5', 'old')
    item = await created(ctx, {'kind': 'dataset', 'name': 't41', 'staging': {'prefix': 't41/'}})
    assert item['state'] == 'rejected' and 'already exists' in item['check']['problems'][0]


# ---------------------------------------------------------------------- runs


async def test_imports_a_local_run_as_the_anchor_of_a_new_clade(ctx):
    item, run = await imported_anchor(ctx)
    check = item['check']
    actions = {f['path']: f['action'] for f in check['files']}
    assert actions['environment.json'] == 'metadata' and actions['branches/.DS_Store'] == 'ignore'
    assert [l['artifactLabel'] for l in check['lineages']] == ['j41a']
    assert any('/Users/me/giskard/regime.json' in w for w in check['warnings'])

    id = run['id']
    assert run['execution']['state'] == 'succeeded' and run['origin'] == {'kind': 'import', 'importId': item['id']}
    assert run['workspace'] == {
        'mode': 'incremental',
        'base': 'minio:giskard-datasets/t41-e71f442c',
        'cache': 'minio:giskard-results/cache/minio/giskard-datasets/t41-e71f442c',
        'results': 'minio:giskard-results',
    }
    pub = run['publication']
    assert (pub['state'], pub['clade'], pub['parent'], pub['depth']) == ('published', id, None, 0)
    assert pub['anchorEnvironment'] == ENV
    assert pub['lineages'][0]['label'] == 'j41a' and pub['lineages'][0]['freezeEpoch'] == 3

    provenance = json.loads(ctx.storage.objects[f'minio:giskard-results/runs/{id}/outputs/provenance.json'])
    origins = {p: e['from'] for p, e in provenance['files'].items()}
    assert origins['vroot.h5'] == {'base': 'minio:giskard-datasets/t41-e71f442c'}
    assert origins['branches/j41a_jepa_k6.refresh_checkpoints/jepa.resume_epoch_0003.ckpt'] == {'run': id}
    assert 'environment.json' not in origins and 'branches/.DS_Store' not in origins
    inv = json.loads(ctx.storage.objects[f'minio:giskard-results/runs/{id}/outputs/dataset/trainer-artifacts.json'])
    assert set(inv['files']) == set(provenance['files']) and inv['dataset_fingerprint'] == FP
    assert provenance['uploaded']['runArtifact']['objects'] == len(run_files())
    assert not any('vroot.h5' in c for c in ctx.storage.copies)  # base files aren't transferred

    clade = json.loads(ctx.storage.objects[f'minio:giskard-results/clades/{id}/clade.json'])
    assert [m['runId'] for m in clade['members']] == [id]

    # It can be continued like any run.
    view = (await call(ctx, 'GET', f'/api/runs/{id}/checkpoints')).json()
    assert [c['epoch'] for c in view['lineages'][0]['checkpoints']] == [1, 2, 3]
    res = await call(ctx, 'POST', f'/api/runs/{id}/extend', {'mode': 'continue'})
    assert res.status_code == 201, res.text


async def test_refuses_a_run_import_without_the_trainers_environment(ctx):
    ctx.storage.add('giskard-artifacts', WHEEL)
    seal_base(ctx)
    stage(ctx, 't41-p41a/', run_files())
    item = await created(ctx, run_import())
    assert item['state'] == 'rejected'
    assert 'environment.json is missing' in item['check']['problems'][0]


async def test_refuses_dataset_files_that_are_not_in_the_base(ctx):
    ctx.storage.add('giskard-artifacts', WHEEL)
    seal_base(ctx)
    stage(ctx, 't41-p41a/', {**run_files(), 'environment.json': json.dumps(ENV), 'vroot.h5': 'vroot',
                             'context_cache/stage_b.9.h5': 'new'})
    item = await created(ctx, run_import())
    assert item['state'] == 'rejected'
    assert item['check']['problems'] == ['context_cache/stage_b.9.h5: a dataset file that is not in the base; import the dataset first']
    assert {f['path']: f['action'] for f in item['check']['files']}['vroot.h5'] == 'skip'


async def test_run_imports_need_a_trainer_that_publishes_incrementally(ctx):
    old = 'wheels/giskard_trainer-0.6.1-py3-none-any.whl'
    ctx.storage.add('giskard-artifacts', old)
    seal_base(ctx)
    body = await created(ctx, run_import(trainer={'bucket': 'giskard-artifacts', 'key': old}), status=422)
    assert 'or newer' in body['details'][0]


async def test_imports_a_local_continuation_as_a_child_of_its_parent(ctx):
    _, anchor = await imported_anchor(ctx)
    parent_files = run_files()
    latest = 'branches/j41a_jepa_k6.refresh_checkpoints/jepa.resume.latest.ckpt'
    same = 'branches/j41a_jepa_k6.refresh_checkpoints/jepa.resume_epoch_0001.ckpt'
    child_files = {**run_files(epochs=(4, 5), body='later'), same: parent_files[same],
                   latest: 'x' * len(parent_files[latest])}  # same size as the parent's, different content
    stage(ctx, 'p41a-more/', {**child_files, 'environment.json': json.dumps(ENV)})
    ctx.storage.hashed.clear()
    item = await created(ctx, {'kind': 'run', 'name': 'p41a +2 (mac)', 'staging': {'prefix': 'p41a-more/'},
                               'parentRunId': anchor['id'], 'extension': {'mode': 'fork', 'fromEpoch': 3}})
    assert item['state'] == 'ready', item['check']
    actions = {f['path']: (f['action'], f.get('reason')) for f in item['check']['files']}
    assert actions[same] == ('skip', 'identical to the parent')
    assert actions[latest] == ('transfer', 'changed')
    # Only files at a parent's path are hashed during the check.
    assert sorted(h.rsplit('/', 1)[-1] for h in ctx.storage.hashed) == sorted(
        p.rsplit('/', 1)[-1] for p in child_files if p in parent_files)

    item = await committed(ctx, item)
    assert item['state'] == 'completed', item
    child = ctx.store.get(item['result']['runId'])
    pub = child['publication']
    assert (pub['clade'], pub['parent'], pub['depth']) == (anchor['id'], anchor['id'], 1)
    assert child['workspace']['parentRun'] == anchor['id']
    assert child['workspace']['cache'] == anchor['workspace']['cache']
    assert child['trainer'] == anchor['trainer'] and child['config'] == anchor['config']
    provenance = json.loads(ctx.storage.objects[f'minio:giskard-results/runs/{child["id"]}/outputs/provenance.json'])
    assert provenance['files'][same]['from'] == {'run': anchor['id']}
    assert provenance['files'][latest]['from'] == {'run': child['id']}
    assert provenance['anchorEnvironment'] == ENV
    clade = json.loads(ctx.storage.objects[f'minio:giskard-results/clades/{anchor["id"]}/clade.json'])
    assert [(m['runId'], m['mode'], m.get('fromEpoch')) for m in clade['members']] == [
        (anchor['id'], 'anchor', None), (child['id'], 'fork', 3)]


async def test_a_failed_transfer_resumes_where_it_stopped(ctx):
    ctx.storage.add('giskard-artifacts', WHEEL)
    seal_base(ctx)
    stage(ctx, 't41-p41a/', {**run_files(), 'environment.json': json.dumps(ENV)})
    item = await created(ctx, run_import())
    ctx.storage.fail_copies = True
    item = await committed(ctx, item)
    assert item['state'] == 'failed' and item['transfer']['error'] == 'storage down'
    assert (await call(ctx, 'POST', f'/api/imports/{item["id"]}/check')).status_code == 202  # may re-check too
    await ctx.imports.idle()
    ctx.storage.fail_copies = False
    item = await committed(ctx, (await call(ctx, 'GET', f'/api/imports/{item["id"]}')).json())
    assert item['state'] == 'completed'
    assert item['transfer']['doneFiles'] == item['transfer']['files'] == len(run_files())


async def test_commit_fails_when_staging_changed_after_the_check(ctx):
    ctx.storage.add('giskard-artifacts', WHEEL)
    seal_base(ctx)
    files = run_files()
    stage(ctx, 't41-p41a/', {**files, 'environment.json': json.dumps(ENV)})
    item = await created(ctx, run_import())
    path = next(iter(files))
    ctx.storage.add('giskard-staging', 't41-p41a/' + path, 'longer content than before')
    item = await committed(ctx, item)
    assert item['state'] == 'failed' and 'changed in staging since the check' in item['transfer']['error']


async def test_staging_must_be_in_the_staging_location(ctx):
    body = await created(ctx, {'kind': 'dataset', 'name': 't41',
                               'staging': {'bucket': 'giskard-datasets', 'prefix': 't41/'}}, status=422)
    assert body['details'] == ['staging must be under one of: minio:giskard-staging/']


async def test_imports_are_disabled_without_a_staging_location():
    ctx = make_context({'storage': {'staging_locations': []}})
    try:
        body = await created(ctx, {'kind': 'dataset', 'name': 't41', 'staging': {'prefix': 't41/'}}, status=409)
        assert body['error'] == 'imports_disabled'
    finally:
        await ctx.close()


async def test_validates_the_kind_specific_fields(ctx):
    for body, message in [
        ({'kind': 'dataset', 'name': 't41', 'staging': {'prefix': 't/'}, 'compute': {'gpuType': 'A10', 'gpuCount': 1}},
         'does not take compute'),
        ({'kind': 'run', 'name': 'x', 'staging': {'prefix': 't/'}}, 'either dataset'),
        ({'kind': 'run', 'name': 'x', 'staging': {'prefix': 't/'}, 'dataset': {'bucket': 'giskard-datasets', 'prefix': 'a/'}},
         'needs trainer, config, compute'),
    ]:
        res = await call(ctx, 'POST', '/api/imports', body)
        assert res.status_code == 400 and message in res.text, res.text


async def test_a_restart_fails_interrupted_transfers_so_they_can_resume(ctx):
    ctx.storage.add('giskard-artifacts', WHEEL)
    seal_base(ctx)
    stage(ctx, 't41-p41a/', {**run_files(), 'environment.json': json.dumps(ENV)})
    item = await created(ctx, run_import())

    def transferring(i):
        i['state'] = 'transferring'
        i['transfer'] = {'files': 1, 'bytes': 1, 'doneFiles': 0, 'doneBytes': 0}
        return i

    ctx.imports._store.update(item['id'], transferring)
    ctx.imports.reset_interrupted_work()
    item = (await call(ctx, 'GET', f'/api/imports/{item["id"]}')).json()
    assert item['state'] == 'failed' and 'commit again to resume' in item['transfer']['error']
    assert (await call(ctx, 'DELETE', f'/api/imports/{item["id"]}')).status_code == 204
    assert (await call(ctx, 'GET', '/api/imports')).json()['total'] == 0


async def test_staging_can_be_any_of_several_labeled_locations():
    ctx = make_context({'storage': {'staging_locations': [
        {'location': 'giskard-staging', 'label': 'Staging (MinIO)'},
        {'location': 'r2:giskard-staging/mac/', 'label': 'Staging (R2)', 'description': 'uploads from the Mac'},
    ]}, 'stores': {'r2': {'endpoint': 'https://r2.example.com', 'access_key': 'k', 'secret_key': 's'}}})
    try:
        options = (await call(ctx, 'GET', '/api/options')).json()
        assert [(l['id'], l['label']) for l in options['stagingLocations']] == [
            ('minio:giskard-staging/', 'Staging (MinIO)'), ('r2:giskard-staging/mac/', 'Staging (R2)')]

        stage(ctx, 't41/', {**BASE, 'trainer-artifacts.json': inventory(BASE)})
        body = await created(ctx, {'kind': 'dataset', 'name': 't41', 'staging': {'prefix': 't41/'}})
        assert body['staging'] == {'store': 'minio', 'bucket': 'giskard-staging', 'prefix': 't41/'}
        body = await created(ctx, {'kind': 'dataset', 'name': 't41',
                                   'staging': {'location': 'r2:giskard-staging/mac/', 'prefix': 'mac/t41/'}})
        assert body['staging'] == {'store': 'r2', 'bucket': 'giskard-staging', 'prefix': 'mac/t41/'}
        # mac/… lies under both locations' prefixes; they are different stores.
        body = await created(ctx, {'kind': 'dataset', 'name': 't41', 'staging': {'prefix': 'mac/t41/'}}, status=422)
        assert body['details'] == ['staging matches several staging locations; set location']
        listing = await call(ctx, 'GET', '/api/browse?kind=staging&location=minio:giskard-staging/')
        assert listing.status_code == 200 and [f['name'] for f in listing.json()['folders']] == ['t41']
    finally:
        await ctx.close()


REGIME = {'bucket': 'giskard-artifacts', 'key': 'configs/regime-map-41a.json'}


async def test_run_imports_carry_assets_to_the_run_and_its_continuations(ctx):
    ctx.storage.add('giskard-artifacts', WHEEL)
    ctx.storage.add('giskard-artifacts', REGIME['key'], '{}')
    seal_base(ctx)
    stage(ctx, 't41-p41a/', {**run_files(), 'environment.json': json.dumps(ENV)})
    item = await created(ctx, run_import(assets=[REGIME]))
    assert item['run']['assets'] == [{**REGIME, 'store': 'minio'}]
    item = await committed(ctx, item)
    anchor = ctx.store.get(item['result']['runId'])
    assert anchor['assets'] == [{**REGIME, 'store': 'minio'}]

    res = await call(ctx, 'POST', f'/api/runs/{anchor["id"]}/extend', {'mode': 'continue'})
    assert res.status_code == 201 and res.json()['assets'] == anchor['assets']

    # A child import defaults to its parent's assets.
    stage(ctx, 'p41a-more/', {**run_files(epochs=(4,), body='later'), 'environment.json': json.dumps(ENV)})
    child = await created(ctx, {'kind': 'run', 'name': 'p41a +1', 'staging': {'prefix': 'p41a-more/'},
                                'parentRunId': anchor['id']})
    assert child['run']['assets'] == anchor['assets']


async def test_rejects_a_missing_asset(ctx):
    ctx.storage.add('giskard-artifacts', WHEEL)
    seal_base(ctx)
    body = await created(ctx, run_import(assets=[REGIME]), status=422)
    assert body['details'] == ['asset minio:giskard-artifacts/configs/regime-map-41a.json does not exist']
    res = await call(ctx, 'POST', '/api/imports', {'kind': 'dataset', 'name': 't41', 'staging': {'prefix': 't/'}, 'assets': [REGIME]})
    assert res.status_code == 400 and 'does not take assets' in res.text


async def test_an_imported_run_locks_its_saved_configs(ctx):
    ctx.storage.add('giskard-artifacts', WHEEL)
    seal_base(ctx)
    stage(ctx, 't41-p41a/', {**run_files(), 'environment.json': json.dumps(ENV)})
    res = await call(ctx, 'POST', '/api/configs', {'name': '41a', 'format': 'yaml', 'value': 'run:\n  name: p41a\n'})
    assert res.status_code == 201, res.text
    saved = res.json()
    item = await committed(ctx, await created(ctx, run_import(config={'configId': saved['id']})))
    assert item['state'] == 'completed', item

    config = (await call(ctx, 'GET', f'/api/configs/{saved["id"]}')).json()
    assert config['locked'] and config['usedBy'] == [item['result']['runId']]
    res = await call(ctx, 'PATCH', f'/api/configs/{saved["id"]}', {'name': 'changed'})
    assert res.status_code == 409


# --------------------------------------------------------- packed runs (trainer 0.9.0)

WHEEL_090 = 'wheels/giskard_trainer-0.9.0-py3-none-any.whl'
WINDOW = 'branches/j41a_jepa_k6.refresh_checkpoints/window_0001-0003.tar'
FINAL = 'branches/j41a_jepa_k6.refresh_checkpoints/final_0003.tar'


def packed_run(archive_sha=None):
    """What `artifact_workspace pack` stages: archives with a member index, the files kept
    loose, and an inventory of all of it (base files listed but not staged)."""
    loose = {p: b for p, b in run_files().items() if not p.endswith('.ckpt')}
    ckpts = [p for p in run_files() if p.endswith('.ckpt')]
    window = {p: f'member:{p}' for p in ckpts if 'resume_epoch' in p}
    final = {p: f'member:{p}' for p in ckpts if p not in window}
    archives = {WINDOW: ('tar:' + ''.join(window.values()), window), FINAL: ('tar:' + ''.join(final.values()), final)}
    files = {p: {'size': len(b.encode()), 'sha256': sha(b)} for p, b in {**BASE, **loose}.items()}
    active = {}
    for name, (body, members) in archives.items():
        files[name] = {'size': len(body.encode()), 'sha256': archive_sha or sha(body), 'members': {
            p: {'size': len(b.encode()), 'sha256': sha(b), 'offset': 512 * (i + 1)} for i, (p, b) in enumerate(members.items())}}
        active.update({p: name for p in members})
    staged = {**loose, **{n: b for n, (b, _) in archives.items()}, 'environment.json': json.dumps(ENV),
              'trainer-artifacts.json': json.dumps({'version': 1, 'dataset_fingerprint': FP, 'files': files,
                                                    'archiveMembers': active})}
    return staged, active


async def test_imports_a_packed_run_with_its_archive_index(ctx):
    ctx.storage.add('giskard-artifacts', WHEEL)
    ctx.storage.add('giskard-artifacts', WHEEL_090)
    seal_base(ctx)
    staged, active = packed_run()
    stage(ctx, 't41-p41a/', staged)
    item = await created(ctx, run_import())
    assert item['state'] == 'ready', item['check']
    # Checkpoints inside the archives are found through the index.
    assert [c['epoch'] for c in item['check']['lineages'][0]['checkpoints']] == [1, 2, 3]
    item = await committed(ctx, item)
    assert item['state'] == 'completed', item
    run = ctx.store.get(item['result']['runId'])
    id = run['id']
    assert run['publication']['layout'] == 'archives'

    provenance = json.loads(ctx.storage.objects[f'minio:giskard-results/runs/{id}/outputs/provenance.json'])
    inv = json.loads(ctx.storage.objects[f'minio:giskard-results/runs/{id}/outputs/dataset/trainer-artifacts.json'])
    assert provenance['archiveMembers'] == inv['archiveMembers'] == active
    assert provenance['files'][WINDOW]['members'] == inv['files'][WINDOW]['members']
    assert provenance['files'][WINDOW]['from'] == {'run': id}
    assert not any(p.endswith('.ckpt') for p in inv['files'])  # members aren't listed as files
    copied = {c.rsplit('/outputs/dataset/', 1)[1] for c in ctx.storage.copies}
    assert copied == set(staged) - {'environment.json', 'trainer-artifacts.json'}

    view = (await call(ctx, 'GET', f'/api/runs/{id}/checkpoints')).json()
    assert [c['epoch'] for c in view['lineages'][0]['checkpoints']] == [1, 2, 3]
    # Only a trainer that reads archives can continue it.
    res = await call(ctx, 'POST', f'/api/runs/{id}/extend', {'mode': 'continue'})
    assert res.status_code == 422 and '0.9.0' in res.text
    res = await call(ctx, 'POST', f'/api/runs/{id}/extend',
                     {'mode': 'continue', 'trainer': {'bucket': 'giskard-artifacts', 'key': WHEEL_090}})
    assert res.status_code == 201, res.text


async def test_a_packed_archive_must_match_its_stated_digest(ctx):
    ctx.storage.add('giskard-artifacts', WHEEL)
    seal_base(ctx)
    staged, _ = packed_run(archive_sha='f' * 64)
    stage(ctx, 't41-p41a/', staged)
    item = await committed(ctx, await created(ctx, run_import()))
    assert item['state'] == 'failed' and 'expected ' + 'f' * 64 in item['transfer']['error']


async def test_rejects_a_packed_inventory_whose_index_is_inconsistent(ctx):
    ctx.storage.add('giskard-artifacts', WHEEL)
    seal_base(ctx)
    staged, active = packed_run()
    inv = json.loads(staged['trainer-artifacts.json'])
    inv['archiveMembers'][next(iter(active))] = FINAL  # names an archive that doesn't hold it
    staged['trainer-artifacts.json'] = json.dumps(inv)
    stage(ctx, 't41-p41a/', staged)
    item = await created(ctx, run_import())
    assert item['state'] == 'rejected' and 'does not hold it' in item['check']['problems'][0]


async def test_a_child_import_keeps_its_parents_archives(ctx):
    ctx.storage.add('giskard-artifacts', WHEEL)
    seal_base(ctx)
    staged, active = packed_run()
    stage(ctx, 't41-p41a/', staged)
    anchor = ctx.store.get((await committed(ctx, await created(ctx, run_import())))['result']['runId'])

    # A loose continuation (epoch 4) of the packed anchor.
    stage(ctx, 'p41a-more/', {**{p: b for p, b in run_files(epochs=(4,), body='later').items() if 'resume_epoch' in p},
                              'environment.json': json.dumps(ENV)})
    child = await committed(ctx, await created(ctx, {'kind': 'run', 'name': 'p41a +1', 'staging': {'prefix': 'p41a-more/'},
                                                     'parentRunId': anchor['id']}))
    assert child['state'] == 'completed', child
    cid = child['result']['runId']
    provenance = json.loads(ctx.storage.objects[f'minio:giskard-results/runs/{cid}/outputs/provenance.json'])
    assert provenance['archiveMembers'] == active
    assert provenance['files'][WINDOW]['from'] == {'run': anchor['id']} and 'members' in provenance['files'][WINDOW]
    view = (await call(ctx, 'GET', f'/api/runs/{cid}/checkpoints')).json()
    assert [c['epoch'] for c in view['lineages'][0]['checkpoints']] == [1, 2, 3, 4]
