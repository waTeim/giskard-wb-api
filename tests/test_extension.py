import json

import pytest
import yaml

from giskard_wb_api.runs.extension import OVERLAY_MARK, trainer_version

from .conftest import auth, valid_run

pytestmark = pytest.mark.anyio

HEADERS = auth()
WHEEL = 'wheels/giskard_trainer-0.6.1-py3-none-any.whl'
OLD_WHEEL = 'wheels/giskard_trainer-0.6.0-py3-none-any.whl'


async def call(ctx, method, url, payload=None):
    return await ctx.client.request(method, url, headers=HEADERS, json=payload)


def finish(ctx, id, state='succeeded'):
    def apply(r):
        r['execution'] = {'state': state, 'skyJobId': 7, 'finishedAt': '2026-11-30T00:00:00.000Z'}
        return r

    ctx.store.update(id, apply)


def write_outputs(ctx, id, *, label='j40d', run_name='p40d', epochs=(164, 165, 166, 167), freeze=166,
                  min_moving=66, max_moving=166, total=200, latest=True):
    root = f'runs/{id}/outputs/dataset/'
    ckdir = f'{root}branches/{label}_jepa_k6.refresh_checkpoints/'
    ctx.storage.add('giskard-results', f'{root}vroot.h5')
    for e in epochs:
        ctx.storage.add('giskard-results', f'{ckdir}jepa.resume_epoch_{e:04d}.ckpt', 'c' * e)
    if latest:
        ctx.storage.add('giskard-results', f'{ckdir}jepa.resume.latest.ckpt')
    if freeze:
        ctx.storage.add('giskard-results', f'{ckdir}jepa.taxonomy_selected_epoch_{freeze:04d}.ckpt')
    ctx.storage.add('giskard-results', f'{ckdir}refresh/epoch_0002/post_refresh/metrics.json')
    resolved = {
        'artifact_label': label,
        'num_branches': 6,
        'epochs': total,
        'prototype_stabilization': {'min_moving_epochs': min_moving, 'max_moving_epochs': max_moving},
    }
    ctx.storage.add('giskard-results', f'{root}runs/{run_name}/branch/resolved_jepa_config.json', json.dumps(resolved))
    return root


async def parent_run(ctx, **outputs):
    ctx.storage.add('giskard-artifacts', WHEEL)
    ctx.storage.add('giskard-artifacts', OLD_WHEEL)
    body = {
        **valid_run(),
        'trainer': {'bucket': 'giskard-artifacts', 'key': WHEEL, 'entrypoint': 'giskard_trainer'},
        'config': [
            {'object': {'bucket': 'giskard-artifacts', 'key': 'configs/base.yaml'}},
            {'format': 'yaml', 'value': 'branches:\n  jepa:\n    epochs: 200\n'},
        ],
        'compute': {'gpuType': 'A10', 'gpuCount': 1, 'maxRuntimeMinutes': 300},
    }
    res = await call(ctx, 'POST', '/api/runs', body)
    assert res.status_code == 201, res.text
    run = res.json()
    finish(ctx, run['id'])
    write_outputs(ctx, run['id'], **outputs)
    return run


def overlay(run):
    entry = run['config'][-1]
    assert entry['format'] == 'yaml' and entry['value'].startswith(OVERLAY_MARK)
    return yaml.safe_load(entry['value'])


async def test_lists_the_checkpoints_a_finished_run_can_be_extended_from(ctx):
    parent = await parent_run(ctx)
    res = await call(ctx, 'GET', f'/api/runs/{parent["id"]}/checkpoints')
    assert res.status_code == 200, res.text
    body = res.json()
    assert body['dataset'] == {
        'store': 'minio',
        'bucket': 'giskard-results',
        'prefix': f'runs/{parent["id"]}/outputs/dataset/',
    }
    [lineage] = body['lineages']
    assert lineage['checkpointDir'] == 'j40d_jepa_k6'
    assert lineage['artifactLabel'] == 'j40d'
    assert lineage['runName'] == 'p40d'
    assert (lineage['epochs'], lineage['minMovingEpochs'], lineage['maxMovingEpochs']) == (200, 66, 166)
    assert lineage['freezeEpoch'] == 166
    assert lineage['latest']['path'] == 'branches/j40d_jepa_k6.refresh_checkpoints/jepa.resume.latest.ckpt'
    assert [(c['epoch'], c['forkable'], c['size']) for c in lineage['checkpoints']] == [
        (164, True, 164),
        (165, True, 165),
        (166, False, 166),
        (167, False, 167),
    ]


async def test_forks_a_run_as_in_the_40d_plus200_example(ctx):
    parent = await parent_run(ctx)
    res = await call(ctx, 'POST', f'/api/runs/{parent["id"]}/extend', {'mode': 'fork', 'fromEpoch': 165, 'moreEpochs': 200})
    assert res.status_code == 201, res.text
    child = res.json()
    assert res.headers['location'] == f'/api/runs/{child["id"]}'
    assert child['execution'] == {'state': 'draft'}
    assert child['name'] == 'fork of sentiment fine-tune at epoch 165, +200 epochs'
    # The parent's outputs are the child's dataset; everything else is inherited.
    assert child['dataset'] == {'store': 'minio', 'bucket': 'giskard-results', 'prefix': f'runs/{parent["id"]}/outputs/dataset/'}
    assert child['trainer'] == parent['trainer']
    assert child['compute'] == parent['compute']
    assert child['config'][:2] == parent['config']
    assert child['results']['prefix'] == f'runs/{child["id"]}/outputs/'
    assert overlay(child) == {
        'run': {'name': 'p40d_plus200'},
        'runtime': {'jepa_only': True},
        'branches': {
            'jepa': {
                'artifact_label': 'j40d_plus200',
                'resume_mode': 'migrate',
                # The parent's 100-epoch stability window and 34 epochs after it, shifted by 300.
                'epochs': 500,
                'prototype_stabilization': {'min_moving_epochs': 366, 'max_moving_epochs': 466},
                'phase_c': {'resume_from': 'branches/j40d_jepa_k6.refresh_checkpoints/jepa.resume_epoch_0165.ckpt'},
            }
        },
    }
    assert child['extension'] == {
        'mode': 'fork',
        'parentRunId': parent['id'],
        'parentArtifactLabel': 'j40d',
        'checkpoint': 'branches/j40d_jepa_k6.refresh_checkpoints/jepa.resume_epoch_0165.ckpt',
        'fromEpoch': 165,
        'moreEpochs': 200,
        'artifactLabel': 'j40d_plus200',
        'runName': 'p40d_plus200',
        'minMovingEpochs': 366,
        'maxMovingEpochs': 466,
        'epochs': 500,
    }
    # The child is an ordinary draft: it starts and stages the overlay like any inline config.
    assert (await call(ctx, 'POST', f'/api/runs/{child["id"]}/start')).status_code == 202
    await ctx.service.idle()
    staged = ctx.storage.objects[f'minio:giskard-results/runs/{child["id"]}/inputs/config-3.yaml']
    assert yaml.safe_load(staged)['branches']['jepa']['resume_mode'] == 'migrate'
    [(_, task)] = ctx.sky.launches
    assert task['envs']['GISKARD_DATASET_PATH'] == f'runs/{parent["id"]}/outputs/dataset/'


async def test_fork_accepts_overrides(ctx):
    parent = await parent_run(ctx)
    res = await call(
        ctx,
        'POST',
        f'/api/runs/{parent["id"]}/extend',
        {
            'mode': 'fork',
            'fromEpoch': 164,
            'moreEpochs': 10,
            'maxMovingEpochs': 300,
            'artifactLabel': 'j40d_try',
            'runName': 'p40d_try',
            'name': 'try',
            'compute': {'gpuType': 'A10', 'gpuCount': 1, 'maxRuntimeMinutes': 600},
        },
    )
    assert res.status_code == 201, res.text
    child = res.json()
    jepa = overlay(child)['branches']['jepa']
    assert jepa['artifact_label'] == 'j40d_try'
    assert jepa['prototype_stabilization'] == {'min_moving_epochs': 175, 'max_moving_epochs': 300}
    assert jepa['epochs'] == 334
    assert overlay(child)['run'] == {'name': 'p40d_try'}
    assert child['name'] == 'try'
    assert child['compute']['maxRuntimeMinutes'] == 600


async def test_extending_a_child_replaces_its_overlay_and_picks_fresh_names(ctx):
    parent = await parent_run(ctx)
    child = (await call(ctx, 'POST', f'/api/runs/{parent["id"]}/extend', {'mode': 'fork', 'fromEpoch': 165, 'moreEpochs': 200})).json()
    finish(ctx, child['id'], 'stopped')
    # The child's outputs hold both histories.
    write_outputs(ctx, child['id'])
    write_outputs(ctx, child['id'], label='j40d_plus200', run_name='p40d_plus200', epochs=(300, 301), freeze=None,
                  min_moving=366, max_moving=466, total=500)

    # Continue keeps the fork overlay and adds an exact resume.
    res = await call(ctx, 'POST', f'/api/runs/{child["id"]}/extend', {'mode': 'continue'})
    assert res.status_code == 201, res.text
    cont = res.json()
    assert cont['config'][:3] == child['config']
    assert overlay(cont) == {'branches': {'jepa': {'resume_mode': 'exact', 'phase_c': {'resume_from': 'auto'}}}}
    assert cont['extension'] == {'mode': 'continue', 'parentRunId': child['id']}

    # Continuing a continuation replaces the earlier continue overlay rather than stacking it.
    finish(ctx, cont['id'], 'failed')
    write_outputs(ctx, cont['id'], label='j40d_plus200', run_name='p40d_plus200', epochs=(350,), freeze=None,
                  min_moving=366, max_moving=466, total=500)
    again = (await call(ctx, 'POST', f'/api/runs/{cont["id"]}/extend', {'mode': 'continue'})).json()
    assert len(again['config']) == 4

    # Forking the child needs a lineage, drops all earlier overlays and avoids existing names.
    res = await call(ctx, 'POST', f'/api/runs/{child["id"]}/extend', {'mode': 'fork', 'fromEpoch': 301, 'moreEpochs': 200})
    assert res.status_code == 422
    assert 'set lineage' in res.json()['details'][0]
    res = await call(
        ctx, 'POST', f'/api/runs/{child["id"]}/extend',
        {'mode': 'fork', 'lineage': 'j40d_plus200', 'fromEpoch': 301, 'moreEpochs': 200},
    )
    assert res.status_code == 201, res.text
    grand = res.json()
    assert grand['config'][:2] == parent['config'] and len(grand['config']) == 3
    jepa = overlay(grand)['branches']['jepa']
    assert jepa['artifact_label'] == 'j40d_plus200_plus200'
    assert jepa['prototype_stabilization'] == {'min_moving_epochs': 502, 'max_moving_epochs': 602}
    assert jepa['epochs'] == 636
    # Forking the original history again by the same amount gets a numbered name.
    res = await call(
        ctx, 'POST', f'/api/runs/{child["id"]}/extend', {'mode': 'fork', 'lineage': 'j40d', 'fromEpoch': 164, 'moreEpochs': 200}
    )
    assert overlay(res.json())['branches']['jepa']['artifact_label'] == 'j40d_plus200_2'
    assert overlay(res.json())['run']['name'] == 'p40d_plus200_2'


@pytest.mark.parametrize(
    'body, message',
    [
        ({'mode': 'fork', 'fromEpoch': 166, 'moreEpochs': 10}, 'froze at epoch 166'),
        ({'mode': 'fork', 'fromEpoch': 100, 'moreEpochs': 10}, 'no checkpoint for epoch 100 (available: 164, 165, 166, 167)'),
        ({'mode': 'fork', 'fromEpoch': 165, 'moreEpochs': 10, 'maxMovingEpochs': 170}, 'must be at least 176'),
        ({'mode': 'fork', 'fromEpoch': 165, 'moreEpochs': 10, 'artifactLabel': 'j40d'}, 'already used'),
        ({'mode': 'fork', 'fromEpoch': 165, 'moreEpochs': 10, 'lineage': 'nope'}, 'no lineage nope'),
        (
            {'mode': 'fork', 'fromEpoch': 165, 'moreEpochs': 10, 'trainer': {'bucket': 'giskard-artifacts', 'key': OLD_WHEEL}},
            'giskard_trainer 0.6.1 or newer',
        ),
    ],
)
async def test_rejects_forks_the_trainer_cannot_do(ctx, body, message):
    parent = await parent_run(ctx)
    res = await call(ctx, 'POST', f'/api/runs/{parent["id"]}/extend', body)
    assert res.status_code == 422, res.text
    assert res.json()['error'] == 'not_extendable'
    assert message in res.json()['details'][0]


@pytest.mark.parametrize(
    'body',
    [
        {'mode': 'fork', 'fromEpoch': 165},
        {'mode': 'continue', 'fromEpoch': 165},
        {'mode': 'other'},
        {'mode': 'fork', 'fromEpoch': 165, 'moreEpochs': 1, 'artifactLabel': '../x'},
    ],
)
async def test_validates_the_extend_request(ctx, body):
    parent = await parent_run(ctx)
    assert (await call(ctx, 'POST', f'/api/runs/{parent["id"]}/extend', body)).status_code == 400


async def test_only_finished_runs_with_checkpoints_can_be_extended(ctx):
    res = await call(ctx, 'POST', '/api/runs', valid_run())
    draft = res.json()
    assert (await call(ctx, 'GET', f'/api/runs/{draft["id"]}/checkpoints')).status_code == 409
    assert (await call(ctx, 'POST', f'/api/runs/{draft["id"]}/extend', {'mode': 'continue'})).status_code == 409
    finish(ctx, draft['id'], 'aborted')
    res = await call(ctx, 'POST', f'/api/runs/{draft["id"]}/extend', {'mode': 'continue'})
    assert res.status_code == 409 and res.json()['error'] == 'not_extendable'
    assert (await call(ctx, 'GET', f'/api/runs/{draft["id"]}/checkpoints')).json()['lineages'] == []


async def test_continue_needs_a_latest_checkpoint(ctx):
    parent = await parent_run(ctx, latest=False)
    res = await call(ctx, 'POST', f'/api/runs/{parent["id"]}/extend', {'mode': 'continue'})
    assert res.status_code == 422
    assert 'jepa.resume.latest.ckpt' in res.json()['details'][0]


async def test_reports_storage_failures(ctx):
    parent = await parent_run(ctx)
    ctx.storage.fail_lists = True
    res = await call(ctx, 'GET', f'/api/runs/{parent["id"]}/checkpoints')
    assert res.status_code == 502


def test_parses_trainer_versions():
    assert trainer_version('wheels/giskard_trainer-0.6.1-py3-none-any.whl') == ('giskard_trainer', (0, 6, 1))
    assert trainer_version('w/giskard_trainer-0.7.0rc1-py3-none-any.whl') == ('giskard_trainer', (0, 7, 0))
    assert trainer_version('w/x.whl') is None
