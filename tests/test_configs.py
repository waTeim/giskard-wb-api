import json

import pytest

from .conftest import auth, valid_run

pytestmark = pytest.mark.anyio

HEADERS = auth()


async def call(ctx, method, url, payload=None, headers=HEADERS):
    return await ctx.client.request(method, url, headers=headers, json=payload)


async def save_config(ctx, **overrides):
    body = {'name': 'baseline', 'format': 'yaml', 'value': 'epochs: 3\nlr: 0.001\n', **overrides}
    res = await call(ctx, 'POST', '/api/configs', body)
    assert res.status_code == 201, res.text
    return res.json()


async def run_with(ctx, config):
    res = await call(ctx, 'POST', '/api/runs', {**valid_run(), 'config': config})
    assert res.status_code == 201, res.text
    return res.json()


async def start(ctx, run_id):
    res = await call(ctx, 'POST', f'/api/runs/{run_id}/start')
    await ctx.service.idle()
    return res


async def test_creates_reads_lists_updates_and_deletes_a_config(ctx):
    saved = await save_config(ctx, description='first try')
    assert saved['owner']['subject'] == 'alice'
    assert saved['locked'] is False and saved['usedBy'] == []

    assert (await call(ctx, 'GET', f'/api/configs/{saved["id"]}')).json()['value'] == 'epochs: 3\nlr: 0.001\n'
    listing = (await call(ctx, 'GET', '/api/configs?mine=true')).json()
    assert listing['total'] == 1
    assert 'value' not in listing['configs'][0]

    res = await call(ctx, 'PATCH', f'/api/configs/{saved["id"]}', {'format': 'json', 'value': {'epochs': 5}})
    assert res.status_code == 200, res.text
    assert res.json()['format'] == 'json' and res.json()['value'] == {'epochs': 5}
    res = await call(ctx, 'PATCH', f'/api/configs/{saved["id"]}', {'name': 'renamed', 'description': None})
    assert res.json()['name'] == 'renamed' and 'description' not in res.json()

    assert (await call(ctx, 'DELETE', f'/api/configs/{saved["id"]}')).status_code == 204
    assert (await call(ctx, 'GET', f'/api/configs/{saved["id"]}')).status_code == 404


@pytest.mark.parametrize(
    'body',
    [
        {'name': 'x', 'format': 'yaml', 'value': '- a list\n'},
        {'name': 'x', 'format': 'yaml', 'value': 'a: [1,'},
        {'name': 'x', 'format': 'json', 'value': 'not an object'},
        {'name': 'x', 'format': 'toml', 'value': 'a = 1'},
        {'name': '', 'format': 'json', 'value': {}},
        {'name': 'x', 'format': 'json', 'value': {}, 'extra': 1},
    ],
    ids=['yaml-not-mapping', 'invalid-yaml', 'json-not-object', 'bad-format', 'empty-name', 'unknown-field'],
)
async def test_rejects_invalid_configs(ctx, body):
    assert (await call(ctx, 'POST', '/api/configs', body)).status_code == 400


async def test_patch_needs_format_and_value_together(ctx):
    saved = await save_config(ctx)
    res = await call(ctx, 'PATCH', f'/api/configs/{saved["id"]}', {'value': 'epochs: 4\n'})
    assert res.status_code == 400
    assert 'together' in res.text


async def test_a_run_uses_a_saved_config_and_starting_it_locks_the_config(ctx):
    saved = await save_config(ctx)
    run = await run_with(ctx, {'configId': saved['id']})
    assert run['config'] == {'configId': saved['id']}

    # Still editable while only a draft run refers to it; the run picks up the edit.
    await call(ctx, 'PATCH', f'/api/configs/{saved["id"]}', {'format': 'yaml', 'value': 'epochs: 7\n'})
    assert (await start(ctx, run['id'])).status_code == 202

    locked = (await call(ctx, 'GET', f'/api/configs/{saved["id"]}')).json()
    assert locked['locked'] is True and locked['lockedAt'] and locked['usedBy'] == [run['id']]
    _name, task = ctx.sky.launches[0]
    key = task['envs']['GISKARD_CONFIG_1_KEY']
    assert key == f'runs/{run["id"]}/inputs/config.yaml'
    assert ctx.storage.objects[f'minio:giskard-results/{key}'] == 'epochs: 7\n'

    for method, payload in [('PATCH', {'name': 'new'}), ('PATCH', {'format': 'json', 'value': {}}), ('DELETE', None)]:
        res = await call(ctx, method, f'/api/configs/{saved["id"]}', payload)
        assert res.status_code == 409, res.text
        assert res.json()['error'] == 'config_locked'


async def test_a_locked_config_can_be_reused_by_new_runs(ctx):
    saved = await save_config(ctx)
    first = await run_with(ctx, {'configId': saved['id']})
    await start(ctx, first['id'])
    second = await run_with(ctx, [{'configId': saved['id']}, {'format': 'json', 'value': {'lr': 0.1}}])
    assert (await start(ctx, second['id'])).status_code == 202
    assert (await call(ctx, 'GET', f'/api/configs/{saved["id"]}')).json()['usedBy'] == [first['id'], second['id']]
    envs = ctx.sky.launches[1][1]['envs']
    inputs = f'runs/{second["id"]}/inputs/'
    assert [envs['GISKARD_CONFIG_1_KEY'], envs['GISKARD_CONFIG_2_KEY']] == [f'{inputs}config-1.yaml', f'{inputs}config-2.json']
    assert json.loads(ctx.storage.objects[f'minio:giskard-results/{inputs}config-2.json']) == {'lr': 0.1}


async def test_copy_makes_an_editable_config_from_a_locked_one(ctx):
    saved = await save_config(ctx, description='d')
    run = await run_with(ctx, {'configId': saved['id']})
    await start(ctx, run['id'])
    res = await ctx.client.post(f'/api/configs/{saved["id"]}/copy', headers=HEADERS)
    assert res.status_code == 201, res.text
    copy = res.json()
    assert copy['id'] != saved['id'] and copy['name'] == 'baseline (copy)' and copy['description'] == 'd'
    assert copy['locked'] is False and copy['usedBy'] == [] and copy['value'] == saved['value']
    named = await call(ctx, 'POST', f'/api/configs/{saved["id"]}/copy', {'name': 'v2'})
    assert named.json()['name'] == 'v2'
    assert (await call(ctx, 'PATCH', f'/api/configs/{copy["id"]}', {'name': 'edited'})).status_code == 200


async def test_rejects_runs_that_refer_to_a_missing_saved_config(ctx):
    missing = '00000000-0000-4000-8000-000000000000'
    res = await call(ctx, 'POST', '/api/runs', {**valid_run(), 'config': [{'configId': missing}]})
    assert res.status_code == 422
    assert res.json()['details'] == [f'config[0].configId: saved config {missing} does not exist']
    res = await call(ctx, 'POST', '/api/runs', {**valid_run(), 'config': {'configId': 'nope'}})
    assert res.status_code == 400


async def test_start_fails_cleanly_if_the_saved_config_was_deleted(ctx):
    saved = await save_config(ctx)
    run = await run_with(ctx, {'configId': saved['id']})
    assert (await call(ctx, 'DELETE', f'/api/configs/{saved["id"]}')).status_code == 204
    res = await start(ctx, run['id'])
    assert res.status_code == 422
    assert ctx.store.get(run['id'])['execution']['state'] == 'draft'
    assert ctx.sky.launches == []


async def test_the_lock_rolls_back_with_a_failed_run_update(ctx):
    saved = await save_config(ctx)
    run = await run_with(ctx, {'configId': saved['id']})

    def lock_then_fail(r):
        assert ctx.configs.lock_for_run([saved['id']], r['id']) == []
        raise RuntimeError('boom')

    with pytest.raises(RuntimeError):
        ctx.store.update(run['id'], lock_then_fail)
    assert ctx.configs.get(saved['id'])['locked'] is False


async def test_configs_require_authentication(ctx):
    assert (await ctx.client.get('/api/configs')).status_code == 401
    assert (await ctx.client.post('/api/configs', json={'name': 'x', 'format': 'json', 'value': {}})).status_code == 401
