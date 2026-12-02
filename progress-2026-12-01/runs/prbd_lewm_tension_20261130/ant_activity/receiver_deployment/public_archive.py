"""Lossless public inputs from one real deployment, without model dependencies.

Each operation closes the HDF5 file, so a stopped run's committed prefix can
be opened directly. The empty action dataset takes the first receipt's dtype.
"""
from pathlib import Path

import h5py
import numpy as np


SCHEMA = 'ant_deployment_public_v1'
FIELDS = {'pixels', 'proprio', 'actions', 'goal_rgb', 'raw_indices'}


def _observation(pixels, proprio):
    pixels, proprio = np.asarray(pixels), np.asarray(proprio)
    if pixels.shape != (1, 64, 64, 3) or pixels.dtype != np.uint8:
        raise ValueError('Expected the actual public uint8 RGB [1,64,64,3]')
    if (proprio.shape != (1, 27) or proprio.dtype.kind != 'f'
            or not np.isfinite(proprio).all()):
        raise ValueError('Expected the actual public floating proprio [1,27]')
    return pixels, proprio


def public_archive_root(group, *, run_name=None):
    """Validate the saved prefix; use this root as public_episode.through_root."""
    attrs = group.attrs
    name = attrs.get('run_name')
    root = attrs.get('committed_root')
    if (attrs.get('schema') != SCHEMA or not isinstance(name, str)
            or Path(group.file.filename).name != f'{name}_public.h5'
            or (run_name is not None and name != run_name)
            or not isinstance(root, (int, np.integer)) or not 0 <= root <= 70):
        raise ValueError('Invalid run-bound public archive')
    root = int(root)
    if (set(group) != FIELDS or attrs.get('native_stride') != 5
            or attrs.get('declared_raw_budget') != 350
            or attrs.get('committed_raw_step') != 5*root
            or group['pixels'].shape != (root+1, 64, 64, 3)
            or group['pixels'].dtype != np.uint8
            or group['proprio'].shape != (root+1, 27) or group['proprio'].dtype.kind != 'f'
            or group['actions'].shape != (root, 5, 8) or group['actions'].dtype.kind != 'f'
            or group['goal_rgb'].shape != (64, 64, 3) or group['goal_rgb'].dtype != np.uint8
            or not np.array_equal(group['raw_indices'][:], np.arange(root+1)*5)
            or bool(attrs.get('complete')) != (root == 70)
            or not 5*root <= attrs.get('executed_raw_steps', -1) <= 350
            or attrs.get('uncommitted_controls') != attrs['executed_raw_steps']-5*root):
        raise ValueError('Public archive fields or committed clock disagree')
    return root


class PublicEpisodeArchive:
    def __init__(self, path, *, run_name, task_id, arm, score_mode, pixels, proprio, goal_rgb):
        self.path = Path(path)
        if not run_name or Path(run_name).name != run_name or self.path.name != f'{run_name}_public.h5':
            raise ValueError('The public archive filename must bind its run name')
        pixels, proprio = _observation(pixels, proprio)
        goal = np.asarray(goal_rgb)
        if goal.shape != (1, 64, 64, 3) or goal.dtype != np.uint8:
            raise ValueError('Expected the declared public uint8 goal RGB [1,64,64,3]')
        with h5py.File(self.path, 'x') as file:
            file.attrs.update(schema=SCHEMA, run_name=run_name, task_id=task_id, arm=arm,
                score_mode=score_mode, source='actual reset and completed-block receipt inputs',
                declared_raw_budget=350, native_stride=5, committed_root=0,
                committed_raw_step=0, executed_raw_steps=0, uncommitted_controls=0,
                complete=False, closed=False, run_status='recording')
            file.create_dataset('pixels', data=pixels, maxshape=(None, 64, 64, 3),
                                chunks=(1, 64, 64, 3), compression='gzip', compression_opts=1)
            file.create_dataset('proprio', data=proprio, maxshape=(None, 27), chunks=(1, 27))
            file.create_dataset('actions', shape=(0, 5, 8), maxshape=(None, 5, 8),
                                dtype=np.float32, chunks=(1, 5, 8))
            file.create_dataset('goal_rgb', data=goal[0])
            file.create_dataset('raw_indices', data=np.array([0], dtype=np.int64),
                                maxshape=(None,), chunks=(1,))
            file.flush()

    def append(self, *, raw_step, pixels, proprio, actions):
        pixels, proprio = _observation(pixels, proprio)
        actions = np.asarray(actions)
        if actions.shape != (1, 5, 8) or actions.dtype.kind != 'f' or not np.isfinite(actions).all():
            raise ValueError('Expected five actual floating control vectors [1,5,8]')
        with h5py.File(self.path, 'r+') as file:
            root = public_archive_root(file)
            if (file.attrs['closed'] or type(raw_step) is not int
                    or raw_step != 5*(root+1) or raw_step > 350):
                raise ValueError('Append exactly the next successful five-control receipt')
            if proprio.dtype != file['proprio'].dtype:
                raise ValueError('The actual proprio dtype changed within this run')
            if root and actions.dtype != file['actions'].dtype:
                raise ValueError('The actual control dtype changed within this run')
            clock = {key: file.attrs[key] for key in ('committed_root', 'committed_raw_step',
                     'executed_raw_steps', 'uncommitted_controls', 'complete')}
            action_dtype = file['actions'].dtype
            try:
                if root == 0 and actions.dtype != action_dtype:
                    del file['actions']
                    file.create_dataset('actions', shape=(0, 5, 8), maxshape=(None, 5, 8),
                                        dtype=actions.dtype, chunks=(1, 5, 8))
                for key, value in (('pixels', pixels), ('proprio', proprio), ('actions', actions)):
                    dataset = file[key]
                    size = root+1 if key == 'actions' else root+2
                    dataset.resize(size, axis=0)
                    dataset[-1] = value[0]
                file['raw_indices'].resize(root+2, axis=0)
                file['raw_indices'][-1] = raw_step
                file.attrs.update(committed_raw_step=raw_step, executed_raw_steps=raw_step,
                                  uncommitted_controls=0, complete=raw_step == 350)
                file.flush()
                # Publish the single committed-root marker only after all fields.
                file.attrs['committed_root'] = root+1
                file.flush()
            except Exception as error:
                try:
                    for key in ('pixels', 'proprio', 'actions', 'raw_indices'):
                        if key == 'actions' and root == 0 and (key not in file or file[key].dtype != action_dtype):
                            if key in file:
                                del file[key]
                            file.create_dataset(key, shape=(root, 5, 8), maxshape=(None, 5, 8),
                                                dtype=action_dtype, chunks=(1, 5, 8))
                        else:
                            file[key].resize(root if key == 'actions' else root+1, axis=0)
                    file.attrs.update(clock)
                    file.flush()
                except Exception as rollback_error:
                    raise error from rollback_error
                raise
        return root+1

    def finish(self, *, executed_raw_steps, run_status):
        with h5py.File(self.path, 'r+') as file:
            root = public_archive_root(file)
            if type(executed_raw_steps) is not int or not 5*root <= executed_raw_steps <= 350:
                raise ValueError('Actual execution cannot precede the saved receipt clock')
            file.attrs.update(executed_raw_steps=executed_raw_steps,
                              uncommitted_controls=executed_raw_steps-5*root,
                              closed=True, run_status=str(run_status))
            file.flush()


def finish_public_archive(archive, *, executed_raw_steps, run_status, original_error=None):
    """Keep an active execution error primary; return any secondary finish error."""
    try:
        archive.finish(executed_raw_steps=executed_raw_steps, run_status=run_status)
    except Exception as error:
        if original_error is None:
            raise
        return f'{type(error).__name__}: {error}'
    return None
