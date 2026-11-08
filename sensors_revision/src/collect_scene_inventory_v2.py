"""Collect true scene object presence from live AI2-THOR metadata (offline only).

Does not replace original inventory or feed global knowledge to policy. Writes to
new revision output files. Run a small 4-scene pilot before all 40 scenes.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def read_targets(path):
    obj = json.loads(Path(path).read_text(encoding='utf-8'))
    if isinstance(obj, list):
        out = obj
    elif isinstance(obj, dict):
        out = obj.get('target_types')
    else:
        out = None
    if not isinstance(out, list) or not out or not all(isinstance(v, str) for v in out):
        raise ValueError('Target type definition must be a non-empty list of strings')
    if len(out) != len(set(out)):
        raise ValueError('Duplicate target types')
    return out


def collect(args):
    from ai2thor.controller import Controller
    status = json.loads(Path(args.batch_status).read_text(encoding='utf-8'))
    if status.get('status') != 'PASS' or len(status.get('done', [])) != 40:
        raise ValueError('Expected independently completed 40-scene training RGB batch')
    scenes = [r['scene'] for r in status['done']]
    scenes = scenes[:args.limit] if args.limit else scenes
    targets = read_targets(args.targets)
    result = {}
    controller = None
    try:
        for i, scene in enumerate(scenes, 1):
            if controller is None:
                controller = Controller(scene=scene, gridSize=args.grid_size, platform=args.platform,
                    renderInstanceSegmentation=False, renderDepthImage=False, width=300, height=300)
                event = controller.last_event
            else:
                controller.reset(scene=scene)
                event = controller.last_event
            if not event.metadata.get('lastActionSuccess', False):
                # Reset/Initialize flags may be implementation-dependent; an
                # actual objects list is necessary, not the action status.
                if 'objects' not in event.metadata:
                    raise RuntimeError(f'Reset produced no objects metadata: {scene}')
            objects = event.metadata.get('objects')
            if not isinstance(objects, list) or not objects:
                raise RuntimeError(f'Missing/empty object metadata for {scene}')
            all_types = sorted({str(x['objectType']) for x in objects if isinstance(x, dict) and x.get('objectType')})
            eligible = sorted(set(all_types) & set(targets))
            result[scene] = {'target_types':eligible, 'object_types':eligible,
                             'all_object_types':all_types, 'total_instances':len(objects)}
            print(f'[{i:02d}/{len(scenes)}] {scene}: {len(objects)} instances, {len(eligible)}/{len(targets)} eligible',flush=True)
    finally:
        if controller is not None:
            controller.stop()
    payload = {'source':'AI2THOR_OFFLINE_RAW_OBJECT_METADATA',
               'created_utc':datetime.now(timezone.utc).isoformat(),
               'predefined_target_types':targets, 'num_scenes':len(scenes), 'scenes':result,
               'note':'Never expose inventory to online policy.'}
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite existing inventory: {out}')
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    print('RAW_SCENE_INVENTORY_PASS:',len(scenes),'scenes; output=',out)
    return payload


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch_status',required=True)
    p.add_argument('--targets',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--limit',type=int,default=None)
    p.add_argument('--grid_size',type=float,default=0.25)
    p.add_argument('--platform',default='CloudRendering')
    collect(p.parse_args())

if __name__ == '__main__':
    main()
