"""Run automatic hardware profiling and joint relaxation on a visible GPU."""
import argparse
import json
import os
from pathlib import Path

from .adaptive import GraphCost
from .automatic import AutoPool
from .gpu import create_resource, detect_device
from .pool import cpu_capacity
from .profiles import ProfileStore, default_directory, identity
from .run_mace import _prepare_graphs, graph_metadata, model_cache


def paths(folder, manifest, limit):
    if folder is not None:
        names = sorted(folder.glob('*.cif'))
    else:
        entries = json.loads(manifest.read_text(encoding='utf-8-sig'))
        if not isinstance(entries, list) or not all(isinstance(s,str) and s for s in entries):
            raise ValueError('Expected a list of CIF paths')
        names = [manifest.parent/s for s in entries]
    files = [str(p.resolve()) for p in names[:limit]]
    if not files or len(set(files))!=len(files):
        raise ValueError('Empty input or duplicate CIF paths')
    for f in files:
        if not Path(f).is_file():
            raise FileNotFoundError(f)
    return files


def adapter(model, device):
    if device['backend']=='hip':
        if model!='mace':
            raise ValueError('HIP supports the FastEq MACE adapter only')
        from .adapters.hip_mace import validate_hip_mace
        validate_hip_mace()
        return 'relaxos.adapters.hip_mace:HygonRunner', GraphCost((.15,.22,.31,0),.14)
    if model=='matris':
        from .adapters.matris_runner import matris_cost
        return 'relaxos.adapters.matris_runner:MatRISRunner', matris_cost()
    if model=='chgnet':
        return 'relaxos.adapters.chgnet_runner:CHGNetRunner', GraphCost()
    return 'relaxos.adapters.mace_runner:MACERunner', GraphCost((.15,.12,.18,0),.12)


def _prepare(manifest, model):
    if model=='chgnet':
        from .run_chgnet import prepare_manifest
        return prepare_manifest(manifest)
    metadata = graph_metadata
    if model=='matris':
        from .adapters.matris_runner import graph_metadata as metadata
    return _prepare_graphs(manifest,metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--input-dir', type=Path, help='Read *.cif in filename order')
    source.add_argument('--manifest', type=Path, help='Ordered JSON list of input paths')
    parser.add_argument('--model', choices=('mace','matris','chgnet'), default='mace')
    parser.add_argument('--checkpoint', type=Path, help='Local MACE or MatRIS weights')
    parser.add_argument('--gpu', type=int, default=0, help='Logical index within visible devices')
    parser.add_argument('--backend', choices=('auto','hip','cuda'), default='auto')
    parser.add_argument('--profiles-dir', type=Path, default=default_directory())
    parser.add_argument('--refresh-profile', action='store_true', help='Recalibrate on this device')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, help='Only read the first N inputs')
    parser.add_argument('--ceiling', type=int, default=16, help='Worker safety ceiling')
    parser.add_argument('--probe-steps', type=int, default=8, help='Disposable probe length')
    args = parser.parse_args(argv)
    if min(args.ceiling,args.probe_steps,args.limit if args.limit is not None else 1)<1:
        parser.error('Limits and probe steps must be positive')
    if args.model=='chgnet':
        if args.checkpoint:
            parser.error('CHGNet uses the packaged default model')
    else:
        key = args.model.upper()+'_CHECKPOINT'
        cp = args.checkpoint or os.environ.get(key)
        if not cp or not Path(cp).is_file():
            parser.error(f'Supply --checkpoint or {key} for {args.model}')
        args.checkpoint = Path(cp).resolve()
    out = args.output.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error('Use an empty output directory')
    try:
        files = paths(args.input_dir,args.manifest,args.limit)
        device = detect_device(args.gpu,args.backend)
        runner,cost = adapter(args.model,device)
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        parser.error(str(exc))
    key = identity(device,args.model,args.checkpoint)
    key['probe_steps'] = args.probe_steps
    store = ProfileStore(args.profiles_dir.resolve(),key)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out/'input.json'
    manifest.write_text(json.dumps(files))
    (out/'device.json').write_text(json.dumps(device,indent=2))
    print('Selected',device['device'],device['backend'],device['uuid'],flush=True)
    print('Profile',store.path,flush=True)
    items = _prepare(manifest,args.model)
    (out/'prepared_manifest.json').write_text(json.dumps(items))
    ceiling = min(args.ceiling,cpu_capacity())
    hip = device['backend']=='hip'
    resource = create_resource(out,device=device,model=cost,ceiling=ceiling)
    try:
        with model_cache(not hip and args.model=='mace' and ceiling>1) as cache:
            # A reused forkserver can predate this invocation's environment.
            context = dict(model_cache_dir=cache, batched_frechet=True, torch_threads=1)
            if args.checkpoint is not None:
                context['checkpoint'] = str(args.checkpoint)
            if args.model == 'matris':
                context['matris_options'] = key['matris_options']
            pool = AutoPool(runner,resource,out,store=store,refresh=args.refresh_profile,
                            context=context,
                            model=cost,ceiling=ceiling,cell_slots=0 if hip else 3,
                            probe_steps=args.probe_steps,timeout=2000 if hip else 1200,
                            start_method='forkserver',preload=('torch','numpy','ase.io'),
                            max_standby=2 if args.model=='mace' else 0)
            summary = pool.run(items)
            print(json.dumps(summary, indent=2),flush=True)
            return summary
    finally:
        resource.close()


if __name__=='__main__':
    main()
