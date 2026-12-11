"""Freeze, then score all registered reading analyses from a verified score export."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import audit_evidence_reading_width as width
import audit_explanation_admission_budget as explanation
import audit_explanation_rank_retention as retention
import audit_support_disjoint_width as disjoint
import audit_width_allocation as allocation
from conditional_residual_retrieval import file_sha, load
import eval_external_evidence_width as external


NATIVE = 'native-183'
EXTERNAL = 'external'
MANIFEST = 'manifest.json'
WIDTH = 'width-predictions.json.gz'
ALLOCATION = 'width-allocations.json.gz'
EXPLANATION = 'explanation-budget-predictions.json.gz'
RETENTION = 'explanation-retained-rank-predictions.json.gz'
EXTERNAL_RANKS = 'predictions.json.gz'
FROZEN_FILES = {NATIVE:(WIDTH,ALLOCATION,EXPLANATION,RETENTION),EXTERNAL:(EXTERNAL_RANKS,)}


def report(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8',newline='\n')


def commit_packet(destination, write):
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f'Preserve existing packet at {destination}')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.reading-',dir=destination.parent) as scratch:
        packet = Path(scratch)/'packet'
        packet.mkdir()
        write(packet)
        if destination.exists():
            raise FileExistsError(f'Preserve existing packet at {destination}')
        packet.rename(destination)
    print('Written',destination,flush=True)


def fingerprints(args, **paths):
    return {name:file_sha(path) for name,path in dict(lock=args.lock,physical_measurement=args.measurement,**paths).items()}


def seal(args, folder, kind, inputs, **extra):
    if inputs != fingerprints(args,**extra):
        raise ValueError('An input changed during the ranking freeze')
    payload = {name:file_sha(folder/name) for name in FROZEN_FILES[kind]}
    report(folder/MANIFEST,dict(kind=kind,inputs=inputs,predictions=payload))


def verify(args, kind):
    manifest_path = args.frozen/MANIFEST
    manifest = json.loads(manifest_path.read_bytes())
    if (manifest['kind'] != kind or manifest['inputs']['lock'] != file_sha(args.lock)
            or manifest['predictions'].keys() != set(FROZEN_FILES[kind])):
        raise ValueError('The input lock or frozen analyses differ from the packet manifest')
    for name, hash_value in manifest['predictions'].items():
        if file_sha(args.frozen/name) != hash_value:
            raise ValueError(f'Frozen predictions changed: {name}')
    return file_sha(manifest_path)


def freeze_native(args, folder):
    inputs = fingerprints(args,allocation_fit=args.fit)
    locked = load(args.lock)
    fit = load(args.fit)
    if locked['panel'] != disjoint.PANEL or file_sha(args.lock) != fit['holdout_lock_sha256']:
        raise ValueError('Expected the locked 183-question panel and its already fitted allocation models')
    width.predict(SimpleNamespace(lock=args.lock,full=args.measurement,narrow=None,reuse_direct_stage=False,output=folder/WIDTH))
    allocation.freeze(SimpleNamespace(predictions=folder/WIDTH,fit=args.fit,output=folder/ALLOCATION))
    explanation.freeze(SimpleNamespace(source=folder/WIDTH,output=folder/EXPLANATION))
    retention.freeze(SimpleNamespace(source=folder/EXPLANATION,output=folder/RETENTION))
    seal(args,folder,NATIVE,inputs,allocation_fit=args.fit)


def score_native(args, folder):
    frozen_sha = verify(args,NATIVE)
    frozen = args.frozen
    width_result = folder/'width-results.json.gz'
    width.evaluate(SimpleNamespace(predictions=frozen/WIDTH,data_root=args.data_root,output=width_result))
    disjoint.adjudicate(SimpleNamespace(lock=args.lock,predictions=frozen/WIDTH,results=width_result,
                                        output=folder/'width-decision.json.gz'))
    allocation.score(SimpleNamespace(predictions=frozen/WIDTH,choices=frozen/ALLOCATION,results=width_result,
                                      data_root=args.data_root,output=folder/'allocation-results.json.gz'))
    explanation.evaluate(SimpleNamespace(predictions=frozen/EXPLANATION,data_root=args.data_root,
                                          output=folder/'explanation-budget-results.json.gz'))
    retention.evaluate(SimpleNamespace(predictions=frozen/RETENTION,data_root=args.data_root,
                                        output=folder/'retained-rank-results.json.gz'))
    studies = {'fixed_width':'width-decision.json.gz','width_allocation':'allocation-results.json.gz',
               'explanation_budget':'explanation-budget-results.json.gz','retained_rank':'retained-rank-results.json.gz'}
    gates = {name:load(folder/path)['advance'] for name,path in studies.items()}
    if verify(args,NATIVE) != frozen_sha:
        raise ValueError('The native prediction manifest changed during scoring')
    report(folder/MANIFEST,dict(kind=NATIVE,frozen_manifest_sha256=frozen_sha,study_decisions=gates,
                                files={p.name:file_sha(p) for p in sorted(folder.glob('*.json.gz'))}))


def freeze_external(args, folder):
    inputs = fingerprints(args)
    external.predict(SimpleNamespace(lock=args.lock,measurement=args.measurement,output=folder/EXTERNAL_RANKS))
    seal(args,folder,EXTERNAL,inputs)


def score_external(args, folder):
    frozen_sha = verify(args,EXTERNAL)
    output = folder/'results.json.gz'
    external.score(SimpleNamespace(lock=args.lock,predictions=args.frozen/EXTERNAL_RANKS,archive_dir=args.archive_dir,
                                    external=args.external,output=output))
    value = load(output)
    if verify(args,EXTERNAL) != frozen_sha:
        raise ValueError('The independent prediction manifest changed during scoring')
    report(folder/MANIFEST,dict(kind=EXTERNAL,dataset=value['dataset'],frozen_manifest_sha256=frozen_sha,
                                meets_criterion=value['meets_criterion'],files={output.name:file_sha(output)}))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='phase',required=True)
    for operation, flags, action in (
        ('freeze-native',('measurement','fit'),freeze_native),
        ('score-native',('frozen','data-root'),score_native),
        ('freeze-external',('measurement',),freeze_external),
        ('score-external',('frozen','archive-dir','external'),score_external),
    ):
        sub = commands.add_parser(operation)
        for name in ('lock',*flags,'output'):
            sub.add_argument('--'+name,type=Path,required=True)
        sub.set_defaults(action=action)
    args = cli.parse_args()
    commit_packet(args.output,lambda folder:args.action(args,folder))


if __name__=='__main__':
    main()
