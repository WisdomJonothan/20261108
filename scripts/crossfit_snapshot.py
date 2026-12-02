"""Lossless BF16 trainable-weight snapshots with a full-state identity check."""
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def full_state_sha256(model):
    digest = hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        header = json.dumps([name,str(tensor.dtype),list(tensor.shape)],separators=(',',':')).encode()
        digest.update(len(header).to_bytes(8,'big'))
        digest.update(header)
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def weight_file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def save_snapshot(model, base, output):
    output = Path(output)
    assert not output.exists() and not output.with_suffix('.json').exists()
    updated = {k:v.detach().cpu().contiguous() for k,v in model.named_parameters() if v.requires_grad}
    assert updated and all(v.dtype==torch.bfloat16 for v in updated.values())
    assert len(updated)<len(list(model.named_parameters()))
    temp = output.with_suffix('.tmp')
    save_file(updated,str(temp))
    temp.replace(output)
    info = dict(base_sha256=weight_file_sha(Path(base)/'model.safetensors'),
        snapshot_sha256=weight_file_sha(output),full_state_sha256=full_state_sha256(model),
        tensor_names=sorted(updated),weights=sum(v.numel() for v in updated.values()),dtype='bfloat16')
    output.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
    return info['full_state_sha256']


def restore_snapshot(model, base_hash, snapshot):
    info = json.loads(snapshot.with_suffix('.json').read_text())
    assert info['dtype']=='bfloat16' and info['base_sha256']==base_hash
    assert info['snapshot_sha256']==weight_file_sha(snapshot)
    updated = load_file(str(snapshot))
    assert sorted(updated)==info['tensor_names']
    named = dict(model.named_parameters())
    with torch.no_grad():
        for name,tensor in updated.items():
            assert tensor.dtype==named[name].dtype==torch.bfloat16 and tensor.shape==named[name].shape
            named[name].copy_(tensor)
    assert full_state_sha256(model)==info['full_state_sha256']
    return info
