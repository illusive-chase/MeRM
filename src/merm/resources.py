"""Download catalog resources from Hugging Face at a pinned revision and verify their SHA256."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import re


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def relative_file(value):
    path = PurePosixPath(value)
    if not value or path.is_absolute() or '..' in path.parts or '\\' in value:
        raise ValueError(f'invalid relative resource path: {value}')
    return path


@dataclass(frozen=True)
class Resource:
    repo_id: str
    repo_type: str
    revision: str
    license: str
    files: dict[str, str]
    status: str = 'todo'

    def validate(self):
        if self.status != 'ready' or 'TODO' in self.repo_id:
            raise ValueError('resource is not marked ready in the catalog')
        if self.repo_type not in {'model', 'dataset'} or not re.fullmatch(r'[0-9a-f]{40}', self.revision):
            raise ValueError('repo_type must be model/dataset and revision a 40-character commit hash')
        if not self.files or not self.license or 'TODO' in self.license:
            raise ValueError('resource must list its files and license')
        for name, digest in self.files.items():
            relative_file(name)
            if not re.fullmatch(r'[0-9a-f]{64}', digest):
                raise ValueError(f'missing SHA256 for {name}')


def fetch(catalog, name, destination, offline=False):
    from huggingface_hub import hf_hub_download
    resource = Resource(**json.loads(Path(catalog).read_text())[name])
    resource.validate()
    root = Path(destination)
    if root.is_symlink():
        raise ValueError('destination must not be a symlink')
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve()
    for filename, digest in resource.files.items():
        path = root / filename
        if not path.resolve().is_relative_to(root) or path.is_symlink():
            raise ValueError(f'resource path escapes the destination: {filename}')
        if path.exists():
            if sha256(path) != digest:
                raise ValueError(f'existing file has a different SHA256, refusing to overwrite: {path}')
            continue
        cached = hf_hub_download(resource.repo_id, filename, repo_type=resource.repo_type,
                                 revision=resource.revision, local_files_only=offline)
        if sha256(cached) != digest:
            raise ValueError(f'downloaded file failed SHA256 verification: {filename}')
        path.parent.mkdir(parents=True, exist_ok=True)
        with Path(cached).open('rb') as src, path.open('xb') as dst:
            import shutil
            shutil.copyfileobj(src, dst)
    return root
