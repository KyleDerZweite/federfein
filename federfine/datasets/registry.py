"""Move one reviewed dataset or adapter through Hub repositories."""

import argparse
import json
from pathlib import Path
from federfine.training.train import load_pairs, read_rows
from federfine.datasets.fidelity import check_public


def require_private(api, repo, kind):
    if api.repo_info(repo_id=repo, repo_type=kind).private is not True:
        raise ValueError(f"Expected a private {kind} repository")


def upload_pairs(api, repo, path, allow_public=False):
    pairs = load_pairs([path])
    if allow_public:
        check_public(read_rows(path))
    content = "".join(
        json.dumps({**json.loads(prompt), "target": target}, ensure_ascii=False) + "\n"
        for prompt, target in pairs
    )
    if not allow_public:
        require_private(api, repo, "dataset")
    return api.upload_file(
        path_or_fileobj=content.encode(),
        path_in_repo="train.jsonl",
        repo_id=repo,
        repo_type="dataset",
        commit_message="Update reviewed cleanup pairs",
    )


def upload_adapter(api, repo, folder, allow_public=False):
    if (
        not (folder / "adapter_model.safetensors").is_file()
        or not (folder / "adapter_config.json").is_file()
    ):
        raise ValueError("Incomplete adapter")
    if not allow_public:
        require_private(api, repo, "model")
    return api.upload_folder(
        folder_path=folder,
        repo_id=repo,
        repo_type="model",
        allow_patterns=[
            "adapter_config.json",
            "adapter_model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
        ],
        commit_message="Save cleanup adapter",
    )


if __name__ == "__main__":
    from huggingface_hub import HfApi

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo")
    parser.add_argument("file", type=Path)
    parser.add_argument("--public", action="store_true")
    args = parser.parse_args()
    print(
        upload_pairs(
            HfApi(token=True), args.repo, args.file, allow_public=args.public
        ).oid
    )
