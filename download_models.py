import argparse
import hashlib
import json
import os
import re

from pathlib import Path

import torch

from huggingface_hub import HfApi, hf_hub_download

from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights
)

from torchvision.models.segmentation import (
    DeepLabV3_ResNet50_Weights
)

BASE = Path(__file__).resolve().parent

CHECKPOINTS = BASE / "checkpoints"

MANIFEST = BASE / "model_manifest.json"

HF_MODELS = [
    {
        "repo": "mattmdjaga/segformer_b2_clothes",
        "revision": "fc92b3abe7b123c814ca7910683151f2b7b7281e",
        "folder": "segformer_b2_clothes",
        "files": [
            "config.json",
            "preprocessor_config.json",
            "model.safetensors"
        ]
    },
    {
        "repo": "openai/clip-vit-base-patch32",
        "revision": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        "folder": "clip-vit-base-patch32",
        "files": [
            "config.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "merges.txt",
            "vocab.json",
            "pytorch_model.bin"
        ]
    }
]

TV_MODELS = [
    (
        "Faster R-CNN",
        FasterRCNN_ResNet50_FPN_Weights.COCO_V1
    ),
    (
        "DeepLabV3",
        DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
    )
]


def sha256(path):

    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def verify(path, expected):

    return (
        path.is_file()
        and path.stat().st_size == expected["size"]
        and sha256(path) == expected["sha256"]
    )


def build_manifest():

    api = HfApi()

    records = []

    for model in HF_MODELS:

        print("Checking metadata:", model["repo"])

        info = api.model_info(
            model["repo"],
            revision=model["revision"],
            files_metadata=True
        )

        metadata = {
            item.rfilename: item
            for item in info.siblings
        }

        for name in model["files"]:

            remote = metadata[name]

            if remote.lfs and remote.lfs.sha256:

                digest = remote.lfs.sha256

            else:

                # Verify small configuration files
                # against the pinned remote revision.

                reference = Path(hf_hub_download(
                    repo_id=model["repo"],
                    filename=name,
                    revision=model["revision"]
                ))

                digest = sha256(reference)

            records.append({
                "type": "huggingface",
                "repo": model["repo"],
                "revision": model["revision"],
                "folder": model["folder"],
                "filename": name,
                "size": remote.size,
                "sha256": digest
            })

    return records


def ensure_hf(record, offline):

    folder = CHECKPOINTS / record["folder"]
    folder.mkdir(parents=True, exist_ok=True)

    path = folder / record["filename"]

    if verify(path, record):

        print("VERIFIED:", path.name)
        return

    if offline:

        raise RuntimeError(
            f"Missing or invalid file: {path}"
        )

    print("Downloading:", record["repo"], path.name)

    downloaded = Path(hf_hub_download(
        repo_id=record["repo"],
        filename=record["filename"],
        revision=record["revision"],
        local_dir=str(folder),
        force_download=True
    ))

    if not verify(downloaded, record):

        raise RuntimeError(
            f"Integrity check failed: {downloaded}"
        )

    print("VERIFIED:", downloaded.name)


def ensure_torchvision(offline):

    cache = Path(torch.hub.get_dir()) / "checkpoints"

    cache.mkdir(parents=True, exist_ok=True)

    for name, weights in TV_MODELS:

        filename = weights.url.rsplit("/", 1)[-1]

        path = cache / filename

        match = re.search(
            r"-([a-f0-9]{8,64})\.pth$",
            filename
        )

        if match is None:

            raise RuntimeError(
                f"No checksum prefix: {filename}"
            )

        prefix = match.group(1)

        if (
            path.is_file()
            and sha256(path).startswith(prefix)
        ):

            print("VERIFIED:", name)
            continue

        if offline:

            raise RuntimeError(
                f"Missing or invalid model: {path}"
            )

        temporary = path.with_suffix(".pth.partial")

        try:

            torch.hub.download_url_to_file(
                weights.url,
                str(temporary),
                hash_prefix=prefix,
                progress=True
            )

            os.replace(temporary, path)

        finally:

            if temporary.exists():
                temporary.unlink()

        assert sha256(path).startswith(prefix)

        print("VERIFIED:", name)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify local files without network access"
    )

    args = parser.parse_args()

    if MANIFEST.is_file():

        records = json.loads(
            MANIFEST.read_text(encoding="utf-8")
        )

    else:

        if args.verify_only:

            raise FileNotFoundError(
                "model_manifest.json is missing"
            )

        records = build_manifest()

    for record in records:

        ensure_hf(record, args.verify_only)

    ensure_torchvision(args.verify_only)

    if not MANIFEST.is_file():

        MANIFEST.write_text(
            json.dumps(records, indent=2),
            encoding="utf-8"
        )

    print("\nAll four model checkpoints: PASSED")


if __name__ == "__main__":

    main()
