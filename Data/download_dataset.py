import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download


DATA_DIR = Path(__file__).resolve().parent
CONFIG_PATH = DATA_DIR / "dataset_config.json"


def download_file(repo_id, revision, remote_path, local_path):

    local_path.parent.mkdir(parents=True, exist_ok=True)

    cached_path = hf_hub_download(
        repo_id=repo_id, repo_type="dataset", revision=revision, filename=remote_path
    )

    shutil.copyfile(cached_path, local_path)

    print(f"[READY] {local_path.name}")


def main():

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)

    repo_id = config["repo_id"]
    revision = config["revision"]
    recordings = config["recordings"]

    print(f"Dataset: {repo_id}")
    print(f"Revision: {revision}")
    print(f"Recordings: {len(recordings)}")

    download_file(repo_id, revision, "metadata.json", DATA_DIR / "metadata.json")

    for index, recording in enumerate(recordings, start=1):
        recording_id = recording["id"]

        print(f"\n[{index}/{len(recordings)}] {recording_id}")

        download_file(
            repo_id,
            revision,
            f"Video/{recording_id}.mp4",
            DATA_DIR / "videos" / f"{recording_id}.mp4",
        )

        download_file(
            repo_id,
            revision,
            f"MIDI/{recording_id}.mid",
            DATA_DIR / "reference" / f"{recording_id}.mid",
        )

    print("\nDataset download completed successfully.")


if __name__ == "__main__":
    main()
