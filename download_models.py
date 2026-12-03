
from pathlib import Path
from huggingface_hub import snapshot_download


MODELS = {
    "feel-it-sentiment": (
        "MilaNLProc/feel-it-italian-sentiment"
    ),
    "cardiffnlp": (
        "cardiffnlp/twitter-xlm-roberta-base-sentiment"
    ),
    "neuraly": (
        "neuraly/bert-base-italian-cased-sentiment"
    ),
}

BASE_DIR = Path("models")


def main():
    BASE_DIR.mkdir(exist_ok=True)

    for folder, repo_id in MODELS.items():
        destination = BASE_DIR / folder

        print(f"\nDownloading: {repo_id}")

        snapshot_download(
            repo_id=repo_id,
            local_dir=str(destination),
        )

        print(f"Saved in: {destination}")

    print("\nAll models downloaded.")


if __name__ == "__main__":
    main()
