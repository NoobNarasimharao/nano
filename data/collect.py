import os

os.environ.setdefault(
    "HF_HOME",
    os.path.abspath("datasets/cache")
)

import json
import yaml
import sqlite3
import hashlib
import argparse

from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset

from data.clean import clean_text


def load_config():

    with open(
        "configs/datasets.yaml",
        encoding="utf-8"
    ) as file:

        return yaml.safe_load(file)


def open_database(output):

    database = sqlite3.connect(
    output / "dedup.sqlite",
    timeout=120.0
)

    database.execute("PRAGMA busy_timeout=120000")
    database.execute("PRAGMA synchronous=NORMAL")

    database.execute(
        "PRAGMA journal_mode=WAL"
    )

    database.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            hash TEXT PRIMARY KEY,
            source TEXT NOT NULL
        )
        """
    )

    database.commit()

    return database


def collect_source(
    name,
    source,
    config,
    database,
    target_mb=None
):

    output = Path(config["output_dir"])

    path = output / f"{name}.jsonl"

    temporary = output / f"{name}.partial"

    target_mb = (
        target_mb
        if target_mb is not None
        else source["target_mb"]
    )

    target_bytes = int(
        target_mb * 1024 * 1024
    )

    if path.exists():

        print(
            f"{name} already collected."
        )

        return

    database.execute(
        "DELETE FROM documents WHERE source=?",
        (name,)
    )

    database.commit()

    kwargs = {
        "path": source["repo"],
        "split": source.get("split", "train"),
        "streaming": True
    }

    if "config" in source:

        kwargs["name"] = source["config"]

    if "data_files" in source:

        kwargs["data_files"] = source["data_files"]
    if "data_dir" in source:

        kwargs["data_dir"] = source["data_dir"]

    print("\n" + "=" * 60)
    print("Source:", name)
    print("Repository:", source["repo"])
    print("Target:", target_mb, "MB")
    print("=" * 60)
    if "encoding" in source:
        kwargs["encoding"] = source["encoding"]
    dataset = load_dataset(**kwargs)

    total_bytes = 0
    accepted = 0
    rejected = 0
    duplicates = 0

    progress = tqdm(
        total=target_bytes,
        unit="B",
        unit_scale=True,
        desc=name
    )

    try:

        with open(
            temporary,
            "w",
            encoding="utf-8"
        ) as file:

            for scanned, row in enumerate(dataset, start=1):

                if scanned % 100 == 0:
                    progress.set_postfix(scanned=scanned,accepted=accepted,rejected=rejected,duplicates=duplicates)
                field = source["field"]

                if field not in row:

                    raise KeyError(
                        f"Missing field {field}. "
                        f"Available: {list(row)}"
                    )

                license_name = str(
                    row.get(
                        "license",
                        source.get("license", "")
                    )
                ).lower()

                allowed = source.get(
                    "allowed_licenses"
                )

                if allowed and license_name not in allowed:

                    rejected += 1
                    continue

                text = clean_text(
                    row[field],
                    language=source["language"],
                    min_chars=config["min_chars"],
                    max_chars=config["max_chars"]
                )

                if text is None:

                    rejected += 1
                    continue

                encoded = text.encode("utf-8")

                digest = hashlib.sha256(
                    encoded
                ).hexdigest()

                cursor = database.execute(
                    """
                    INSERT OR IGNORE
                    INTO documents
                    VALUES (?, ?)
                    """,
                    (digest, name)
                )

                if cursor.rowcount == 0:

                    duplicates += 1
                    continue

                record = {
                    "id": digest,
                    "text": text,
                    "source": name,
                    "repository": source["repo"],
                    "language": source["language"],
                    "category": source["category"],
                    "license": license_name
                }

                for key in [
                    "url",
                    "repo_name",
                    "path",
                    "id"
                ]:

                    if row.get(key) is not None:

                        record[f"original_{key}"] = (
                            str(row[key])
                        )

                file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

                accepted += 1
                total_bytes += len(encoded)

                progress.update(len(encoded))

                if accepted % 1000 == 0:

                    database.commit()
                    file.flush()

                    progress.set_postfix(
                        accepted=accepted,
                        rejected=rejected,
                        duplicates=duplicates
                    )

                if total_bytes >= target_bytes:

                    break

        database.commit()

        if accepted == 0:

            raise RuntimeError(
                f"No valid documents from {name}"
            )

        temporary.replace(path)

    finally:

        progress.close()

    report = {
        "source": name,
        "accepted": accepted,
        "rejected": rejected,
        "duplicates": duplicates,
        "text_bytes": total_bytes,
        "text_mb": round(
            total_bytes / 1024**2, 2
        ),
        "target_reached": total_bytes >= target_bytes
    }

    report_dir = Path("datasets/reports")

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        report_dir / f"{name}.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print(json.dumps(report, indent=4))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        default="all"
    )

    parser.add_argument(
        "--target-mb",
        type=float,
        default=None
    )

    args = parser.parse_args()

    if args.target_mb is not None and args.target_mb <= 0:

        parser.error(
            "--target-mb must be positive"
        )

    config = load_config()

    sources = config["sources"]

    if args.source != "all" and args.source not in sources:

        parser.error(
            f"Available sources: {list(sources)}"
        )

    output = Path(config["output_dir"])

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    database = open_database(output)

    try:

        for name, source in sources.items():

            if args.source not in ("all", name):

                continue

            collect_source(
                name,
                source,
                config,
                database,
                args.target_mb
            )

    finally:

        database.close()


if __name__ == "__main__":

    main()