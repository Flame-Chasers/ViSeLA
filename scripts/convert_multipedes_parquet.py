#!/usr/bin/env python3
"""Convert the v1.0.0 aligned MultiPedes Parquet release to pretraining JSONL.

The release repeats source_caption (English) in DE, FR and ZH shards. Rows are
joined by corpus, image_id and caption_idx; English is retained once per key.
--image-root resolves image_id, or HAM-PEDES/image_id and WebPerson/image_id
when both corpus directories exist under that root.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
import tempfile


LANGUAGES = ("en", "zh", "fr", "de")
REQUIRED_COLUMNS = ("image_id", "caption_idx", "source_caption", "translated_caption", "target_lang")


def corpus_name(path):
    if "output_v2" in path.parts or "HAM" in path.parts or "HAM-PEDES" in path.parts:
        return "HAM-PEDES"
    if "output_wp_target10m" in path.parts or "WebPerson" in path.parts:
        return "WebPerson"
    return ""


def convert(parquet_dir, image_root, output_dir):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Parquet conversion requires pyarrow; install it with: pip install pyarrow") from exc

    parquet_dir, image_root, output_dir = map(Path, (parquet_dir, image_root, output_dir))
    shards = sorted(parquet_dir.rglob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No Parquet shards found under {parquet_dir}")
    if not image_root.is_dir():
        raise FileNotFoundError(f"Image root not found: {image_root}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.glob("multipedes_*.jsonl")):
        raise FileExistsError(f"Output directory already contains multipedes_*.jsonl: {output_dir}")
    stats = Counter()
    with tempfile.TemporaryDirectory(prefix="multipedes-") as scratch:
        connection = sqlite3.connect(str(Path(scratch) / "captions.sqlite"))
        try:
            connection.execute("CREATE TABLE captions (corpus TEXT, image TEXT, idx INTEGER, lang TEXT, text TEXT, "
                               "PRIMARY KEY (corpus, image, idx, lang)) WITHOUT ROWID")
            for shard in shards:
                table = pq.ParquetFile(shard)
                missing = set(REQUIRED_COLUMNS) - set(table.schema_arrow.names)
                if missing:
                    raise ValueError(f"{shard}: missing columns {sorted(missing)}")
                corpus = corpus_name(shard.relative_to(parquet_dir)) or corpus_name(parquet_dir)
                for batch in table.iter_batches(batch_size=8192, columns=list(REQUIRED_COLUMNS)):
                    for row in batch.to_pylist():
                        stats["input_rows"] += 1
                        image = row["image_id"]
                        if not isinstance(image, str) or not image.strip():
                            raise ValueError(f"{shard}: image_id must be a nonempty relative path")
                        image = image.replace("\\", "/")
                        if Path(image).is_absolute() or ".." in Path(image).parts:
                            raise ValueError(f"{shard}: image_id must stay relative to --image-root: {image!r}")
                        language = str(row["target_lang"]).lower()
                        language = "zh" if language == "ch" else language
                        if language not in LANGUAGES:
                            raise ValueError(f"{shard}: unsupported target_lang {row['target_lang']!r}")
                        index = row["caption_idx"]
                        if not isinstance(index, int) or index < 0:
                            raise ValueError(f"{shard}: caption_idx must be a nonnegative integer")
                        for lang, value in (("en", row["source_caption"]), (language, row["translated_caption"])):
                            stats[f"input_{lang}"] += 1
                            if value is None or (isinstance(value, str) and not value.strip()):
                                stats[f"empty_{lang}"] += 1
                                continue
                            if not isinstance(value, str):
                                raise ValueError(f"{shard}: caption must be a string or null")
                            text = value.strip()
                            previous = connection.execute(
                                "SELECT text FROM captions WHERE corpus=? AND image=? AND idx=? AND lang=?",
                                (corpus, image, index, lang)).fetchone()
                            if previous and previous[0] != text:
                                raise ValueError(f"Conflicting {lang} captions for {corpus}/{image}#{index}")
                            connection.execute("INSERT OR IGNORE INTO captions VALUES (?, ?, ?, ?, ?)",
                                               (corpus, image, index, lang, text))
                    connection.commit()
            cursor = connection.execute("SELECT corpus, image, idx, lang, text FROM captions "
                                        "ORDER BY corpus, image, idx, lang")
            output = None
            current_key = None
            captions = {}

            def write_record(key, values):
                nonlocal output
                if stats["output_records"] % 100000 == 0:
                    if output is not None:
                        output.close()
                    output = (output_dir / f"multipedes_{stats['output_records'] // 100000:05d}.jsonl").open(
                        "w", encoding="utf-8")
                corpus, image, index = key
                branch = image_root / corpus if corpus and (image_root / corpus).is_dir() else image_root
                record = {"binary": str((branch / image).resolve()), "caption": values}
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                stats["output_records"] += 1
                for lang in values:
                    stats[f"output_{lang}"] += 1

            try:
                for corpus, image, index, lang, text in cursor:
                    key = (corpus, image, index)
                    if current_key is not None and key != current_key:
                        write_record(current_key, captions)
                        captions = {}
                    current_key = key
                    captions[lang] = text
                if current_key is not None:
                    write_record(current_key, captions)
            finally:
                if output is not None:
                    output.close()
        finally:
            connection.close()
    print(f"Input: {len(shards)} Parquet shards, {stats['input_rows']} rows")
    for lang in LANGUAGES:
        print(f"{lang}: input caption fields={stats[f'input_{lang}']}, "
              f"empty skipped={stats[f'empty_{lang}']}, output pairs={stats[f'output_{lang}']}")
    print(f"Output: {stats['output_records']} JSONL records, "
          f"{sum(stats[f'output_{lang}'] for lang in LANGUAGES)} image-text pairs")
    return dict(stats)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet-dir", required=True, help="extracted release root, searched recursively")
    parser.add_argument("--image-root", required=True, help="image root containing image_id paths or corpus subdirectories")
    parser.add_argument("--output-dir", required=True, help="directory for multipedes_00000.jsonl and subsequent shards")
    args = parser.parse_args(argv)
    convert(args.parquet_dir, args.image_root, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
