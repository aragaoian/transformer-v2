import pyarrow.parquet as pq


def read_parquet(path: str) -> list[dict[str, str]]:
    pq_file = pq.ParquetFile(path)
    return pq_file.to_pylist()


def preprocessing(
    corpus: list[dict[str, dict[str, str]]], languages: tuple[str, str] = ("en", "pt")
) -> tuple[list[str], list[str]]:
    """Corpus excepted structure `['translation: {'<original>', '<translated>'}', ...]`"""
    if not corpus:
        return [], []

    translation_access: list[dict[str, str]] = [item["translation"] for item in corpus]

    original, translated = languages
    return (
        [item[original] for item in translation_access],
        [item[translated] for item in translation_access],
    )
